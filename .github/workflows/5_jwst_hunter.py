from datetime import datetime, timezone
from pathlib import Path
import random
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

RUNTIME_SECONDS = 325 * 60  # 5 hodin 25 minut
START_TIME = time.time()

BASE_DIR = Path("OBJEVY")
NO_SIMBAD_DIR = BASE_DIR / "NO_SIMBAD"
KNOWN_DIR = BASE_DIR / "KNOWN"
TMP_DIR = Path("jwst_tmp")

NO_SIMBAD_DIR.mkdir(parents=True, exist_ok=True)
KNOWN_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

V_JWST = TMP_DIR / "visited_jwst.txt"

COLUMNS = [
    "timestamp_utc",
    "source_mission",
    "category",
    "object_id",
    "ra_deg",
    "dec_deg",
    "filter_band",
    "mag_ab",
    "color_index",
    "simbad_status",
    "metrics",
]


def load_visited():
  if V_JWST.exists():
    return set(V_JWST.read_text(encoding="utf-8").splitlines())
  return set()


def save_visited(visited_set):
  V_JWST.write_text("\n".join(sorted(visited_set)), encoding="utf-8")


VISITED = load_visited()


def check_simbad_fast(ra, dec):
  coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
  try:
    s_res = Simbad.query_region(coord, radius=4 * u.arcsec)
    if s_res is not None and len(s_res) > 0:
      return True, str(s_res[0]["MAIN_ID"])
    return False, "NONE"
  except Exception:
    return False, "SIMBAD_TIMEOUT"


def save_discovery(row_dict, is_known=False):
  cat = row_dict["category"]
  target_dir = KNOWN_DIR if is_known else NO_SIMBAD_DIR
  filepath = target_dir / f"JWST_{cat}.csv"

  df_new = pd.DataFrame([row_dict], columns=COLUMNS)
  write_header = not filepath.exists()
  df_new.to_csv(filepath, mode="a", header=write_header, index=False)

  tag = "KNOWN" if is_known else "NO_SIMBAD_NEW"
  print(
      f"[OBJAV | {tag}] {cat} | {row_dict['object_id']} | "
      f"RA={row_dict['ra_deg']:.6f}, DEC={row_dict['dec_deg']:.6f} | {row_dict['metrics']}"
  )


# Hlboke polia JWST a hmloviny s mladymi hviezdami (YSO)
DEEP_FIELDS = [
    ("CEERS_EGS", 214.90, 52.90, "HIGH_Z"),
    ("JADES_GOODS_S", 53.16, -27.79, "HIGH_Z"),
    ("JADES_GOODS_N", 189.20, 62.24, "HIGH_Z"),
    ("COSMOS_WEB", 150.12, 2.21, "HIGH_Z"),
    ("UNCOVER_A2744", 3.58, -30.40, "HIGH_Z"),
    ("SMACS_0723", 110.83, -73.45, "HIGH_Z"),
    ("EL_GORDO", 15.72, -49.26, "HIGH_Z"),
    ("MACS_0416", 64.04, -24.07, "HIGH_Z"),
    ("CARINA_NEBULA", 160.98, -59.58, "YSO"),
    ("ORION_BAR", 83.83, -5.42, "YSO"),
    ("TARANTULA_30DOR", 84.68, -69.10, "YSO"),
    ("NGC_346_SMC", 14.77, -72.17, "YSO"),
]

# Rychly VizieR klient s obmedzenym poctom riadkov a len zakladnymi stlpcami
FAST_VIZIER = Vizier(
    columns=["RAJ2000", "DEJ2000", "RA_ICRS", "DE_ICRS", "F150W", "F200W", "F277W", "F356W", "F444W", "mag", "Jmag", "Kmag"],
    row_limit=40,
)
FAST_VIZIER.TIMEOUT = 20

JWST_CATALOGS = [
    "J/ApJS/269/16",   # JADES NIRCam
    "J/ApJ/946/L13",   # CEERS high-z
    "J/ApJS/270/7",    # UNCOVER Abell 2744
    "II/373",          # HST/JWST CANDELS
    "II/367",          # VHS / hlboke IR polia pre YSO
]


def scan_jwst_fast():
  field_name, base_ra, base_dec, field_type = random.choice(DEEP_FIELDS)
  ra = base_ra + random.uniform(-0.25, 0.25)
  dec = base_dec + random.uniform(-0.25, 0.25)
  coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")

  cat_id = random.choice(JWST_CATALOGS)
  print(f"  -> Skenujem pole {field_name} ({ra:.3f}, {dec:.3f}) v katalogu {cat_id}...")

  try:
    v_tables = FAST_VIZIER.query_region(coord, radius=3.0 * u.arcmin, catalog=cat_id)
    if not v_tables or len(v_tables) == 0:
      print("     [Prazdne okno, presuvam sa dalej]")
      return

    checked = 0
    for tname in v_tables.keys():
      tdf = v_tables[tname].to_pandas()
      if len(tdf) == 0:
        continue

      ra_col = next((c for c in tdf.columns if c.upper() in ("RAJ2000", "RA_ICRS", "RA")), None)
      dec_col = next((c for c in tdf.columns if c.upper() in ("DEJ2000", "DE_ICRS", "DEC")), None)
      if not ra_col or not dec_col:
        continue

      mag_cols = [
          c for c in tdf.columns
          if any(k in c.upper() for k in ("F150", "F200", "F277", "F356", "F444", "MAG"))
      ]
      if len(mag_cols) < 2:
        continue

      for _, srow in tdf.iterrows():
        s_ra = float(srow[ra_col])
        s_dec = float(srow[dec_col])
        src_key = f"JWST_{field_name}_{s_ra:.6f}_{s_dec:.6f}"
        if src_key in VISITED:
          continue
        VISITED.add(src_key)
        checked += 1

        mags = []
        for c in mag_cols:
          val = pd.to_numeric(srow[c], errors="coerce")
          if pd.notna(val) and 14.0 < float(val) < 32.0:
            mags.append(float(val))

        if len(mags) < 2:
          continue

        mag_min = min(mags)
        mag_max = max(mags)
        color_drop = mag_max - mag_min

        # Hladame extremny farebny skok (> 2.3 mag dropout pre high-z alebo prachovy YSO)
        if color_drop > 2.3:
          category = (
              "YSO_PROTOSTAR_CANDIDATE"
              if field_type == "YSO"
              else "ULTRA_HIGH_Z_CANDIDATE"
          )
          sim_k, sim_n = check_simbad_fast(s_ra, s_dec)
          out_row = {
              "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "source_mission": f"JWST_NIRCam_{cat_id}",
              "category": category,
              "object_id": src_key,
              "ra_deg": round(s_ra, 6),
              "dec_deg": round(s_dec, 6),
              "filter_band": "/".join(mag_cols[:3]),
              "mag_ab": round(mag_min, 2),
              "color_index": round(color_drop, 2),
              "simbad_status": sim_n,
              "metrics": (
                  f"field={field_name} | color_jump={color_drop:.2f} mag | "
                  f"mag_best={mag_min:.2f} | cat={cat_id}"
              ),
          }
          save_discovery(out_row, is_known=sim_k)

    print(f"     [Skontrolovanych {checked} novych zdrojov v poli {field_name}]")
    save_visited(VISITED)

  except Exception as e:
    print(f"     [JWST info: {e}]")


def main():
  print("=== SPUSTAM MODUL 5: JWST DEEP UNIVERSE HUNTER (5.5h FAST) ===")
  cycle = 0
  while (time.time() - START_TIME) < RUNTIME_SECONDS:
    cycle += 1
    elapsed_min = (time.time() - START_TIME) / 60.0
    print(f"\n--- JWST Cyklus #{cycle} | Uplynulo: {elapsed_min:.1f} / 325 min ---")
    scan_jwst_fast()
    time.sleep(3)
  print("=== MODUL 5 (JWST) USPESNE DOKONCIL 5.5H BEH ===")


if __name__ == "__main__":
  main()


