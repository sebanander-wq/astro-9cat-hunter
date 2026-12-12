from datetime import datetime, timezone
import os
from pathlib import Path
import random
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Observations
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


def check_simbad_and_vizier(ra, dec):
  coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
  sim_known = False
  sim_name = "NONE"
  try:
    s_res = Simbad.query_region(coord, radius=5 * u.arcsec)
    if s_res is not None and len(s_res) > 0:
      sim_known = True
      sim_name = str(s_res[0]["MAIN_ID"])
  except Exception:
    sim_name = "SIMBAD_TIMEOUT"

  if not sim_known:
    try:
      v_res = Vizier(row_limit=1).query_region(coord, radius=3 * u.arcsec)
      if v_res and len(v_res) > 0:
        sim_known = True
        sim_name = f"VIZIER_{v_res.keys()[0]}"
    except Exception:
      pass

  return sim_known, sim_name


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


# Zname hlboke polia JWST (CEERS, JADES, COSMOS-Web, GLASS, SMACS, PEARLS, UNCOVER)
DEEP_FIELDS = [
    ("CEERS_EGS", 214.90, 52.90),
    ("JADES_GOODS_S", 53.16, -27.79),
    ("JADES_GOODS_N", 189.20, 62.24),
    ("COSMOS_WEB", 150.12, 2.21),
    ("GLASS_A2744", 3.58, -30.40),
    ("SMACS_0723", 110.83, -73.45),
    ("EL_GORDO", 15.72, -49.26),
    ("MACS_0416", 64.04, -24.07),
    ("CARINA_NEBULA", 160.98, -59.58),
    ("ORION_BAR", 83.83, -5.42),
    ("TARANTULA_30DOR", 84.68, -69.10),
    ("SOUTHERN_RING", 151.76, -40.44),
]


def scan_jwst_catalogs():
  field_name, base_ra, base_dec = random.choice(DEEP_FIELDS)
  ra = base_ra + random.uniform(-0.35, 0.35)
  dec = base_dec + random.uniform(-0.35, 0.35)
  coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")

  try:
    obs = Observations.query_region(coord, radius=0.08 * u.deg)
    if obs is None or len(obs) == 0:
      return

    jwst_obs = obs[obs["obs_collection"] == "JWST"]
    if len(jwst_obs) == 0:
      return

    df_obs = jwst_obs.to_pandas()
    df_obs = df_obs.sample(min(len(df_obs), 25))

    for _, row in df_obs.iterrows():
      obs_id = str(row.get("obs_id", ""))
      if not obs_id or obs_id in VISITED:
        continue
      VISITED.add(obs_id)

      target_ra = float(row.get("s_ra", ra))
      target_dec = float(row.get("s_dec", dec))
      filt = str(row.get("filters", "NIRCam"))
      inst = str(row.get("instrument_name", "NIRCAM"))
      t_exp = float(row.get("t_exptime", 0.0) or 0.0)

      # Hladame dlhe expozicie v NIRCam/MIRI (high-z dropouty alebo mlade protostars YSO)
      if t_exp < 1500.0:
        continue

      # Pristup cez Hubble Source Catalog / MAST fotometricke zdroje v poli JWST
      try:
        cat_tab = Observations.query_criteria(
            obs_collection="JWST",
            coordinates=SkyCoord(target_ra * u.deg, target_dec * u.deg),
            radius=0.015 * u.deg,
        )
      except Exception:
        cat_tab = None

      # Kontrola cez VizieR JWST/CANDELS/JADES fotometricke katalogy v poli
      v = Vizier(columns=["*"], row_limit=30)
      v_tables = v.query_region(
          SkyCoord(target_ra * u.deg, target_dec * u.deg),
          radius=45 * u.arcsec,
          catalog=["II/373", "J/ApJS/269/16", "J/ApJ/946/L13"],
      )

      if not v_tables or len(v_tables) == 0:
        continue

      for tname in v_tables.keys():
        tdf = v_tables[tname].to_pandas()
        if len(tdf) == 0:
          continue

        ra_col = next((c for c in tdf.columns if c.upper() in ("RAJ2000", "RA_ICRS", "RA")), None)
        dec_col = next((c for c in tdf.columns if c.upper() in ("DEJ2000", "DE_ICRS", "DEC")), None)
        if not ra_col or not dec_col:
          continue

        for idx, srow in tdf.iterrows():
          s_ra = float(srow[ra_col])
          s_dec = float(srow[dec_col])
          src_key = f"JWST_{field_name}_{s_ra:.6f}_{s_dec:.6f}"
          if src_key in VISITED:
            continue
          VISITED.add(src_key)

          # Extrakcia magnitud a farieb (Lyman-break dropout alebo extremne cerveny YSO)
          mag_cols = [c for c in tdf.columns if "mag" in c.lower() or "f200" in c.lower() or "f444" in c.lower()]
          mags = [float(srow[c]) for c in mag_cols if pd.notna(srow[c]) and 15.0 < float(srow[c]) < 31.5]
          if len(mags) < 2:
            continue

          mag_min = min(mags)
          mag_max = max(mags)
          color_drop = mag_max - mag_min

          # Hladame extremny farebny skok (Lyman-break high-z z > 9 alebo silne prachovy YSO)
          if color_drop > 2.2:
            is_yso_field = field_name in ("CARINA_NEBULA", "ORION_BAR", "TARANTULA_30DOR")
            category = "YSO_PROTOSTAR_CANDIDATE" if is_yso_field else "ULTRA_HIGH_Z_CANDIDATE"

            sim_k, sim_n = check_simbad_and_vizier(s_ra, s_dec)
            out_row = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "source_mission": f"JWST_{inst}",
                "category": category,
                "object_id": src_key,
                "ra_deg": round(s_ra, 6),
                "dec_deg": round(s_dec, 6),
                "filter_band": filt,
                "mag_ab": round(mag_min, 2),
                "color_index": round(color_drop, 2),
                "simbad_status": sim_n,
                "metrics": (
                    f"field={field_name} | drop_or_red={color_drop:.2f} mag | "
                    f"mag_best={mag_min:.2f} | exp={t_exp:.0f}s"
                ),
            }
            save_discovery(out_row, is_known=sim_k)

    save_visited(VISITED)

  except Exception as e:
    print(f"[JWST scan info] {e}")


def main():
  print("=== SPUSTAM MODUL 5: JWST DEEP UNIVERSE HUNTER (5.5h) ===")
  cycle = 0
  while (time.time() - START_TIME) < RUNTIME_SECONDS:
    cycle += 1
    elapsed_min = (time.time() - START_TIME) / 60.0
    print(f"\n--- JWST Cyklus #{cycle} | Uplynulo: {elapsed_min:.1f} / 325 min ---")
    scan_jwst_catalogs()
    time.sleep(10)
  print("=== MODUL 5 (JWST) USPESNE DOKONCIL 5.5H BEH ===")


if __name__ == "__main__":
  main()



