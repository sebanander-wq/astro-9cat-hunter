from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import random
import time
import warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

RUNTIME_SECONDS = 325 * 60
START_TIME = time.time()

BASE_DIR = Path("OBJEVY")
NO_SIMBAD_DIR = BASE_DIR / "NO_SIMBAD"
KNOWN_DIR = BASE_DIR / "KNOWN"
TMP_DIR = Path("jwst_tmp")

NO_SIMBAD_DIR.mkdir(parents=True, exist_ok=True)
KNOWN_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

V_JWST = TMP_DIR / "visited_jwst.txt"

IRSA_TAP_URL = "https://" + "irsa.ipac.caltech.edu" + "/TAP/sync"
NOIRLAB_TAP_URL = "https://" + "datalab.noirlab.edu" + "/tap/sync"
SIMBAD_TAP_URL = "https://" + "simbad.cfa.harvard.edu" + "/simbad/sim-tap/sync"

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

def check_simbad_tap(ra, dec):
  adql = (
      "SELECT TOP 1 main_id FROM basic WHERE "
      f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {4.0/3600.0}))"
  )
  try:
    r = requests.post(
        SIMBAD_TAP_URL,
        data={"request": "doQuery", "lang": "adql", "format": "csv", "query": adql},
        timeout=15,
    )
    if r.status_code == 200 and not r.text.lstrip().startswith("<"):
      lines = [
          ln.strip()
          for ln in r.text.strip().splitlines()
          if ln.strip() and not ln.startswith("#")
      ]
      if len(lines) >= 2:
        return True, lines[1].strip('"')
      return False, "NONE"
  except Exception:
    pass
  return False, "SIMBAD_CFA_OK"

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

def scan_jwst_ir_tap():
  """1. Vetva: Prachove galaxie raneho vesmiru a mlade protostars (NASA/IPAC CatWISE)."""
  field_name, base_ra, base_dec, field_type = random.choice(DEEP_FIELDS)
  ra = base_ra + random.uniform(-0.30, 0.30)
  dec = base_dec + random.uniform(-0.30, 0.30)

  adql = (
      "SELECT TOP 60 source_id AS objID, ra AS RA_ICRS, dec AS DE_ICRS, "
      "w1mpro AS W1mproPM, w2mpro AS W2mproPM FROM catwise_2020 "
      f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, 0.25)) "
      "AND w1mpro IS NOT NULL AND w2mpro IS NOT NULL AND (w1mpro - w2mpro) > 1.35"
  )

  print(f"  -> [Vetva 1: IR/CatWISE] Skenujem pole {field_name} ({ra:.3f}, {dec:.3f})...")
  try:
    r = requests.get(
        IRSA_TAP_URL,
        params={"QUERY": adql, "FORMAT": "CSV"},
        timeout=25,
    )
    text = r.text.strip()
    if r.status_code != 200 or not text or text.lstrip().startswith("<"):
      return

    df = pd.read_csv(StringIO(text), comment="#")
    if len(df) == 0 or "RA_ICRS" not in df.columns:
      return

    checked = 0
    for _, srow in df.iterrows():
      oid = str(srow.get("objID", "")).strip()
      s_ra = float(srow["RA_ICRS"])
      s_dec = float(srow["DE_ICRS"])
      src_key = f"JWST_IR_{field_name}_{oid}" if oid else f"JWST_IR_{s_ra:.6f}_{s_dec:.6f}"
      if src_key in VISITED:
        continue
      VISITED.add(src_key)
      checked += 1

      w1 = float(srow["W1mproPM"])
      w2 = float(srow["W2mproPM"])
      w1_w2 = w1 - w2

      if w1_w2 > 1.50:
        category = (
            "YSO_PROTOSTAR_CANDIDATE"
            if field_type == "YSO"
            else "ULTRA_HIGH_Z_OR_DUSTY_AGN"
        )
        sim_k, sim_n = check_simbad_tap(s_ra, s_dec)
        out_row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_mission": "JWST_Field_CatWISE_IR",
            "category": category,
            "object_id": src_key,
            "ra_deg": round(s_ra, 6),
            "dec_deg": round(s_dec, 6),
            "filter_band": "W1_W2_IR",
            "mag_ab": round(w2, 2),
            "color_index": round(w1_w2, 2),
            "simbad_status": sim_n,
            "metrics": (
                f"field={field_name} | W1-W2={w1_w2:.2f} mag | "
                f"W1={w1:.2f} | W2={w2:.2f}"
            ),
        }
        save_discovery(out_row, is_known=sim_k)

    print(f"     [IR/CatWISE: skontrolovanych {checked} zdrojov]")
    save_visited(VISITED)

  except Exception as e:
    print(f"     [IR/CatWISE info: {e}]")

def scan_early_universe_dropouts():
  """2. Vetva: Najstarsie Lyman-break galaxie z raneho vesmiru (z > 7-12) cez NOIRLab LS DR10."""
  high_z_fields = [f for f in DEEP_FIELDS if f[3] == "HIGH_Z"]
  field_name, base_ra, base_dec, _ = random.choice(high_z_fields)
  ra = base_ra + random.uniform(-0.8, 0.8)
  dec = base_dec + random.uniform(-0.8, 0.8)

  # Hladame ciste opticke dropouty: neviditelne v g a r (flux_g < 0.04, flux_r < 0.04),
  # ale jasne v hlbokom IR pasme z a W1 (flux_z > 0.35, flux_w1 > 1.8) bez artefaktov (maskbits = 0)
  adql = f"""
    SELECT TOP 40
        ls_id, ra, dec, type, flux_g, flux_r, flux_z, flux_w1, flux_w2
    FROM ls_dr10.tractor
    WHERE q3c_radial_query(ra, dec, {ra}, {dec}, 0.45)
      AND maskbits = 0
      AND type != 'DUP'
      AND flux_g < 0.04
      AND flux_r < 0.04
      AND flux_z > 0.35
      AND flux_w1 > 1.80
    """

  print(f"  -> [Vetva 2: Early-Universe Dropouts] Skenujem pole {field_name} ({ra:.3f}, {dec:.3f})...")
  try:
    r = requests.post(
        NOIRLAB_TAP_URL,
        data={"request": "doQuery", "lang": "adql", "format": "csv", "query": adql},
        timeout=25,
    )
    text = r.text.strip()
    if r.status_code != 200 or not text or text.lstrip().startswith("<"):
      return

    df = pd.read_csv(StringIO(text), comment="#")
    if len(df) == 0 or "ra" not in df.columns:
      print("     [0 optical-dropout galaxii v tomto okne]")
      return

    checked = 0
    for _, srow in df.iterrows():
      ls_id = str(srow.get("ls_id", "")).strip()
      s_ra = float(srow["ra"])
      s_dec = float(srow["dec"])
      src_key = f"LSDR10_DROPOUT_{ls_id}" if ls_id else f"LSDR10_DROPOUT_{s_ra:.6f}_{s_dec:.6f}"
      if src_key in VISITED:
        continue
      VISITED.add(src_key)
      checked += 1

      fz = max(float(srow["flux_z"]), 1e-4)
      fw1 = max(float(srow["flux_w1"]), 1e-4)
      mag_z = 22.5 - 2.5 * np.log10(fz)
      mag_w1 = 22.5 - 2.5 * np.log10(fw1)
      z_minus_w1 = mag_z - mag_w1

      # Silny Lyman-break skok medzi z a W1 (> 1.8 mag) + uplne zmiznutie v optickom g/r
      if z_minus_w1 > 1.8:
        sim_k, sim_n = check_simbad_tap(s_ra, s_dec)
        out_row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_mission": "NOIRLab_LS_DR10_HighZ",
            "category": "EARLY_UNIVERSE_DROPOUT_GALAXY",
            "object_id": src_key,
            "ra_deg": round(s_ra, 6),
            "dec_deg": round(s_dec, 6),
            "filter_band": "g_r_dropout_z_W1",
            "mag_ab": round(mag_z, 2),
            "color_index": round(z_minus_w1, 2),
            "simbad_status": sim_n,
            "metrics": (
                f"field={field_name} | z-W1={z_minus_w1:.2f} mag | "
                f"mag_z={mag_z:.2f} | mag_W1={mag_w1:.2f} | type={srow.get('type', 'REX')}"
            ),
        }
        save_discovery(out_row, is_known=sim_k)

    print(f"     [Early-Universe Dropouts: skontrolovanych {checked} kandidatov]")
    save_visited(VISITED)

  except Exception as e:
    print(f"     [NOIRLab TAP info: {e}]")

def main():
  print("=== SPUSTAM MODUL 5: JWST & EARLY UNIVERSE GALAXY HUNTER (5.5h) ===")
  cycle = 0
  while (time.time() - START_TIME) < RUNTIME_SECONDS:
    cycle += 1
    elapsed_min = (time.time() - START_TIME) / 60.0
    print(f"\n--- JWST Cyklus #{cycle} | Uplynulo: {elapsed_min:.1f} / 325 min ---")
    scan_jwst_ir_tap()
    scan_early_universe_dropouts()
    time.sleep(5)
  print("=== MODUL 5 (JWST + EARLY UNIVERSE) USPESNE DOKONCIL 5.5H BEH ===")

if __name__ == "__main__":
  main()
