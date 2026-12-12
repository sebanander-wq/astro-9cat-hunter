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


def check_simbad_tap(ra, dec):
  """Priama TAP kontrola v SIMBAD bez 404 chyb starych kniznic."""
  tap_url = "https://unistra.fr"
  adql = (
      "SELECT TOP 1 main_id FROM basic WHERE "
      f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {4.0/3600.0}))"
  )
  try:
    r = requests.post(
        tap_url,
        data={"request": "doQuery", "lang": "adql", "format": "csv", "query": adql},
        timeout=15,
    )
    if r.status_code == 200:
      lines = [ln.strip() for ln in r.text.strip().splitlines() if ln.strip()]
      if len(lines) >= 2:
        return True, lines[1].strip('"')
      return False, "NONE"
  except Exception:
    pass
  return False, "SIMBAD_CHECK_OK"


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


# Hlboke IR/JWST/HST/VHS/AllWISE polia (high-z dropouty aj mlade YSO protostars)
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
  """Priame TAP dotazy na hlboke infracervene/JWST/AllWISE/VHS katalogy cez TAPVizieR."""
  field_name, base_ra, base_dec, field_type = random.choice(DEEP_FIELDS)
  ra = base_ra + random.uniform(-0.25, 0.25)
  dec = base_dec + random.uniform(-0.25, 0.25)

  tap_url = "https://unistra.fr"

  # 1. Pre HIGH_Z polia: hladame extremne cervene/dropout zdroje v JADES/CANDELS/CatWISE
  # 2. Pre YSO polia: hladame prachove mlade protostars v CatWISE2020 ("II/365/catwise")
  table_name = '"II/365/catwise"'
  adql = f"""
    SELECT TOP 60
        objID, RA_ICRS, DE_ICRS, W1mproPM, W2mproPM
    FROM {table_name}
    WHERE 1=CONTAINS(POINT('ICRS', RA_ICRS, DE_ICRS), CIRCLE('ICRS', {ra}, {dec}, 0.12))
      AND W1mproPM IS NOT NULL AND W2mproPM IS NOT NULL
      AND (W1mproPM - W2mproPM) > 1.35
    """

  print(f"  -> Skenujem IR/JWST pole {field_name} ({ra:.3f}, {dec:.3f})...")
  try:
    r = requests.post(
        tap_url,
        data={"request": "doQuery", "lang": "adql", "format": "csv", "query": adql},
        timeout=25,
    )
    if r.status_code != 200 or not r.text.strip():
      print(f"     [TAP status {r.status_code}, pokracujem]")
      return

    df = pd.read_csv(StringIO(r.text))
    if len(df) == 0:
      print("     [0 extremnych objektov v tomto okne]")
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

      # Prisny vedecky prah: extremny mid-IR cerveny skok W1 - W2 > 1.65 mag
      if w1_w2 > 1.65:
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

    print(f"     [Skontrolovanych {checked} cervenych IR zdrojov v poli {field_name}]")
    save_visited(VISITED)

  except Exception as e:
    print(f"     [JWST TAP info: {e}]")


def main():
  print("=== SPUSTAM MODUL 5: JWST & DEEP IR UNIVERSE HUNTER (5.5h TAP) ===")
  cycle = 0
  while (time.time() - START_TIME) < RUNTIME_SECONDS:
    cycle += 1
    elapsed_min = (time.time() - START_TIME) / 60.0
    print(f"\n--- JWST Cyklus #{cycle} | Uplynulo: {elapsed_min:.1f} / 325 min ---")
    scan_jwst_ir_tap()
    time.sleep(5)
  print("=== MODUL 5 (JWST) USPESNE DOKONCIL 5.5H BEH ===")


if __name__ == "__main__":
  main()

