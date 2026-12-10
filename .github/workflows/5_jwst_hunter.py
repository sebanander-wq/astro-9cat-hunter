from datetime import datetime, timezone
from pathlib import Path
import random
import shutil
import time
import warnings
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u
from astroquery.ipac.ned import Ned
from astroquery.mast import Observations
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
V_JWST = OUT / "visited_jwst_obs.txt"

visited = (
    set(V_JWST.read_text(encoding="utf-8").splitlines())
    if V_JWST.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-JWST/2.0"})

SIMBAD_HARVARD = "https://harvard.edu"
SIMBAD_CDS = "https://unistra.fr"

def is_unclassified(ra, dec, rad_arcsec=3.0):
  deg_r = rad_arcsec / 3600.0
  q = (
      "SELECT TOP 1 main_id FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )

  # 1. Skusime Harvardske zrkadlo SIMBAD, potom CDS Strasburg
  for url in (SIMBAD_HARVARD, SIMBAD_CDS):
    try:
      r = S.post(
          url,
          data={
              "request": "doQuery",
              "lang": "adql",
              "format": "csv",
              "query": q,
          },
          timeout=10,
      )
      if r.status_code == 200 and "main_id" in r.text:
        lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
        return len(lines) <= 1
    except Exception:
      continue

  # 2. Ak su obe zrkadla SIMBAD docasne pretazene, overime proti NASA NED
  try:
    ned_res = Ned.query_region(
        SkyCoord(ra=ra * u.deg, dec=dec * u.deg), radius=rad_arcsec * u.arcsec
    )
    return ned_res is None or len(ned_res) == 0
  except Exception as e:
    if "No object found" in str(e):
      return True
  return False

print(
    "=== LOVEC JWST EARLY UNIVERSE v2.0 (HARVARD SIMBAD + NASA NED) SPUSTENY ===",
    flush=True,
)
obs = Observations.query_criteria(
    obs_collection="JWST",
    instrument_name="NIRCAM/IMAGE",
    dataproduct_type="image",
    calib_level=3,
    dataRights="PUBLIC",
)

if obs is None or len(obs) == 0:
  print("Ziadne verejne JWST pozorovanie nenajdene.", flush=True)
  raise SystemExit

obs_df = (
    obs.to_pandas().sample(frac=1.0, random_state=int(time.time())).head(40)
)
found_total = 0

for _, row in obs_df.iterrows():
  obs_id = str(row.get("obs_id", ""))
  if not obs_id or obs_id in visited:
    continue
  visited.add(obs_id)
  with open(V_JWST, "a", encoding="utf-8") as f:
    f.write(obs_id + "\n")

  try:
    prods = Observations.get_product_list(
        Observations.query_criteria(obs_id=obs_id)
    )
    cat_prods = prods[
        np.char.endswith(prods["productFilename"].astype(str), "_cat.ecsv")
    ]
    if len(cat_prods) == 0:
      continue

    manifest = Observations.download_products(
        cat_prods[:1], download_dir="jwst_tmp"
    )
    if manifest is None or len(manifest) == 0:
      continue

    local_path = str(manifest["Local Path"][0])
    tbl = Table.read(local_path, format="ascii.ecsv").to_pandas()
    shutil.rmtree("jwst_tmp", ignore_errors=True)

    ra_col = next(
        (
            c
            for c in tbl.columns
            if "sky_centroid.ra" in c.lower() or c.lower() == "ra"
        ),
        None,
    )
    dec_col = next(
        (
            c
            for c in tbl.columns
            if "sky_centroid.dec" in c.lower() or c.lower() == "dec"
        ),
        None,
    )
    flux_col = next(
        (
            c
            for c in tbl.columns
            if "aper_total_flux" in c.lower() or "flux" in c.lower()
        ),
        None,
    )
    sharp_col = next((c for c in tbl.columns if "sharpness" in c.lower()), None)

    if not ra_col or not dec_col:
      continue

    sub = tbl.dropna(subset=[ra_col, dec_col]).copy()
    if sharp_col:
      sub = sub[(sub[sharp_col] > 0.3) & (sub[sharp_col] < 1.2)]
    if flux_col:
      sub = sub.sort_values(flux_col, ascending=False)

    for idx_s, sr in sub.head(15).iterrows():
      ra, dec = float(sr[ra_col]), float(sr[dec_col])
      if is_unclassified(ra, dec, rad_arcsec=3.0):
        found_total += 1
        out_row = pd.DataFrame([{
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_JWST_MAST",
            "category": "EARLY_UNIVERSE_CANDIDATE",
            "obj_id": f"JWST-{obs_id[-12:]}-{idx_s}",
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "visible_sk": dec > -15.0,
            "metrics": (
                f"Filter={row.get('filters','NIRCAM')}|Target={row.get('target_name','DEEP')}"
            ),
            "match_group": "NO_SIMBAD",
            "simbad_detail": "100%_NEW_JWST",
        }])
        cat_file = OUT / "NO_SIMBAD" / "JWST_NO_SIMBAD_EARLY_UNIVERSE.csv"
        out_row.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)
        print(
            f"  [JWST NO_SIMBAD | EARLY_UNIVERSE] RA={ra:.6f} DEC={dec:.6f} |"
            f" Filter={row.get('filters')}",
            flush=True,
        )
      time.sleep(0.15)
  except Exception:
    shutil.rmtree("jwst_tmp", ignore_errors=True)
    continue

print(
    f"=== JWST BLOK DOKONCENY | NOVYCH NEZARADENYCH OBJEKTOV: {found_total} ===",
    flush=True,
)
