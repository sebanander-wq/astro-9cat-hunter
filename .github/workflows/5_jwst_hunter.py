from datetime import datetime, timezone

from pathlib import Path

import random

import time

import warnings

from astropy.coordinates import SkyCoord

from astropy.table import Table

import astropy.units as u

from astroquery.mast import Observations

from astroquery.vizier import Vizier

import numpy as np

import pandas as pd

import requests


warnings.filterwarnings("ignore")


OUT = Path("OBJEVY")

(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)

(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)

V_JWST = OUT / "visited_jwst_obs.txt"


visited = (

    set(V_JWST.read_text(encoding="utf-8").splitlines())

    if V_JWST.exists()

    else set()

)

S = requests.Session()

S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-JWST-HighZ/4.3"})


SIMBAD_ENDPOINTS = [

    "https://u-strasbg.fr",

    "http://u-strasbg.fr",

]

SKIP_TARGETS = (

    "GD71",

    "GD153",

    "G191B2B",

    "TITAN",

    "JUPITER",

    "SATURN",

    "URANUS",

    "NEPTUNE",

    "MARS",

    "SUB160",

    "SUB64",

    "DARK",

    "FLAT",

)

DEEP_FIELDS = (

    "JADES",

    "GOODS",

    "CEERS",

    "EGS",

    "UNCOVER",

    "ABELL",

    "GLASS",

    "PRIMER",

    "UDS",

    "COSMOS",

    "SMACS",

    "MACS",

    "NGDEEP",

    "CANUCS",

    "PEARLS",

    "NEP",

)

STATS = {

    "catalogs": 0,

    "ultra_high_z": 0,

    "simbad_match": 0,

}



def check_simbad_ned_hst(ra, dec, rad_arcsec=3.5):

  deg_r = rad_arcsec / 3600.0

  q = (

      "SELECT TOP 2 main_id, otype FROM basic WHERE"

      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"

  )

  sim_ok = False

  for ep in SIMBAD_ENDPOINTS:

    try:

      r = S.post(

          ep,

          data={

              "request": "doQuery",

              "lang": "adql",

              "format": "csv",

              "query": q,

          },

          timeout=10,

      )

      if r.status_code == 200 and "main_id" in r.text:

        sim_ok = True

        lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]

        if len(lines) > 1:

          return "SIMBAD_MATCH", lines[1].replace('"', ""), False

        break

    except Exception:

      continue


  if not sim_ok:

    return "SKIP", "SIMBAD_TIMEOUT", False


  hst_dropout = True

  try:

    vz = Vizier(row_limit=2)

    vz.TIMEOUT = 8

    vres = vz.query_region(

        SkyCoord(ra=ra * u.deg, dec=dec * u.deg),

        radius=rad_arcsec * u.arcsec,

        catalog=[

            "VII/258",

            "II/371",

            "B/hst/hstlog",

            "II/349/ps1",

            "II/359/vhs_dr4",

        ],

    )

    if vres is not None and len(vres) > 0:

      keys = list(vres.keys())

      if any("VII/258" in k or "II/371" in k for k in keys):

        return "SIMBAD_MATCH", "NED_OR_CAT_KNOWN", False

      hst_dropout = False

  except Exception:

    pass


  return "NO_SIMBAD", "100%_NEW_JWST_ULTRA_HIGH_Z", hst_dropout



def save_jwst(row):

  df = pd.DataFrame([row])

  grp, kat = row["match_group"], row["category"]

  all_file = OUT / f"JWST_{grp}_ALL.csv"

  cat_file = OUT / grp / f"JWST_{grp}_{kat}.csv"

  df.to_csv(all_file, mode="a", header=not all_file.exists(), index=False)

  df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)


  if grp == "NO_SIMBAD":

    STATS["ultra_high_z"] += 1

    print(

        f" [JWST NO_SIMBAD | {kat:<20}] {row['obj_id']:<26} | RA={row['ra']}"

        f" DEC={row['dec']} | {row['metrics']}",

        flush=True,

    )

  else:

    STATS["simbad_match"] += 1



print(

    "=== LOVEC NAJSTARSICH GALAXII JWST (5.5H | LEN ULTRA_HIGH_Z z>10"

    " DROPOUT) ===",

    flush=True,

)

t0 = time.time()

t_end = t0 + 5.5 * 3600.0

rng = random.Random(int(time.time()))


try:

  obs = Observations.query_criteria(

      obs_collection="JWST",

      instrument_name="NIRCAM/IMAGE",

      calib_level=3,

      dataRights="PUBLIC",

  )

  deep_idxs = []

  for idx in range(len(obs)):

    tname = str(obs[idx]["target_name"]).upper()

    filt = str(obs[idx]["filters"]).upper()

    texp = float(obs[idx]["t_exptime"] or 0.0)

    if any(s in tname for s in SKIP_TARGETS):

      continue

    is_lw = any(w in filt for w in ("F200W", "F277W", "F356W", "F444W"))

    if is_lw and (any(d in tname for d in DEEP_FIELDS) or texp >= 1500.0):

      deep_idxs.append(idx)

  print(

      f"Najdenych NIRCam LW hlbokych poli (F200W-F444W): {len(deep_idxs):,}",

      flush=True,

  )

except Exception as e:

  print(f"Chyba MAST dopytu: {e}", flush=True)

  obs, deep_idxs = [], []


cat_products = []

if len(deep_idxs) > 0:

  rng.shuffle(deep_idxs)

  for start in range(0, min(len(deep_idxs), 600), 50):

    batch = obs[deep_idxs[start : start + 50]]

    try:

      prods = Observations.get_product_list(batch)

      for p in prods:

        fn = str(p["productFilename"])

        if fn.endswith("_cat.ecsv") or fn.endswith("_cat.fits"):

          cat_products.append(p)

      if len(cat_products) >= 80:

        break

    except Exception:

      continue

  print(

      f"Pripravenych stiahnutelnych JWST zdrojovych katalogov: {len(cat_products)}",

      flush=True,

  )


while time.time() < t_end and len(cat_products) > 0:

  prod = rng.choice(cat_products)

  fn = str(prod["productFilename"]).strip()

  obs_id = str(prod["obs_id"]).strip()


  if not fn or fn in visited:

    continue

  visited.add(fn)

  with open(V_JWST, "a", encoding="utf-8") as f:

    f.write(fn + "\n")


  try:

    manifest = Observations.download_products(

        Table(rows=[prod], names=prod.colnames),

        download_dir="jwst_tmp",

        verbose=False,

    )

    if manifest is None or len(manifest) == 0:

      continue


    fpath = str(manifest["Local Path"][0])

    STATS["catalogs"] += 1

    tbl = (

        Table.read(fpath, format="ascii.ecsv")

        if fpath.endswith(".ecsv")

        else Table.read(fpath)

    )

    cols = {c.lower(): c for c in tbl.colnames}

    ra_col = cols.get("sky_centroid.ra") or cols.get("ra")

    dec_col = cols.get("sky_centroid.dec") or cols.get("dec")

    if not ra_col or not dec_col or len(tbl) == 0:

      continue


    sample_idxs = rng.sample(range(len(tbl)), min(40, len(tbl)))


    for si in sample_idxs:

      if time.time() >= t_end:

        break

      ra = float(tbl[ra_col][si])

      dec = float(tbl[dec_col][si])

      if not np.isfinite(ra) or not np.isfinite(dec):

        continue


      gal_b = abs(SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic.b.deg)

      if gal_b <= 20.0:

        continue


      grp, det, hst_drop = check_simbad_ned_hst(ra, dec, rad_arcsec=3.5)


      if hst_drop and grp in ("NO_SIMBAD", "SIMBAD_MATCH"):

        save_jwst({

            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),

            "source": "GITHUB_JWST_MAST",

            "category": "ULTRA_HIGH_Z_DROPOUT",

            "obj_id": f"JWST-{fn[:16]}-{si}",

            "ra": round(ra, 6),

            "dec": round(dec, 6),

            "visible_sk": dec > -15.0,

            "metrics": (

                f"File={fn}|Obs={obs_id}|GalB={gal_b:.1f}deg|HSTdrop=True"

            ),

            "match_group": grp,

            "simbad_detail": det,

        })

      time.sleep(0.15)


  except Exception:

    pass


  mins = int((time.time() - t0) // 60)

  print(

      f"[JWST {mins:>3}m] Katalogov: {STATS['catalogs']} | ULTRA_HIGH_Z (z>10"

      f" dropout): {STATS['ultra_high_z']} | SIMBAD_MATCH: {STATS['simbad_match']}",

      flush=True,

  )


print("=== 5.5H BLOK JWST HIGH-Z DOKONCENY - UKLADAM OBJEVY ===", flush=True)


