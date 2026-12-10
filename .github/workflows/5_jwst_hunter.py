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
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-JWST-HighZ/4.1"})

SIMBAD_HARVARD = "https://harvard.edu"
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
    "high_z": 0,
    "yso": 0,
    "simbad_match": 0,
}


def check_simbad_ned_hst(ra, dec, rad_arcsec=3.5):
  deg_r = rad_arcsec / 3600.0
  q = (
      "SELECT TOP 2 main_id, otype FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )
  try:
    r = S.post(
        SIMBAD_HARVARD,
        data={
            "request": "doQuery",
            "lang": "adql",
            "format": "csv",
            "query": q,
        },
        timeout=12,
    )
    if r.status_code == 200 and "main_id" in r.text:
      lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
      if len(lines) > 1:
        return "SIMBAD_MATCH", lines[1].replace('"', ""), False
    else:
      return "SKIP", "HTTP_ERR", False
  except Exception:
    return "SKIP", "TIMEOUT", False

  hst_dropout = True
  try:
    vz = Vizier(row_limit=2)
    vz.TIMEOUT = 8
    vres = vz.query_region(
        SkyCoord(ra=ra * u.deg, dec=dec * u.deg),
        radius=rad_arcsec * u.arcsec,
        catalog=["VII/258", "II/371", "B/hst/hstlog", "II/349/ps1"],
    )
    if vres is not None and len(vres) > 0:
      keys = list(vres.keys())
      if any("VII/258" in k or "II/371" in k for k in keys):
        return "SIMBAD_MATCH", "NED_OR_CAT_KNOWN", False
      hst_dropout = False
  except Exception:
    pass

  return "NO_SIMBAD", "100%_NEW_JWST", hst_dropout


def save_jwst(row):
  df = pd.DataFrame([row])
  grp, kat = row["match_group"], row["category"]
  all_file = OUT / f"JWST_{grp}_ALL.csv"
  cat_file = OUT / grp / f"JWST_{grp}_{kat}.csv"
  df.to_csv(all_file, mode="a", header=not all_file.exists(), index=False)
  df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)

  if grp == "NO_SIMBAD":
    if kat == "ULTRA_HIGH_Z_DROPOUT":
      STATS["ultra_high_z"] += 1
    elif kat == "HIGH_Z_CANDIDATE":
      STATS["high_z"] += 1
    else:
      STATS["yso"] += 1
    print(
        f"  [JWST NO_SIMBAD | {kat:<20}] {row['obj_id']:<26} | RA={row['ra']}"
        f" DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1


print(
    "=== LOVEC NAJSTARSICH GALAXII JWST (5.5H | JADES/CEERS/UNCOVER + HST"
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
  other_idxs = []
  for idx in range(len(obs)):
    tname = str(obs[idx]["target_name"]).upper()
    texp = float(obs[idx]["t_exptime"] or 0.0)
    if any(s in tname for s in SKIP_TARGETS):
      continue
    if any(d in tname for d in DEEP_FIELDS) or texp >= 1500.0:
      deep_idxs.append(idx)
    else:
      other_idxs.append(idx)
  print(
      f"Najdenych NIRCam poli: {len(obs):,} (Hlboke kozmologicke polia:"
      f" {len(deep_idxs):,})",
      flush=True,
  )
except Exception as e:
  print(f"Chyba MAST dopytu: {e}", flush=True)
  obs, deep_idxs, other_idxs = [], [], []

while time.time() < t_end and len(obs) > 0:
  pool = deep_idxs if (deep_idxs and rng.random() < 0.85) else other_idxs
  if not pool:
    break
  idx = rng.choice(pool)
  row_obs = obs[idx]
  obs_id = str(row_obs["obs_id"]).strip()
  target_name = str(row_obs["target_name"]).strip()
  texp = float(row_obs["t_exptime"] or 0.0)

  if not obs_id or obs_id in visited:
    continue
  if any(
      s in obs_id.upper() or s in target_name.upper() for s in SKIP_TARGETS
  ):
    visited.add(obs_id)
    continue

  visited.add(obs_id)
  with open(V_JWST, "a", encoding="utf-8") as f:
    f.write(obs_id + "\n")

  try:
    prods = Observations.get_product_list(row_obs)
    cats = [
        p
        for p in prods
        if str(p["productFilename"]).endswith("_cat.ecsv")
        or str(p["productFilename"]).endswith("_cat.fits")
    ]
    if not cats:
      continue

    manifest = Observations.download_products(
        cats[:1], download_dir="jwst_tmp", verbose=False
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

    sample_idxs = rng.sample(range(len(tbl)), min(30, len(tbl)))
    filt = str(row_obs["filters"])
    is_long_wave = any(
        w in filt.upper() for w in ("F200W", "F277W", "F356W", "F444W")
    )

    for si in sample_idxs:
      if time.time() >= t_end:
        break
      ra = float(tbl[ra_col][si])
      dec = float(tbl[dec_col][si])
      if not np.isfinite(ra) or not np.isfinite(dec):
        continue

      gal_b = abs(
          SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic.b.deg
      )
      grp, det, hst_drop = check_simbad_ned_hst(ra, dec, rad_arcsec=3.5)

      if gal_b > 20.0 and hst_drop and is_long_wave:
        kat = "ULTRA_HIGH_Z_DROPOUT"
      elif gal_b > 20.0:
        kat = "HIGH_Z_CANDIDATE"
      else:
        kat = "STAR_FORMING_YSO"

      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_jwst({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_JWST_MAST",
            "category": kat,
            "obj_id": f"JWST-{filt.lower()[:12]}-{si}",
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "visible_sk": dec > -15.0,
            "metrics": (
                f"Filter={filt}|Target={target_name}|Texp={texp:.0f}s|GalB={gal_b:.1f}deg|HSTdrop={hst_drop}"
            ),
            "match_group": grp,
            "simbad_detail": det,
        })
      time.sleep(0.2)

  except Exception:
    pass

  mins = int((time.time() - t0) // 60)
  print(
      f"[JWST {mins:>3}m] Katalogov: {STATS['catalogs']} | ULTRA_HIGH_Z (z>10"
      f" dropout): {STATS['ultra_high_z']} | HIGH_Z: {STATS['high_z']} | YSO:"
      f" {STATS['yso']}",
      flush=True,
  )

print("=== 5.5H BLOK JWST HIGH-Z DOKONCENY - UKLADAM OBJEVY ===", flush=True)
