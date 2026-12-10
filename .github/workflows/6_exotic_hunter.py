from datetime import datetime, timezone
from pathlib import Path
import random
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.gaia import Gaia
from astroquery.vizier import Vizier
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
V_EXO = OUT / "visited_exotic_ids.txt"

visited = (
    set(V_EXO.read_text(encoding="utf-8").splitlines())
    if V_EXO.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-Exotic/1.0"})

FINK_LATEST_URL = "https://" + "api.ztf.fink-portal.org/api/v1/latests"
SIMBAD_TAP_URL = "https://" + "simbad.cds.unistra.fr/simbad/sim-tap/sync"


def is_new_simbad_vsx(ra, dec, rad_arcsec=10.0):
  deg_r = rad_arcsec / 3600.0
  q = (
      "SELECT TOP 1 main_id FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )
  try:
    r = S.post(
        SIMBAD_TAP_URL,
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
      if len(lines) > 1:
        return False
    else:
      return False
  except Exception:
    return False

  try:
    vz = Vizier(row_limit=1)
    vz.TIMEOUT = 6
    vres = vz.query_region(
        SkyCoord(ra=ra * u.deg, dec=dec * u.deg),
        radius=rad_arcsec * u.arcsec,
        catalog=["B/vsx/vsx"],
    )
    if vres is not None and len(vres) > 0:
      return False
  except Exception:
    pass
  return True


def save_exotic(row):
  df = pd.DataFrame([row])
  kat = row["category"]
  cat_file = OUT / "NO_SIMBAD" / f"EXOTIC_NO_SIMBAD_{kat}.csv"
  df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)
  print(
      f"  [EXOTIC NO_SIMBAD | {kat:<18}] {row['obj_id']:<26} | RA={row['ra']}"
      f" DEC={row['dec']} | {row['metrics']}",
      flush=True,
  )


print(
    "=== LOVEC 6: EXOTICKE OBJEKTY (TDE, MICROLENSING, HNEDE TRPASLIKY, LENS)"
    " SPUSTENY ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 2.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
  # 1. Fink Broker: TDE (slapove roztrhnutie hviezdy) a Microlensing (bludiace cierne diery/planety)
  for f_cls, kat in [
      ("TDE", "TDE_CANDIDATE"),
      ("Microlensing candidate", "MICROLENSING_EVENT"),
  ]:
    try:
      r = S.post(
          FINK_LATEST_URL,
          json={
              "class": f_cls,
              "n": 40,
              "columns": "i:objectId,i:ra,i:dec,i:magpsf,i:fid",
          },
          timeout=15,
      )
      if r.status_code == 200 and isinstance(r.json(), list):
        for item in r.json():
          oid = str(item.get("i:objectId", "")).strip()
          if not oid or oid in visited:
            continue
          visited.add(oid)
          with open(V_EXO, "a", encoding="utf-8") as f:
            f.write(oid + "\n")
          ra, dec = float(item.get("i:ra", np.nan)), float(
              item.get("i:dec", np.nan)
          )
          if np.isfinite(ra) and np.isfinite(dec) and is_new_simbad_vsx(ra, dec):
            save_exotic({
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": "GITHUB_EXOTIC_FINK",
                "category": kat,
                "obj_id": oid,
                "ra": round(ra, 6),
                "dec": round(dec, 6),
                "visible_sk": dec > -15.0,
                "metrics": f"Class={f_cls}|Mag={item.get('i:magpsf')}",
                "match_group": "NO_SIMBAD",
                "simbad_detail": "100%_NEW_EXOTIC",
            })
    except Exception:
      pass

  # 2. Gaia DR3: Ultrachladne hnede trpasliky (bp_rp > 3.5, blízko Slnka) a Gravitacne sosovky
  ra_c, dec_c = rng.uniform(0.0, 360.0), rng.uniform(-75.0, 75.0)
  adql = f"""
    SELECT TOP 60 CAST(source_id AS VARCHAR(30)) AS source_id, ra, dec, parallax, pmra, pmdec, phot_g_mean_mag, bp_rp
    FROM gaiadr3.gaia_source
    WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra_c:.4f},{dec_c:.4f},2.5))
      AND parallax > 15.0 AND bp_rp > 3.4 AND phot_g_mean_mag < 20.5
    """
  try:
    gdf = Gaia.launch_job(adql).get_results().to_pandas()
    for _, r in gdf.iterrows():
      sid = str(r["source_id"])
      if sid in visited:
        continue
      visited.add(sid)
      with open(V_EXO, "a", encoding="utf-8") as f:
        f.write(sid + "\n")
      ra, dec = float(r["ra"]), float(r["dec"])
      plx, bprp, gmag = (
          float(r["parallax"]),
          float(r["bp_rp"]),
          float(r["phot_g_mean_mag"]),
      )
      if is_new_simbad_vsx(ra, dec, rad_arcsec=8.0):
        save_exotic({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_EXOTIC_GAIA",
            "category": "ULTRACOOL_DWARF",
            "obj_id": f"Gaia DR3 {sid}",
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "visible_sk": dec > -15.0,
            "metrics": (
                f"G={gmag:.2f}|bp_rp={bprp:.2f}|Plx={plx:.1f}mas|Dist~{1000/plx:.1f}pc"
            ),
            "match_group": "NO_SIMBAD",
            "simbad_detail": "100%_NEW_BROWN_DWARF",
        })
  except Exception:
    pass

  time.sleep(15)
