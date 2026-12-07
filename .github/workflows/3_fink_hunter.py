from datetime import datetime, timezone
from pathlib import Path
import random
import time
import warnings
from astroquery.gaia import Gaia
import pandas as pd
import requests

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_SSO = OUT / "visited_sso_qso.txt"

visited = (
    set(V_SSO.read_text(encoding="utf-8").splitlines())
    if V_SSO.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-SSO-QSO/4.0"})
KNOWN = ("QSO", "AGN", "GALAXY", "BH", "PSR", "NS*", "PLANET", "COMET", "AST")
STATS = {"checked": 0, "no_simbad": 0, "simbad_match": 0}


def check_simbad(ra, dec):
  deg_r = 18.0 / 3600.0
  q = (
      "SELECT TOP 3 main_id, otype FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )
  try:
    r = S.post(
        "https://unistra.fr",
        data={
            "request": "doQuery",
            "lang": "adql",
            "format": "csv",
            "query": q,
        },
        timeout=8,
    )
    if r.status_code == 200:
      lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
      if len(lines) > 1:
        txt = lines[1].replace('"', "")
        if any(k in txt.upper() for k in KNOWN):
          return "KNOWN", txt
        return "SIMBAD_MATCH", txt
      return "NO_SIMBAD", "100%_NEW"
  except Exception:
    pass
  return "SIMBAD_MATCH", "SIMBAD_RETRY"


def save_hit(row):
  df = pd.DataFrame([row])
  grp, kat = row["match_group"], row["category"]
  df.to_csv(
      OUT / f"SSO_QSO_{grp}_ALL.csv",
      mode="a",
      header=not (OUT / f"SSO_QSO_{grp}_ALL.csv").exists(),
      index=False,
  )
  df.to_csv(
      OUT / grp / f"SSO_QSO_{grp}_{kat}.csv",
      mode="a",
      header=not (OUT / grp / f"SSO_QSO_{grp}_{kat}.csv").exists(),
      index=False,
  )
  if grp == "NO_SIMBAD":
    STATS["no_simbad"] += 1
    print(
        f"  [NO_SIMBAD    | {kat:<18}] {row['obj_id']:<24} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1


print("=== MOTOR 3: 5.2H LOVEC GAIA SSO + QSO + NSS BINARIES SPUSTENY ===", flush=True)
t0 = time.time()
t_end = t0 + 5.2 * 3600.0

for step in range(5000):
  if time.time() >= t_end:
    break
  rng = random.Random(step * 6151 + int(time.time()))
  ra_lo = rng.uniform(0.0, 320.0)
  ra_hi = ra_lo + 40.0

  # 1. Necislovane asteroidy a komety v nahodnom pase RA
  try:
    job_sso = Gaia.launch_job(
        "SELECT TOP 120 source_id, denomination, epoch_utc, ra, dec, g_mag"
        " FROM gaiadr3.sso_observation WHERE number_mp IS NULL AND ra"
        f" BETWEEN {ra_lo:.2f} AND {ra_hi:.2f} AND g_mag < 20.0"
    )
    df_sso = job_sso.get_results().to_pandas()
    STATS["checked"] += len(df_sso)
    for r in df_sso.itertuples():
      if time.time() >= t_end:
        break
      oid = f"GaiaSSO_{r.source_id}"
      if oid in visited:
        continue
      visited.add(oid)
      with open(V_SSO, "a", encoding="utf-8") as f:
        f.write(oid + "\n")
      grp, det = check_simbad(float(r.ra), float(r.dec))
      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_hit({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_GAIA_SSO",
            "category": "ASTEROID_COMET",
            "obj_id": f"{r.denomination} ({r.source_id})",
            "ra": round(float(r.ra), 6),
            "dec": round(float(r.dec), 6),
            "visible_sk": float(r.dec) > -15.0,
            "metrics": f"G={float(r.g_mag):.2f}|Epoch={r.epoch_utc}",
            "match_group": grp,
            "simbad_detail": det,
        })
  except Exception:
    pass

  # 2. Vzdialene kvazary a aktivne galaxie v nahodnom pase RA
  try:
    z_min = rng.uniform(2.0, 4.0)
    job_qso = Gaia.launch_job(
        "SELECT TOP 150 g.source_id, g.ra, g.dec, g.phot_g_mean_mag,"
        " q.redshift_qsoc FROM gaiadr3.qso_candidates AS q JOIN"
        " gaiadr3.gaia_source AS g ON q.source_id = g.source_id WHERE g.ra"
        f" BETWEEN {ra_lo:.2f} AND {ra_hi:.2f} AND q.redshift_qsoc >"
        f" {z_min:.2f} AND g.phot_g_mean_mag < 19.5"
    )
    df_qso = job_qso.get_results().to_pandas()
    STATS["checked"] += len(df_qso)
    for r in df_qso.itertuples():
      if time.time() >= t_end:
        break
      oid = f"GaiaQSO_{r.source_id}"
      if oid in visited:
        continue
      visited.add(oid)
      with open(V_SSO, "a", encoding="utf-8") as f:
        f.write(oid + "\n")
      grp, det = check_simbad(float(r.ra), float(r.dec))
      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_hit({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_GAIA_QSO",
            "category": "AGN_CANDIDATE",
            "obj_id": f"Gaia DR3 {r.source_id}",
            "ra": round(float(r.ra), 6),
            "dec": round(float(r.dec), 6),
            "visible_sk": float(r.dec) > -15.0,
            "metrics": (
                f"G={float(r.phot_g_mean_mag):.2f}|z={float(r.redshift_qsoc):.3f}"
            ),
            "match_group": grp,
            "simbad_detail": det,
        })
  except Exception:
    pass

  # 3. Kompaktni neviditelni spolocnici / cierne diery v nahodnom pase RA
  try:
    job_nss = Gaia.launch_job(
        "SELECT TOP 150 g.source_id, g.ra, g.dec, g.phot_g_mean_mag, n.period,"
        " n.semi_amplitude_primary FROM gaiadr3.nss_two_body_orbit AS n JOIN"
        " gaiadr3.gaia_source AS g ON n.source_id = g.source_id WHERE g.ra"
        f" BETWEEN {ra_lo:.2f} AND {ra_hi:.2f} AND n.semi_amplitude_primary >"
        " 40.0 AND g.phot_g_mean_mag < 16.0"
    )
    df_nss = job_nss.get_results().to_pandas()
    STATS["checked"] += len(df_nss)
    for r in df_nss.itertuples():
      if time.time() >= t_end:
        break
      oid = f"GaiaNSS_{r.source_id}"
      if oid in visited:
        continue
      visited.add(oid)
      with open(V_SSO, "a", encoding="utf-8") as f:
        f.write(oid + "\n")
      grp, det = check_simbad(float(r.ra), float(r.dec))
      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_hit({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_GAIA_NSS",
            "category": "ISOLATED_BH",
            "obj_id": f"Gaia DR3 {r.source_id}",
            "ra": round(float(r.ra), 6),
            "dec": round(float(r.dec), 6),
            "visible_sk": float(r.dec) > -15.0,
            "metrics": (
                f"G={float(r.phot_g_mean_mag):.2f}|P={float(r.period):.2f}d|K1={float(r.semi_amplitude_primary):.1f}km/s"
            ),
            "match_group": grp,
            "simbad_detail": det,
        })
  except Exception:
    pass

  mins = int((time.time() - t0) // 60)
  print(
      f"[MOTOR 3 {mins:>3}m] Preverenych: {STATS['checked']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
