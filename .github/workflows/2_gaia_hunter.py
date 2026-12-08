from datetime import datetime, timezone
from pathlib import Path
import random
import sys
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.gaia import Gaia
from astroquery.vizier import Vizier
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")

MODE = sys.argv[1].lower() if len(sys.argv) > 1 else "bright"
MAG_SQL = (
    "phot_g_mean_mag < 16.0"
    if MODE == "bright"
    else "phot_g_mean_mag BETWEEN 16.0 AND 19.3"
)

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_GAIA = OUT / f"visited_gaia_{MODE}.txt"

visited = (
    set(V_GAIA.read_text(encoding="utf-8").splitlines())
    if V_GAIA.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": f"Mozilla/5.0 AstroHunter-Gaia-{MODE}/13.0"})

SIMBAD_TAP_URL = "https://unistra.fr"
KNOWN = (
    "TOI-",
    "KOI-",
    "PLANET",
    "EB*",
    "V*",
    "PULS",
    "ELLIP",
    "ROTV",
    "ECL",
    "SN",
    "AGN",
    "QSO",
    "PSR",
    "NS*",
    "BH",
    "CV*",
)
STATS = {"rows": 0, "no_simbad": 0, "simbad_match": 0}


def check_simbad_vsx(ra, dec, rad_arcsec=10.0):
  deg_r = rad_arcsec / 3600.0
  q = (
      "SELECT TOP 3 main_id, otype FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )
  sim_hit, sim_txt = False, ""
  wait_s = 2.0

  while time.time() < t_end:
    try:
      r = S.post(
          SIMBAD_TAP_URL,
          data={
              "request": "doQuery",
              "lang": "adql",
              "format": "csv",
              "query": q,
          },
          timeout=15,
      )
      if r.status_code == 200 and "main_id" in r.text:
        lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
        if len(lines) > 1:
          sim_hit = True
          sim_txt = lines[1].replace('"', "")
          if any(k in sim_txt.upper() for k in KNOWN):
            return "KNOWN", sim_txt
        break
    except Exception:
      pass
    time.sleep(wait_s)
    wait_s = min(wait_s + 2.0, 20.0)
  else:
    return "SKIP", "END_OF_BLOCK"

  try:
    vz = Vizier(row_limit=3)
    vz.TIMEOUT = 8
    vres = vz.query_region(
        SkyCoord(ra=ra * u.deg, dec=dec * u.deg),
        radius=rad_arcsec * u.arcsec,
        catalog=["B/vsx/vsx", "VII/294"],
    )
    if vres is not None and len(vres) > 0:
      return "KNOWN", "VSX_OR_TOI"
  except Exception:
    pass

  return ("NO_SIMBAD" if not sim_hit else "SIMBAD_MATCH"), (
      "100%_NEW" if not sim_hit else sim_txt
  )


def save_gaia(row):
  df = pd.DataFrame([row])
  grp, kat = row["match_group"], row["category"]
  all_file = OUT / f"GAIA_{grp}_ALL.csv"
  cat_file = OUT / grp / f"GAIA_{grp}_{kat}.csv"
  df.to_csv(all_file, mode="a", header=not all_file.exists(), index=False)
  df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)

  if grp == "NO_SIMBAD":
    STATS["no_simbad"] += 1
    print(
        f"  [GAIA NO_SIMBAD    | {kat:<18}] {row['obj_id']:<28} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1
    print(
        f"  [GAIA SIMBAD_MATCH | {kat:<18}] {row['obj_id']:<28} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )


print(
    f"=== DEFINITIVNY LOVEC GAIA DR3 [{MODE.upper()}] (V13 | 5.5H) SPUSTENY ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()) + (100 if MODE == "faint" else 0))

while time.time() < t_end:
  ra_c = rng.uniform(0.0, 360.0)
  dec_c = rng.uniform(-80.0, 80.0)
  adql = f"""
    SELECT TOP 650 source_id, ra, dec, parallax, pmra, pmdec,
           phot_g_mean_mag, bp_rp, ruwe, radial_velocity
    FROM gaiadr3.gaia_source
    WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_c:.4f}, {dec_c:.4f}, 1.6)) = 1
      AND parallax > 0.15 AND ruwe IS NOT NULL AND bp_rp IS NOT NULL
      AND {MAG_SQL}
    """
  try:
    job = Gaia.launch_job(adql)
    tbl = job.get_results()
    if len(tbl) < 35:
      continue

    df = tbl.to_pandas()
    df["sid"] = df["source_id"].astype(str)
    df = df[~df["sid"].isin(visited)].copy()
    if len(df) < 25:
      continue

    STATS["rows"] += len(df)
    pm_tot = np.hypot(df["pmra"].fillna(0), df["pmdec"].fillna(0))
    df["vt"] = 4.74 * pm_tot / np.maximum(df["parallax"], 0.1)
    df["mg"] = df["phot_g_mean_mag"] + 5.0 * np.log10(
        np.maximum(df["parallax"], 0.1) / 100.0
    )

    feats = df[["ruwe", "vt", "mg", "bp_rp"]].fillna(0).values
    iso = IsolationForest(contamination=0.06, random_state=42)
    df["anom"] = iso.fit_predict(feats)

    for _, r in df.iterrows():
      if time.time() >= t_end:
        break
      sid = r["sid"]
      visited.add(sid)
      with open(V_GAIA, "a", encoding="utf-8") as f:
        f.write(sid + "\n")

      kat = None
      if r["vt"] > 190.0:
        kat = "STELLAR_STREAM"
      elif r["ruwe"] > 2.6 and r["mg"] > 7.0:
        kat = "ISOLATED_BH"
      elif r["mg"] < -2.5:
        kat = "HYPERGIANT"
      elif r["anom"] == -1 and r["ruwe"] > 1.5:
        kat = "ANOMALY_CANDIDATE"

      if kat:
        ra, dec = float(r["ra"]), float(r["dec"])
        grp, det = check_simbad_vsx(ra, dec, rad_arcsec=10.0)
        if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
          save_gaia({
              "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source": f"GITHUB_GAIA_{MODE.upper()}",
              "category": kat,
              "obj_id": f"Gaia DR3 {sid}",
              "ra": round(ra, 6),
              "dec": round(dec, 6),
              "visible_sk": dec > -15.0,
              "metrics": (
                  f"G={r['phot_g_mean_mag']:.1f}|Mg={r['mg']:.1f}|RUWE={r['ruwe']:.1f}|Vt={r['vt']:.0f}"
              ),
              "match_group": grp,
              "simbad_detail": det,
          })
        time.sleep(0.85)

  except Exception as e:
    print(f"[INFO GAIA {MODE}] {type(e).__name__}: {e}", flush=True)
    time.sleep(5)

  mins = int((time.time() - t0) // 60)
  print(
      f"[GAIA-{MODE.upper()} {mins:>3}m] Hviezd: {STATS['rows']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
  time.sleep(2)

print(
    f"=== BLOK GAIA [{MODE.upper()}] DOKONCENY - UKLADAM OBJEVY ===", flush=True
)
