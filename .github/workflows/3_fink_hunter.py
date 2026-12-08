from datetime import datetime, timezone
from pathlib import Path
import random
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_FINK = OUT / "visited_fink_ids.txt"

visited = (
    set(V_FINK.read_text(encoding="utf-8").splitlines())
    if V_FINK.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-Fink/5.0"})

FINK_API_URL = "https://fink-portal.org"
SIMBAD_TAP_URL = "https://unistra.fr"

FINK_CLASSES = [
    ("Unknown", "UNKNOWN_TRANSIENT"),
    ("SN candidate", "SUPERNOVA_CAND"),
    ("Early SN Ia candidate", "EARLY_SN_IA"),
    ("Kilonova candidate", "KILONOVA_CAND"),
    ("Microlensing candidate", "MICROLENSING_CAND"),
    ("Solar System MPC", "SSO_MPC"),
    ("Solar System candidate", "SSO_CAND"),
    ("AGN", "AGN_TRANSIENT"),
    ("Cataclysmic Variable", "CV_TRANSIENT"),
]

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
STATS = {"alerts": 0, "no_simbad": 0, "simbad_match": 0}


def check_simbad_vsx(ra, dec, rad_arcsec=12.0):
  deg_r = rad_arcsec / 3600.0
  q = (
      "SELECT TOP 3 main_id, otype FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )
  sim_hit, sim_txt = False, ""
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
        sim_hit = True
        sim_txt = lines[1].replace('"', "")
        if any(k in sim_txt.upper() for k in KNOWN):
          return "KNOWN", sim_txt
    else:
      return "SIMBAD_MATCH", f"SIMBAD_HTTP_{r.status_code}"
  except Exception:
    return "SIMBAD_MATCH", "SIMBAD_RETRY"

  try:
    vz = Vizier(row_limit=3)
    vz.TIMEOUT = 6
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


def save_fink(row):
  df = pd.DataFrame([row])
  grp, kat = row["match_group"], row["category"]
  all_file = OUT / f"FINK_{grp}_ALL.csv"
  cat_file = OUT / grp / f"FINK_{grp}_{kat}.csv"
  df.to_csv(all_file, mode="a", header=not all_file.exists(), index=False)
  df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)

  if grp == "NO_SIMBAD":
    STATS["no_simbad"] += 1
    print(
        f"  [FINK NO_SIMBAD    | {kat:<18}] {row['obj_id']:<18} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1
    print(
        f"  [FINK SIMBAD_MATCH | {kat:<18}] {row['obj_id']:<18} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )


print(
    "=== OSTRY LOVEC FINK / ZTF & RUBIN (72H+ CYKLUS: 5.5H BLOK) SPUSTENY ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
  fink_cls, kat = rng.choice(FINK_CLASSES)
  try:
    resp = S.post(
        FINK_API_URL,
        json={"class": fink_cls, "n": 100},
        timeout=20,
    )
    if resp.status_code != 200:
      time.sleep(5)
      continue

    alerts = resp.json()
    if not isinstance(alerts, list) or len(alerts) == 0:
      time.sleep(4)
      continue

    for item in alerts:
      if time.time() >= t_end:
        break
      oid = str(item.get("i:objectId", "")).strip()
      if not oid or oid in visited:
        continue
      visited.add(oid)
      with open(V_FINK, "a", encoding="utf-8") as f:
        f.write(oid + "\n")

      STATS["alerts"] += 1
      ra = float(item.get("i:ra", np.nan))
      dec = float(item.get("i:dec", np.nan))
      mag = float(item.get("i:magpsf", np.nan))
      sn_prob = float(item.get("d:rf_snia_vs_nonia", 0.0) or 0.0)
      kn_prob = float(item.get("d:rf_kn_vs_nonkn", 0.0) or 0.0)

      if not np.isfinite(ra) or not np.isfinite(dec):
        continue

      grp, det = check_simbad_vsx(ra, dec, rad_arcsec=12.0)
      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_fink({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_FINK_LIVE",
            "category": kat,
            "obj_id": oid,
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "visible_sk": dec > -15.0,
            "metrics": (
                f"Mag={mag:.2f}|Class={fink_cls}|SN={sn_prob:.2f}|KN={kn_prob:.2f}"
            ),
            "match_group": grp,
            "simbad_detail": det,
        })
      time.sleep(0.25)

  except Exception as e:
    print(f"[INFO FINK] {type(e).__name__}: {e}", flush=True)
    time.sleep(5)

  mins = int((time.time() - t0) // 60)
  print(
      f"[FINK {mins:>3}m] Alertov: {STATS['alerts']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
  time.sleep(3)

print("=== BLOK FINK DOKONCENY - UKLADAM OBJEVY ===", flush=True)
