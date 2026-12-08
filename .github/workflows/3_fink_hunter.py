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
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-ZTF-Live/10.0"})

ALERCE_URL = "https://alerce.online"
SIMBAD_TAP_URL = "https://unistra.fr"

ZTF_CLASSES = [
    ("SNIa", "SUPERNOVA_IA"),
    ("SNIbc", "SUPERNOVA_IBC"),
    ("SNII", "SUPERNOVA_II"),
    ("SLSN", "SUPERLUMINOUS_SN"),
    ("AGN", "AGN_TRANSIENT"),
    ("QSO", "QUASAR_LIVE"),
    ("Blazar", "BLAZAR_LIVE"),
    ("CV/Nova", "CV_NOVA"),
    ("Periodic-Other", "PERIODIC_ANOMALY"),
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


def save_hit(row):
  df = pd.DataFrame([row])
  grp, kat = row["match_group"], row["category"]
  all_file = OUT / f"FINK_{grp}_ALL.csv"
  cat_file = OUT / grp / f"FINK_{grp}_{kat}.csv"
  df.to_csv(all_file, mode="a", header=not all_file.exists(), index=False)
  df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)

  if grp == "NO_SIMBAD":
    STATS["no_simbad"] += 1
    print(
        f"  [ZTF NO_SIMBAD     | {kat:<18}] {row['obj_id']:<18} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1
    print(
        f"  [ZTF SIMBAD_MATCH  | {kat:<18}] {row['obj_id']:<18} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )


print("=== OSTRY LOVEC ZTF / ALERCE (VOLNEJSI V10 | 5.5H) SPUSTENY ===", flush=True)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
  ztf_cls, kat = rng.choice(ZTF_CLASSES)
  page = rng.randint(1, 45)
  try:
    resp = S.get(
        ALERCE_URL,
        params={
            "classifier": "lc_classifier",
            "class": ztf_cls,
            "probability": 0.60,
            "ndet": 3,
            "page_size": 50,
            "page": page,
            "order_by": "lastmjd",
            "order_mode": "DESC",
        },
        timeout=20,
    )
    if resp.status_code != 200:
      time.sleep(4)
      continue

    items = resp.json().get("items", [])
    if not items:
      time.sleep(3)
      continue

    for item in items:
      if time.time() >= t_end:
        break
      oid = str(item.get("oid", "")).strip()
      if not oid or oid in visited:
        continue
      visited.add(oid)
      with open(V_FINK, "a", encoding="utf-8") as f:
        f.write(oid + "\n")

      STATS["alerts"] += 1
      ra = float(item.get("meanra", np.nan))
      dec = float(item.get("meandec", np.nan))
      prob = float(item.get("probability", 0.0) or 0.0)
      ndet = int(item.get("ndet", 0) or 0)

      if not np.isfinite(ra) or not np.isfinite(dec) or ndet < 3:
        continue

      grp, det = check_simbad_vsx(ra, dec, rad_arcsec=12.0)
      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_hit({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_ZTF_ALERCE",
            "category": kat,
            "obj_id": oid,
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "visible_sk": dec > -15.0,
            "metrics": f"Class={ztf_cls}|Prob={prob:.2f}|Ndet={ndet}",
            "match_group": grp,
            "simbad_detail": det,
        })
      time.sleep(0.18)

  except Exception as e:
    print(f"[INFO ZTF] {type(e).__name__}: {e}", flush=True)
    time.sleep(5)

  mins = int((time.time() - t0) // 60)
  print(
      f"[ZTF {mins:>3}m] Alertov: {STATS['alerts']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
  time.sleep(2)

print("=== BLOK ZTF DOKONCENY - UKLADAM OBJEVY ===", flush=True)

