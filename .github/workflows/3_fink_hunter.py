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
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-ZTF-Sci/8.0"})

ALERCE_URL = "https://alerce.online"
FINK_URL = "https://fink-portal.org"
SIMBAD_TAP_URL = "https://harvard.edu"
VIZIER_SERVER = "vizier.cfa.harvard.edu"

ZTF_CLASSES = [
    ("SNIa", "SUPERNOVA_IA"),
    ("SNIbc", "SUPERNOVA_IBC"),
    ("SNII", "SUPERNOVA_II"),
    ("SLSN", "SUPERLUMINOUS_SN"),
    ("AGN", "AGN_TRANSIENT"),
    ("QSO", "QUASAR_LIVE"),
    ("Blazar", "BLAZAR_LIVE"),
    ("CV/Nova", "CV_NOVA"),
    ("E", "ECLIPSING_ZTF"),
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


def check_catalogs(ra, dec, rad_arcsec=12.0):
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
        timeout=12,
    )
    if r.status_code == 200 and "main_id" in r.text:
      lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
      if len(lines) > 1:
        sim_hit = True
        sim_txt = lines[1].replace('"', "")
        if any(k in sim_txt.upper() for k in KNOWN):
          return "KNOWN", sim_txt
  except Exception:
    pass

  try:
    vz = Vizier(row_limit=3, vizier_server=VIZIER_SERVER)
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
        f"  [ZTF NO_SIMBAD    | {kat:<18}] {row['obj_id']:<18} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1
    print(
        f"  [ZTF SIMBAD_MATCH | {kat:<18}] {row['obj_id']:<18} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )


print(
    "=== LOVEC ZTF / ALERCE + FINK ZALOHA (HARVARD MIRROR) SPUSTENY ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
  ztf_cls, kat = rng.choice(ZTF_CLASSES)
  page = rng.randint(1, 30)
  batch = []

  try:
    resp = S.get(
        ALERCE_URL,
        params={
            "classifier": "lc_classifier",
            "class": ztf_cls,
            "probability": 0.75,
            "ndet": 5,
            "page_size": 50,
            "page": page,
            "order_by": "lastmjd",
            "order_mode": "DESC",
        },
        timeout=15,
    )
    if resp.status_code == 200:
      for it in resp.json().get("items", []):
        batch.append((
            str(it.get("oid", "")).strip(),
            float(it.get("meanra", np.nan)),
            float(it.get("meandec", np.nan)),
            kat,
            f"ALeRCE|Class={ztf_cls}|Prob={float(it.get('probability', 0)):.2f}|Ndet={int(it.get('ndet', 0))}",
        ))
  except Exception:
    try:
      r2 = S.post(
          FINK_URL,
          json={"class": "Unknown", "n": 50},
          timeout=15,
      )
      if r2.status_code == 200:
        for it in r2.json():
          batch.append((
              str(it.get("i:objectId", "")).strip(),
              float(it.get("i:ra", np.nan)),
              float(it.get("i:dec", np.nan)),
              "FINK_UNKNOWN",
              f"Fink|Mag={float(it.get('i:magpsf', 0)):.2f}",
          ))
    except Exception:
      time.sleep(5)

  for oid, ra, dec, obj_kat, met in batch:
    if time.time() >= t_end:
      break
    if not oid or oid in visited or not np.isfinite(ra) or not np.isfinite(dec):
      continue
    visited.add(oid)
    with open(V_FINK, "a", encoding="utf-8") as f:
      f.write(oid + "\n")

    STATS["alerts"] += 1
    grp, det = check_catalogs(ra, dec, rad_arcsec=12.0)
    if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
      save_hit({
          "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "source": "GITHUB_ZTF_LIVE",
          "category": obj_kat,
          "obj_id": oid,
          "ra": round(ra, 6),
          "dec": round(dec, 6),
          "visible_sk": dec > -15.0,
          "metrics": met,
          "match_group": grp,
          "simbad_detail": det,
      })
    time.sleep(0.2)

  mins = int((time.time() - t0) // 60)
  print(
      f"[ZTF {mins:>3}m] Alertov: {STATS['alerts']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
  time.sleep(2)

print("=== BLOK ZTF DOKONCENY ===", flush=True)
