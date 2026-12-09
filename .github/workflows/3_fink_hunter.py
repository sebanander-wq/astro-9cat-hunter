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
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-Fink-ALeRCE/9.0"})

FINK_API_URL = "https://fink-portal.org"
ALERCE_URL = "https://alerce.online"

SIMBAD_URLS = [
    "https://harvard.edu",
    "https://unistra.fr",
]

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
  ok = False
  for url in SIMBAD_URLS:
    try:
      r = S.post(
          url,
          data={
              "request": "doQuery",
              "lang": "adql",
              "format": "csv",
              "query": q,
          },
          timeout=8,
      )
      if r.status_code == 200 and "main_id" in r.text:
        ok = True
        lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
        if len(lines) > 1:
          sim_hit = True
          sim_txt = lines[1].replace('"', "")
          if any(k in sim_txt.upper() for k in KNOWN):
            return "KNOWN", sim_txt
        break
    except Exception:
      continue

  if not ok:
    return "SIMBAD_MATCH", "SIMBAD_RETRY"

  if not sim_hit:
    try:
      vz = Vizier(row_limit=3)
      vz.TIMEOUT = 5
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
        f"  [FINK/ZTF NO_SIMBAD    | {kat:<18}] {row['obj_id']:<18} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1
    print(
        f"  [FINK/ZTF SIMBAD_MATCH | {kat:<18}] {row['obj_id']:<18} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )


print(
    "=== LOVEC FINK + ALERCE ZTF (HARVARD SIMBAD | 5.5H BLOK) SPUSTENY ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))
fink_alive = True

while time.time() < t_end:
  batch = []
  # 1. Pokus o zive Fink API (ak je dostupne)
  if fink_alive:
    fink_cls, kat = rng.choice(FINK_CLASSES)
    try:
      resp = S.post(
          FINK_API_URL,
          json={"class": fink_cls, "n": 60},
          timeout=10,
      )
      if resp.status_code == 200 and isinstance(resp.json(), list):
        for item in resp.json():
          oid = str(item.get("i:objectId", "")).strip()
          ra = float(item.get("i:ra", np.nan))
          dec = float(item.get("i:dec", np.nan))
          mag = float(item.get("i:magpsf", np.nan))
          if oid and np.isfinite(ra) and np.isfinite(dec):
            batch.append((
                oid,
                ra,
                dec,
                kat,
                "GITHUB_FINK_LIVE",
                f"Mag={mag:.2f}|Class={fink_cls}",
            ))
      else:
        fink_alive = False
    except Exception:
      fink_alive = False
      print(
          "[INFO] Fink portal nedostupny -> prepinam na ALeRCE ZTF stream",
          flush=True,
      )

  # 2. Spolahlivy ALeRCE ZTF stream (bezi vzdy ako doplnok alebo nahrada)
  ztf_cls, z_kat = rng.choice(ZTF_CLASSES)
  page = rng.randint(1, 30)
  try:
    resp2 = S.get(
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
    if resp2.status_code == 200:
      for item in resp2.json().get("items", []):
        oid = str(item.get("oid", "")).strip()
        ra = float(item.get("meanra", np.nan))
        dec = float(item.get("meandec", np.nan))
        prob = float(item.get("probability", 0.0) or 0.0)
        ndet = int(item.get("ndet", 0) or 0)
        if oid and np.isfinite(ra) and np.isfinite(dec) and ndet >= 5:
          batch.append((
              oid,
              ra,
              dec,
              z_kat,
              "GITHUB_ZTF_ALERCE",
              f"Class={ztf_cls}|Prob={prob:.2f}|Ndet={ndet}",
          ))
  except Exception as e:
    print(f"[INFO ZTF] {type(e).__name__}: {e}", flush=True)

  for oid, ra, dec, kat, src, met in batch:
    if time.time() >= t_end:
      break
    if oid in visited:
      continue
    visited.add(oid)
    with open(V_FINK, "a", encoding="utf-8") as f:
      f.write(oid + "\n")

    STATS["alerts"] += 1
    grp, det = check_simbad_vsx(ra, dec, rad_arcsec=12.0)
    if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
      save_hit({
          "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "source": src,
          "category": kat,
          "obj_id": oid,
          "ra": round(ra, 6),
          "dec": round(dec, 6),
          "visible_sk": dec > -15.0,
          "metrics": met,
          "match_group": grp,
          "simbad_detail": det,
      })
    time.sleep(0.15)

  mins = int((time.time() - t0) // 60)
  print(
      f"[FINK/ZTF {mins:>3}m] Alertov: {STATS['alerts']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
  time.sleep(2)

print("=== BLOK FINK/ZTF DOKONCENY - UKLADAM OBJEVY ===", flush=True)
