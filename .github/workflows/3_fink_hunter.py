from datetime import datetime, timezone
from pathlib import Path
import random
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.simbad import Simbad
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
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-Fink-Portal/15.0"})

FINK_LATESTS_URL = "https://fink-portal.org"

SIM = Simbad()
SIM.TIMEOUT = 15
SIM.ROW_LIMIT = 3

FINK_CLASSES = [
    ("Early SN Ia candidate", "EARLY_SN_IA"),
    ("SN candidate", "SUPERNOVA_CANDIDATE"),
    ("Kilonova candidate", "KILONOVA_CANDIDATE"),
    ("Microlensing candidate", "MICROLENSING"),
    ("Ambiguous", "FINK_AMBIGUOUS_ANOMALY"),
    ("Solar System candidate", "SOLAR_SYSTEM_CAND"),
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
  coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
  sim_hit, sim_txt, verified = False, "", False

  for attempt in range(3):
    try:
      res = SIM.query_region(coord, radius=rad_arcsec * u.arcsec)
      verified = True
      if res is not None and len(res) > 0:
        sim_hit = True
        sim_txt = str(res[0][0]).strip()
        if any(k in sim_txt.upper() for k in KNOWN):
          return "KNOWN", sim_txt
      break
    except Exception as e:
      print(
          f"[SIMBAD RETRY {attempt+1}/3] {type(e).__name__}: {e}", flush=True
      )
      time.sleep(2.0 * (attempt + 1))

  if not verified:
    return "SKIP", "SIMBAD_UNREACHABLE"

  try:
    vz = Vizier(row_limit=3)
    vz.TIMEOUT = 8
    vres = vz.query_region(
        coord, radius=rad_arcsec * u.arcsec, catalog=["B/vsx/vsx", "VII/294"]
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
        f"  [FINK NO_SIMBAD    | {kat:<22}] {row['obj_id']:<18} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1
    print(
        f"  [FINK SIMBAD_MATCH | {kat:<22}] {row['obj_id']:<18} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']} |"
        f" {row['simbad_detail']}",
        flush=True,
    )


print("=== LOVEC FINK PORTAL (V15 SAFE | 5.5H) SPUSTENY ===", flush=True)
t_grp, t_det = check_simbad_vsx(10.6847, 41.2687, rad_arcsec=12.0)
print(f"[SIMBAD TEST M31] -> {t_grp} ({t_det})", flush=True)
t_grp2, t_det2 = check_simbad_vsx(180.1234, 65.4321, rad_arcsec=5.0)
print(f"[SIMBAD TEST EMPTY] -> {t_grp2} ({t_det2})", flush=True)

t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
  fink_cls, kat = rng.choice(FINK_CLASSES)
  try:
    resp = S.post(
        FINK_LATESTS_URL,
        json={
            "class": fink_cls,
            "n": 80,
            "columns": "i:objectId,i:ra,i:dec,i:magpsf,i:ndethist,v:classification",
        },
        timeout=25,
    )
    if resp.status_code != 200:
      print(f"[INFO FINK] HTTP {resp.status_code} pre {fink_cls}", flush=True)
      time.sleep(5)
      continue

    items = resp.json()
    if not isinstance(items, list) or len(items) == 0:
      print(f"[INFO FINK] Prazdna odpoved pre {fink_cls}", flush=True)
      time.sleep(3)
      continue

    for item in items:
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
      ndet = int(item.get("i:ndethist", 0) or 0)

      if not np.isfinite(ra) or not np.isfinite(dec) or ndet < 3:
        continue

      grp, det = check_simbad_vsx(ra, dec, rad_arcsec=12.0)
      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_hit({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_FINK_PORTAL",
            "category": kat,
            "obj_id": oid,
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "visible_sk": dec > -15.0,
            "metrics": f"Class={fink_cls}|Mag={mag:.1f}|Ndet={ndet}",
            "match_group": grp,
            "simbad_detail": det,
        })
      time.sleep(0.5)

  except Exception as e:
    print(f"[INFO FINK] {type(e).__name__}: {e}", flush=True)
    time.sleep(5)

  mins = int((time.time() - t0) // 60)
  print(
      f"[FINK {mins:>3}m] Alertov: {STATS['alerts']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
  time.sleep(2)

print("=== BLOK FINK DOKONCENY - UKLADAM OBJEVY ===", flush=True)
