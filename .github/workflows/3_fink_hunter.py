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
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-MultiBroker/9.1"})

ALERCE_OBJ_URL = "https://alerce.online"
FINK_LATESTS_URL = "https://fink-portal.org"
FINK_SSOCAND_URL = "https://fink-portal.org"
FINK_ANOMALY_URL = "https://fink-portal.org"
MPC_NEOCP_URL = "https://minorplanetcenter.net"
SIMBAD_TAP_URL = "https://unistra.fr"

ALERCE_CLASSES = [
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

FINK_CLASSES = [
    ("Early SN Ia candidate", "SUPERNOVA_IA"),
    ("SN candidate", "SUPERNOVA_CAND"),
    ("Solar System candidate", "COMET_OR_ASTEROID"),
    ("Cataclysmic Variable", "CV_NOVA"),
    ("AGN", "AGN_TRANSIENT"),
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
    "=== MULTI-BROKER v9.1 (ALERCE + FINK SSO/ANOMALY + IAU MPC) SPUSTENY ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
  mode = rng.choice(["ALERCE", "FINK_LATEST", "FINK_SSO", "FINK_ANOMALY", "MPC_NEOCP"])
  batch = []
  src_tag = "GITHUB_ZTF_ALERCE"

  try:
    if mode == "ALERCE":
      ztf_cls, kat = rng.choice(ALERCE_CLASSES)
      page = rng.randint(1, 25)
      resp = S.get(
          ALERCE_OBJ_URL,
          params={
              "classifier": "lc_classifier",
              "class": ztf_cls,
              "probability": 0.75,
              "ndet": 5,
              "page_size": 40,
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
              f"ALeRCE={ztf_cls}|Prob={float(it.get('probability',0)):.2f}|Ndet={int(it.get('ndet',0))}",
          ))

    elif mode == "FINK_SSO":
      src_tag = "GITHUB_FINK_SSO"
      r = S.post(FINK_SSOCAND_URL, json={"kind": "orbParams", "n": 40}, timeout=15)
      if r.status_code == 200:
        for it in r.json():
          oid = str(it.get("i:objectId", it.get("d:ssoCandId", ""))).strip()
          batch.append((
              oid,
              float(it.get("i:ra", np.nan)),
              float(it.get("i:dec", np.nan)),
              "COMET_OR_ASTEROID",
              f"Fink_SSO_Cand|a={it.get('a','?')}|e={it.get('e','?')}",
          ))

    elif mode == "FINK_ANOMALY":
      src_tag = "GITHUB_FINK_ANOMALY"
      r = S.post(FINK_ANOMALY_URL, json={"n": 40}, timeout=15)
      if r.status_code == 200:
        for it in r.json():
          batch.append((
              str(it.get("i:objectId", "")).strip(),
              float(it.get("i:ra", np.nan)),
              float(it.get("i:dec", np.nan)),
              "FINK_AI_ANOMALY",
              f"Fink_AnomalyScore={it.get('d:anomaly_score','?')}",
          ))

    elif mode == "MPC_NEOCP":
      src_tag = "GITHUB_IAU_MPC"
      r = S.get(MPC_NEOCP_URL, timeout=15)
      if r.status_code == 200:
        for line in r.text.splitlines():
          parts = line.split()
          if len(parts) >= 8:
            try:
              desig = parts[0]
              ra_deg = float(parts[5]) * 15.0
              dec_deg = float(parts[6])
              vmag = parts[7]
              batch.append((
                  f"MPC_{desig}",
                  ra_deg,
                  dec_deg,
                  "NEO_COMET_UNCONFIRMED",
                  f"IAU_MPC_NEOCP|Vmag={vmag}",
              ))
            except Exception:
              pass

    else:
      src_tag = "GITHUB_FINK_ZTF"
      fink_cls, kat = rng.choice(FINK_CLASSES)
      r = S.post(
          FINK_LATESTS_URL,
          json={
              "class": fink_cls,
              "n": 40,
              "columns": "i:objectId,i:ra,i:dec",
          },
          timeout=15,
      )
      if r.status_code == 200:
        for it in r.json():
          batch.append((
              str(it.get("i:objectId", "")).strip(),
              float(it.get("i:ra", np.nan)),
              float(it.get("i:dec", np.nan)),
              kat,
              f"FinkClass={fink_cls}",
          ))

  except Exception as e:
    print(f"[INFO {mode}] {type(e).__name__}: {e}", flush=True)
    time.sleep(4)
    continue

  for oid, ra, dec, kat, met in batch:
    if time.time() >= t_end:
      break
    if not oid or oid in visited or not np.isfinite(ra) or not np.isfinite(dec):
      continue
    visited.add(oid)
    with open(V_FINK, "a", encoding="utf-8") as f:
      f.write(oid + "\n")

    STATS["alerts"] += 1
    if kat in ("COMET_OR_ASTEROID", "NEO_COMET_UNCONFIRMED"):
      grp, det = "NO_SIMBAD", "MOVING_SOLAR_SYSTEM_OBJ"
    else:
      grp, det = check_simbad_vsx(ra, dec, rad_arcsec=12.0)

    if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
      save_hit({
          "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "source": src_tag,
          "category": kat,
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

print("=== BLOK ZTF DOKONCENY - UKLADAM OBJEVY ===", flush=True)
