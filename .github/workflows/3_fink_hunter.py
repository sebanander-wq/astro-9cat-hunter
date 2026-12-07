from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier
import pandas as pd
import requests

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_ALERTS = OUT / "visited_fink_alerts.txt"

visited = (
    set(V_ALERTS.read_text(encoding="utf-8").splitlines())
    if V_ALERTS.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-Fink/2.0"})
KNOWN = ("SN", "AGN", "QSO", "V*", "EB*", "PULS", "PSR", "BH", "PLANET")
STATS = {"alerts": 0, "no_simbad": 0, "simbad_match": 0}


def check_simbad_vsx(ra, dec):
  deg_r = 18.0 / 3600.0
  q = (
      "SELECT TOP 3 main_id, otype FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )
  sim_hit, sim_txt = False, ""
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
    vz.TIMEOUT = 5
    vres = vz.query_region(
        SkyCoord(ra=ra * u.deg, dec=dec * u.deg),
        radius=18.0 * u.arcsec,
        catalog=["B/vsx/vsx"],
    )
    if vres is not None and len(vres) > 0:
      return "KNOWN", "VSX_KNOWN"
  except Exception:
    pass
  return ("NO_SIMBAD" if not sim_hit else "SIMBAD_MATCH"), (
      "100%_NEW" if not sim_hit else sim_txt
  )


def save_fink(row):
  df = pd.DataFrame([row])
  grp, kat = row["match_group"], row["category"]
  df.to_csv(
      OUT / f"FINK_{grp}_ALL.csv",
      mode="a",
      header=not (OUT / f"FINK_{grp}_ALL.csv").exists(),
      index=False,
  )
  df.to_csv(
      OUT / grp / f"FINK_{grp}_{kat}.csv",
      mode="a",
      header=not (OUT / grp / f"FINK_{grp}_{kat}.csv").exists(),
      index=False,
  )
  if grp == "NO_SIMBAD":
    STATS["no_simbad"] += 1
    print(
        f"  [FINK NO_SIMBAD | {kat:<18}] {row['obj_id']:<22} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1


print("=== MOTOR 3: VERA C. RUBIN / ZTF (FINK BROKER) SPUSTENY ===", flush=True)
mapping = {
    "Unknown": "ANOMALY_CANDIDATE",
    "SN candidate": "SUPERNOVA",
    "Early SN Ia candidate": "SUPERNOVA",
    "Solar System candidate": "ASTEROID_COMET",
    "Microlensing candidate": "ISOLATED_BH",
    "AGN candidate": "AGN_CANDIDATE",
}

for fink_cls, kat in mapping.items():
  try:
    r = S.post(
        "https://fink-portal.org",
        json={"class": fink_cls, "n": 250},
        timeout=15,
    )
    if r.status_code != 200:
      continue
    alerts = r.json()
    STATS["alerts"] += len(alerts)
    for al in alerts:
      oid = str(al.get("i:objectId", "")).strip()
      ra, dec = float(al.get("i:ra", 0)), float(al.get("i:dec", 0))
      if not oid or oid in visited or (ra == 0 and dec == 0):
        continue
      visited.add(oid)
      with open(V_ALERTS, "a", encoding="utf-8") as f:
        f.write(oid + "\n")
      grp, det = check_simbad_vsx(ra, dec)
      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_fink({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_FINK_RUBIN",
            "category": kat,
            "obj_id": oid,
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "visible_sk": dec > -15.0,
            "metrics": fink_cls,
            "match_group": grp,
            "simbad_detail": det,
        })
  except Exception:
    continue

print(
    f"[FINK HOTOVO] Preverenych alertov: {STATS['alerts']} | NO_SIMBAD:"
    f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
    flush=True,
)
