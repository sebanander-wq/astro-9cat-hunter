from datetime import datetime, timezone
from pathlib import Path
import random
import time
import warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
OUT.mkdir(parents=True, exist_ok=True)
V_FINK = OUT / "visited_fink_ids.txt"
RAW_FILE = OUT / "RAW_ZTF_FINK.csv"

visited = (
    set(V_FINK.read_text(encoding="utf-8").splitlines())
    if V_FINK.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-MultiBroker-V2/2.0"})

ALERCE_URL = "https://api.alerce.online/ztf/v1/objects/"
FINK_ZTF_URL = "https://api.ztf.fink-portal.org/ "
FINK_LSST_URL = "https://api.lsst.fink-portal.org/"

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

STATS = {"alerts": 0, "saved": 0}

print(
    "=== VERZIA 2.0: RYCHLY ZBER ZTF (ALeRCE + Fink) + RUBIN/LSST SPUSTENY ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
  mode = rng.choice(["ALERCE", "ALERCE", "FINK_ZTF", "FINK_LSST"])
  batch = []

  if mode == "ALERCE":
    ztf_cls, kat = rng.choice(ZTF_CLASSES)
    page = rng.randint(1, 40)
    try:
      resp = S.get(
          ALERCE_URL,
          params={
              "classifier": "lc_classifier",
              "class_name": ztf_cls,
              "probability": 0.72,
              "ndet": 5,
              "page_size": 100,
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
      pass

  elif mode == "FINK_ZTF":
    f_cls = rng.choice([
        "Unknown",
        "SN candidate",
        "Early SN Ia candidate",
        "Kilonova candidate",
        "Microlensing candidate",
    ])
    try:
      r2 = S.post(FINK_ZTF_URL, json={"class": f_cls, "n": 100}, timeout=15)
      if r2.status_code == 200:
        for it in r2.json():
          batch.append((
              str(it.get("i:objectId", "")).strip(),
              float(it.get("i:ra", np.nan)),
              float(it.get("i:dec", np.nan)),
              f"FINK_ZTF_{f_cls.upper().replace(' ', '_')}",
              f"FinkZTF|Class={f_cls}|Mag={float(it.get('i:magpsf', 0)):.2f}",
          ))
    except Exception:
      pass

  elif mode == "FINK_LSST":
    try:
      r3 = S.post(FINK_LSST_URL, json={"class": "Unknown", "n": 100}, timeout=15)
      if r3.status_code == 200:
        for it in r3.json():
          oid = str(it.get("r:diaObjectId", it.get("i:objectId", ""))).strip()
          ra = float(it.get("r:ra", it.get("i:ra", np.nan)))
          dec = float(it.get("r:dec", it.get("i:dec", np.nan)))
          batch.append((
              f"LSST_{oid}",
              ra,
              dec,
              "RUBIN_LSST_UNKNOWN",
              "FinkLSST|Rubin_Live_Alert",
          ))
    except Exception:
      pass

  new_rows = []
  for oid, ra, dec, obj_kat, met in batch:
    if not oid or oid in visited or not np.isfinite(ra) or not np.isfinite(dec):
      continue
    visited.add(oid)
    with open(V_FINK, "a", encoding="utf-8") as f:
      f.write(oid + "\n")

    STATS["alerts"] += 1
    new_rows.append({
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": f"GITHUB_{mode}",
        "category": obj_kat,
        "obj_id": oid,
        "ra": round(ra, 6),
        "dec": round(dec, 6),
        "visible_sk": dec > -15.0,
        "metrics": met,
    })

  if new_rows:
    df_new = pd.DataFrame(new_rows)
    df_new.to_csv(RAW_FILE, mode="a", header=not RAW_FILE.exists(), index=False)
    STATS["saved"] += len(new_rows)
    print(
        f"  [+] Ulozenych +{len(new_rows)} kandidatov ({mode} | napr."
        f" {new_rows[0]['obj_id']})",
        flush=True,
    )

  mins = int((time.time() - t0) // 60)
  print(
      f"[ZTF/LSST V2 {mins:>3}m] Stiahnutych: {STATS['alerts']:,} | Ulozenych v"
      f" RAW_ZTF_FINK.csv: {STATS['saved']:,}",
      flush=True,
  )
  time.sleep(2)

print("=== BLOK ZTF/LSST V2 DOKONCENY ===", flush=True)
