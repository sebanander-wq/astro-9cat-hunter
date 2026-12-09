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
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-ZTF-V2/2.0"})

ALERCE_URL = "https://alerce.online"
FINK_URL = "https://fink-portal.org"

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
    "=== VERZIA 2.0: RYCHLY ZBER ZTF / ALERCE + FINK (RAW) SPUSTENY ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
  ztf_cls, kat = rng.choice(ZTF_CLASSES)
  page = rng.randint(1, 40)
  batch = []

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
    else:
      print(
          f"[INFO ALeRCE HTTP {resp.status_code}] Prepinam na Fink...",
          flush=True,
      )
  except Exception as e:
    print(f"[INFO ALeRCE {type(e).__name__}] Prepinam na Fink...", flush=True)

  if not batch:
    try:
      r2 = S.post(
          FINK_URL,
          json={"class": "Unknown", "n": 100},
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
    except Exception as e2:
      print(f"[INFO Fink {type(e2).__name__}] Cakam 5s...", flush=True)
      time.sleep(5)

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
        "source": "GITHUB_ZTF_V2",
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
        f"  [+] Ulozenych +{len(new_rows)} ZTF/Fink kandidatov (napr."
        f" {new_rows[0]['obj_id']} | {new_rows[0]['category']})",
        flush=True,
    )

  mins = int((time.time() - t0) // 60)
  print(
      f"[ZTF V2 {mins:>3}m] Stiahnutych: {STATS['alerts']:,} | Ulozenych v"
      f" RAW_ZTF_FINK.csv: {STATS['saved']:,}",
      flush=True,
  )
  time.sleep(2)

print("=== BLOK ZTF V2 DOKONCENY ===", flush=True)
