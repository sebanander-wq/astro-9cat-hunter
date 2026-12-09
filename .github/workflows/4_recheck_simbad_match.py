from datetime import datetime, timezone
from pathlib import Path
import re
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier
import pandas as pd
import requests

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
NO_SIM_DIR = OUT / "NO_SIMBAD"
NO_SIM_DIR.mkdir(parents=True, exist_ok=True)
V_RECHECK = OUT / "visited_recheck_ids.txt"

visited = (
    set(V_RECHECK.read_text(encoding="utf-8").splitlines())
    if V_RECHECK.exists()
    else set()
)

S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-Recheck-Harvard/16.0"})

SIMBAD_URLS = [
    "https://harvard.edu",
    "https://unistra.fr",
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


def parse_ra_dec(val):
  if pd.isna(val):
    return None
  s = str(val).strip()
  try:
    return float(s)
  except ValueError:
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def check_simbad_fast(ra, dec, rad_arcsec=12.0):
  deg_r = rad_arcsec / 3600.0
  q = (
      "SELECT TOP 3 main_id, otype FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )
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
        lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
        if len(lines) > 1:
          sim_txt = lines[1].replace('"', "")
          if any(k in sim_txt.upper() for k in KNOWN):
            return "KNOWN", sim_txt
          return "SIMBAD_MATCH", sim_txt
        return "NO_SIMBAD", "100%_NEW"
    except Exception:
      continue
  return "RETRY", "API_TIMEOUT"


print("=== RYCHLY SPATNY OVEROVAC (HARVARD SIMBAD) SPUSTENY ===", flush=True)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0

candidates = []
for csv_file in sorted(OUT.rglob("*.csv")):
  if "NO_SIMBAD" in csv_file.parts:
    continue
  try:
    df = pd.read_csv(csv_file, on_bad_lines="skip")
    if "ra" not in df.columns or "dec" not in df.columns:
      continue
    for _, r in df.iterrows():
      oid = str(r.get("obj_id", "")).strip()
      if not oid or oid in visited:
        continue
      ra = parse_ra_dec(r.get("ra"))
      dec = parse_ra_dec(r.get("dec"))
      if ra is None or dec is None:
        continue
      candidates.append({
          "source": str(r.get("source", csv_file.stem)),
          "category": str(r.get("category", "UNCATEGORIZED")),
          "obj_id": oid,
          "ra": round(ra, 6),
          "dec": round(dec, 6),
          "metrics": str(r.get("metrics", "")),
      })
  except Exception:
    continue

# Odstranenie duplicit podla obj_id
uniq = {}
for c in candidates:
  if c["obj_id"] not in uniq:
    uniq[c["obj_id"]] = c
todo = list(uniq.values())

print(f"Unikatnych kandidatov na overenie: {len(todo):,}", flush=True)

checked, found_new = 0, 0
all_new_file = NO_SIM_DIR / "00_VSETKY_NO_SIMBAD_PREHLED.csv"

for item in todo:
  if time.time() >= t_end:
    break
  oid = item["obj_id"]
  visited.add(oid)
  with open(V_RECHECK, "a", encoding="utf-8") as f:
    f.write(oid + "\n")

  checked += 1
  status, det = check_simbad_fast(item["ra"], item["dec"], rad_arcsec=12.0)

  if status == "NO_SIMBAD":
    # Doplnkova kontrola katalogu VSX/TOI len pre ciste NO_SIMBAD
    try:
      vz = Vizier(row_limit=3)
      vz.TIMEOUT = 5
      vres = vz.query_region(
          SkyCoord(ra=item["ra"] * u.deg, dec=item["dec"] * u.deg),
          radius=12.0 * u.arcsec,
          catalog=["B/vsx/vsx", "VII/294"],
      )
      if vres is not None and len(vres) > 0:
        status = "KNOWN"
    except Exception:
      pass

  if status == "NO_SIMBAD":
    found_new += 1
    kat = re.sub(r"[^A-Za-z0-9_-]", "_", item["category"])
    row_out = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": item["source"],
        "category": kat,
        "obj_id": oid,
        "ra": item["ra"],
        "dec": item["dec"],
        "visible_sk": item["dec"] > -15.0,
        "metrics": item["metrics"],
        "match_group": "NO_SIMBAD",
        "simbad_detail": det,
    }
    df_row = pd.DataFrame([row_out])
    df_row.to_csv(
        all_new_file, mode="a", header=not all_new_file.exists(), index=False
    )
    cat_file = NO_SIM_DIR / f"RECHECK_NO_SIMBAD_{kat}.csv"
    df_row.to_csv(
        cat_file, mode="a", header=not cat_file.exists(), index=False
    )
    print(
        f"  [NOVY NO_SIMBAD #{found_new:<4} | {kat:<18}] {oid:<22} |"
        f" RA={item['ra']} DEC={item['dec']} | {item['metrics']}",
        flush=True,
    )

  if checked % 100 == 0:
    mins = int((time.time() - t0) // 60)
    print(
        f"[RECHECK {mins:>3}m] Preverenych: {checked:,} / {len(todo):,} |"
        f" Najdenych NO_SIMBAD: {found_new}",
        flush=True,
    )
  time.sleep(0.15)

print(
    f"=== BLOK DOKONCENY: Preverenych {checked:,}, ulozenych NO_SIMBAD:"
    f" {found_new} ===",
    flush=True,
)
