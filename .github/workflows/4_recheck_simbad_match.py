from datetime import datetime, timezone
from pathlib import Path
import re
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
import pandas as pd

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
NO_SIM_DIR = OUT / "NO_SIMBAD"
NO_SIM_DIR.mkdir(parents=True, exist_ok=True)
V_RECHECK = OUT / "visited_recheck_ids.txt"

checked_ids = (
    set(V_RECHECK.read_text(encoding="utf-8").splitlines())
    if V_RECHECK.exists()
    else set()
)

SIM = Simbad()
SIM.TIMEOUT = 15
SIM.ROW_LIMIT = 3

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
CAT_COUNTS = {}


def verify_coord(ra, dec, rad_arcsec=12.0):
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
    except Exception:
      time.sleep(2.0 * (attempt + 1))

  if not verified:
    return "UNVERIFIED", "RETRY_LATER"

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


def extract_clean_rows():
  candidates = []
  seen_local = set()
  csv_files = list(OUT.glob("*_SIMBAD_MATCH_ALL.csv")) + list(
      (OUT / "SIMBAD_MATCH").glob("*.csv")
  )

  for fpath in csv_files:
    if not fpath.exists():
      continue
    try:
      lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
      continue

    for line in lines:
      # Bezpecne zachyti len riadky zacinajuce ISO datumom (ignoruje rozbite HTML riadky)
      if not re.match(r"^202\d-\d{2}-\d{2}T", line):
        continue
      parts = line.split(",")
      if len(parts) < 9:
        continue

      utc, source, category, obj_id, ra_s, dec_s, vis_sk, metrics = parts[:8]
      obj_id = obj_id.strip()
      if not obj_id or obj_id in checked_ids or obj_id in seen_local:
        continue

      try:
        ra = float(ra_s)
        dec = float(dec_s)
      except ValueError:
        continue

      # Prioritne skore: slabsie hviezdy (G >= 14.0), vysoke RUWE, TESS a FINK maju najvyssiu sancu na NO_SIMBAD
      prio = 0
      if "TESS" in source or "FINK" in source or "FAINT" in source:
        prio += 100
      m_g = re.search(r"G=([0-9.]+)", metrics)
      if m_g:
        g_val = float(m_g.group(1))
        if g_val >= 15.0:
          prio += 80
        elif g_val >= 13.5:
          prio += 40
        else:
          prio -= 20  # Velmi jasne hviezdy G < 13.5 su takmer vzdy v SIMBADe
      m_ruwe = re.search(r"RUWE=([0-9.]+)", metrics)
      if m_ruwe and float(m_ruwe.group(1)) >= 10.0:
        prio += 25

      seen_local.add(obj_id)
      candidates.append({
          "prio": prio,
          "utc": utc.strip(),
          "source": source.strip(),
          "category": category.strip(),
          "obj_id": obj_id,
          "ra": round(ra, 6),
          "dec": round(dec, 6),
          "visible_sk": vis_sk.strip(),
          "metrics": metrics.strip(),
      })

  candidates.sort(key=lambda x: x["prio"], reverse=True)
  return candidates


def save_verified_no_simbad(row):
  source = row["source"].upper()
  if "GAIA" in source:
    prefix = "GAIA"
  elif "TESS" in source:
    prefix = "TESS"
  elif "FINK" in source or "ZTF" in source:
    prefix = "FINK"
  else:
    prefix = "ASTRO"

  kat = row["category"]
  out_row = {
      "utc_verified": datetime.now(timezone.utc).isoformat(timespec="seconds"),
      "orig_utc": row["utc"],
      "source": row["source"],
      "category": kat,
      "obj_id": row["obj_id"],
      "ra": row["ra"],
      "dec": row["dec"],
      "visible_sk": row["visible_sk"],
      "metrics": row["metrics"],
      "match_group": "NO_SIMBAD",
      "simbad_detail": "100%_NEW_VERIFIED",
  }
  df = pd.DataFrame([out_row])

  # 1. Hlavny prehladovy subor v OBJEVY/NO_SIMBAD/
  master_file = NO_SIM_DIR / "00_VSETKY_NO_SIMBAD_PREHLED.csv"
  df.to_csv(master_file, mode="a", header=not master_file.exists(), index=False)

  # 2. Subor podla zdroja v OBJEVY/
  src_all_file = OUT / f"{prefix}_NO_SIMBAD_ALL.csv"
  df.to_csv(
      src_all_file, mode="a", header=not src_all_file.exists(), index=False
  )

  # 3. Konkretny subor kategorie v OBJEVY/NO_SIMBAD/
  cat_file = NO_SIM_DIR / f"{prefix}_NO_SIMBAD_{kat}.csv"
  df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)

  key = f"{prefix} -> {kat}"
  CAT_COUNTS[key] = CAT_COUNTS.get(key, 0) + 1
  print(
      f"  [NOVY NO_SIMBAD | {key:<32}] {row['obj_id']:<28} | RA={row['ra']}"
      f" DEC={row['dec']} | {row['metrics']}",
      flush=True,
  )


print(
    "=== SPATNY OVEROVAC STARYCH SUBOROV (CISTE NO_SIMBAD DO KATEGORII) ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.2 * 3600.0

cands = extract_clean_rows()
print(
    f"Najdenych unikatnych kandidatov na overenie: {len(cands):,}", flush=True
)

checked_now = 0
found_now = 0

for c in cands:
  if time.time() >= t_end:
    break

  oid = c["obj_id"]
  checked_ids.add(oid)
  with open(V_RECHECK, "a", encoding="utf-8") as f:
    f.write(oid + "\n")

  grp, det = verify_coord(c["ra"], c["dec"], rad_arcsec=12.0)
  checked_now += 1

  if grp == "NO_SIMBAD":
    found_now += 1
    save_verified_no_simbad(c)

  if checked_now % 50 == 0:
    mins = int((time.time() - t0) // 60)
    print(
        f"[RECHECK {mins:>3}m] Preverenych: {checked_now:,} / {len(cands):,} |"
        f" Najdenych NO_SIMBAD: {found_now}",
        flush=True,
    )

  time.sleep(0.45)

print("\n=== SUHRN OVERENYCH NO_SIMBAD PODLA KATEGORII ===", flush=True)
for k, v in sorted(CAT_COUNTS.items()):
  print(f"  * {k:<35}: {v} objavov", flush=True)
print(
    f"CELKOM ULOZENYCH NOVYCH NO_SIMBAD OBJEVOV: {found_now}",
    flush=True,
)
