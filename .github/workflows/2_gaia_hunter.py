from datetime import datetime, timezone
from pathlib import Path
import random
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.gaia import Gaia
from astroquery.vizier import Vizier
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")
Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_SEEDS = OUT / "visited_gaia_seeds.txt"

visited = (
    set(V_SEEDS.read_text(encoding="utf-8").splitlines())
    if V_SEEDS.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-GaiaAI-Harvard/8.0"})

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
    "OPC",
    "CL*",
    "STREAM",
    "PSR",
    "NS*",
    "BH",
)
STATS = {"stars": 0, "no_simbad": 0, "simbad_match": 0}


def check_simbad_vsx(ra, dec, rad_arcsec=15.0):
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


def save_gaia(row):
  df = pd.DataFrame([row])
  grp, kat = row["match_group"], row["category"]
  all_file = OUT / f"GAIA_{grp}_ALL.csv"
  cat_file = OUT / grp / f"GAIA_{grp}_{kat}.csv"
  df.to_csv(all_file, mode="a", header=not all_file.exists(), index=False)
  df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)

  if grp == "NO_SIMBAD":
    STATS["no_simbad"] += 1
    print(
        f"  [GAIA NO_SIMBAD    | {kat:<18}] {row['obj_id']:<24} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1
    print(
        f"  [GAIA SIMBAD_MATCH | {kat:<18}] {row['obj_id']:<24} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )


print(
    "=== OSTRY LOVEC GAIA DR3 + AI (HARVARD SIMBAD | BRIGHT+FAINT) SPUSTENY ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0

for step in range(8000):
  if time.time() >= t_end:
    break
  rng = random.Random(step * 104729 + int(time.time()))
  r_start = rng.randint(1, 1800000000)
  faint_mode = (step % 2 == 1)
  seed_key = f"RIDX_{'F' if faint_mode else 'B'}_{r_start}"
  if seed_key in visited:
    continue
  visited.add(seed_key)
  with open(V_SEEDS, "a", encoding="utf-8") as f:
    f.write(seed_key + "\n")

  mag_cond = (
      "phot_g_mean_mag BETWEEN 16.0 AND 19.2"
      if faint_mode
      else "phot_g_mean_mag < 16.0"
  )

  try:
    query = (
        "SELECT TOP 2500 source_id, ra, dec, bp_rp, parallax, phot_g_mean_mag,"
        " ruwe, pmra, pmdec, radial_velocity_error FROM gaiadr3.gaia_source"
        f" WHERE random_index BETWEEN {r_start} AND {r_start + 350000} AND"
        f" parallax > 0.25 AND {mag_cond}"
    )
    job = Gaia.launch_job(query)
    df = job.get_results().to_pandas()
    df = df.dropna(
        subset=[
            "ra",
            "dec",
            "bp_rp",
            "parallax",
            "phot_g_mean_mag",
            "ruwe",
            "pmra",
            "pmdec",
        ]
    )
    if len(df) < 30:
      continue

    STATS["stars"] += len(df)
    df["vt"] = 4.74 * np.hypot(df["pmra"], df["pmdec"]) / df["parallax"]
    df["mg"] = df["phot_g_mean_mag"] + 5.0 * np.log10(df["parallax"] / 100.0)
    preds = IsolationForest(
        n_estimators=100, contamination=0.01, random_state=42
    ).fit_predict(df[["mg", "bp_rp", "ruwe", "vt"]].values)

    for i, row in enumerate(df.itertuples()):
      if time.time() >= t_end:
        break
      kat = None
      rv_err = (
          0.0
          if pd.isna(getattr(row, "radial_velocity_error", np.nan))
          else float(row.radial_velocity_error)
      )
      if row.ruwe > 3.2 and rv_err > 20.0:
        kat = "ISOLATED_BH"
      elif row.mg > 8.2 and row.bp_rp < 0.2 and row.vt > 260.0:
        kat = "NEUTRON_STAR"
      elif row.mg < -5.0 and row.bp_rp > 2.3:
        kat = "RED_SUPERGIANT"
      elif row.vt > 340.0 and row.ruwe < 1.35:
        kat = "STELLAR_STREAM"
      elif row.bp_rp < -0.3 and row.ruwe > 2.1:
        kat = "AGN_CANDIDATE"
      elif row.parallax > 1.5 and row.phot_g_mean_mag < 12.5 and row.vt < 15.0:
        kat = "OPEN_CLUSTER"
      elif preds[i] == -1:
        kat = "ANOMALY_CANDIDATE"

      if kat:
        rad = 45.0 if kat in ("OPEN_CLUSTER", "STELLAR_STREAM") else 15.0
        grp, det = check_simbad_vsx(float(row.ra), float(row.dec), rad)
        if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
          save_gaia({
              "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source": "GITHUB_GAIA_AI",
              "category": kat,
              "obj_id": f"Gaia DR3 {row.source_id}",
              "ra": round(float(row.ra), 6),
              "dec": round(float(row.dec), 6),
              "visible_sk": float(row.dec) > -15.0,
              "metrics": (
                  f"G={row.phot_g_mean_mag:.1f}|Mg={row.mg:.1f}|RUWE={row.ruwe:.1f}|Vt={row.vt:.0f}"
              ),
              "match_group": grp,
              "simbad_detail": det,
          })
  except Exception as e:
    print(f"[INFO GAIA] {type(e).__name__}: {e}", flush=True)

  mins = int((time.time() - t0) // 60)
  print(
      f"[GAIA {mins:>3}m] Hviezd: {STATS['stars']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )

print("=== BLOK GAIA DOKONCENY - UKLADAM OBJEVY ===", flush=True)
