import concurrent.futures
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import random
import threading
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.ensemble import IsolationForest
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_FIELDS = OUT / "visited_fields_gaia.txt"

LOCK = threading.Lock()
visited = (
    set(V_FIELDS.read_text(encoding="utf-8").splitlines())
    if V_FIELDS.exists()
    else set()
)

S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-GaiaAI/2.0"})
S.mount(
    "https://",
    HTTPAdapter(
        pool_connections=32,
        pool_maxsize=32,
        max_retries=Retry(total=2, backoff_factor=0.3),
    ),
)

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


def check_simbad_vsx(ra, dec, rad_arcsec=18.0):
  deg_r = rad_arcsec / 3600.0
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
  with LOCK:
    df = pd.DataFrame([row])
    grp, kat = row["match_group"], row["category"]
    df.to_csv(
        OUT / f"GAIA_{grp}_ALL.csv",
        mode="a",
        header=not (OUT / f"GAIA_{grp}_ALL.csv").exists(),
        index=False,
    )
    df.to_csv(
        OUT / grp / f"GAIA_{grp}_{kat}.csv",
        mode="a",
        header=not (OUT / grp / f"GAIA_{grp}_{kat}.csv").exists(),
        index=False,
    )
    if grp == "NO_SIMBAD":
      STATS["no_simbad"] += 1
      print(
          f"  [GAIA NO_SIMBAD | {kat:<18}] {row['obj_id']:<24} |"
          f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
          flush=True,
      )
    else:
      STATS["simbad_match"] += 1


def fetch_gaia_cone(ra_deg, dec_deg):
  adql = (
      "SELECT TOP 3000"
      " source_id,ra,dec,bp_rp,parallax,phot_g_mean_mag,ruwe,pmra,pmdec,radial_velocity_error"
      " FROM gaiadr3.gaia_source WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra_deg:.4f},{dec_deg:.4f},1.3))=1"
      " AND parallax > 0.2 AND phot_g_mean_mag < 16.2"
  )
  try:
    r = S.post(
        "https://esa.int",
        data={
            "request": "doQuery",
            "lang": "adql",
            "format": "csv",
            "query": adql,
        },
        timeout=25,
    )
    if r.status_code == 200 and len(r.text) > 120 and "source_id" in r.text:
      return pd.read_csv(StringIO(r.text))
  except Exception:
    pass

  adql_vz = (
      'SELECT TOP 3000 "Source" AS source_id, "RA_ICRS" AS ra, "DE_ICRS" AS'
      ' dec, "BP-RP" AS bp_rp, "Plx" AS parallax, "Gmag" AS phot_g_mean_mag,'
      ' "RUWE" AS ruwe, "pmRA" AS pmra, "pmDE" AS pmdec, 0.0 AS'
      ' radial_velocity_error FROM "I/355/gaiadr3" WHERE'
      f" CONTAINS(POINT('ICRS',\"RA_ICRS\",\"DE_ICRS\"),CIRCLE('ICRS',{ra_deg:.4f},{dec_deg:.4f},1.3))=1"
      ' AND "Plx" > 0.2 AND "Gmag" < 16.2'
  )
  try:
    rv = S.post(
        "https://unistra.fr",
        data={
            "request": "doQuery",
            "lang": "adql",
            "format": "csv",
            "query": adql_vz,
        },
        timeout=25,
    )
    if rv.status_code == 200 and len(rv.text) > 120 and "source_id" in rv.text:
      return pd.read_csv(StringIO(rv.text))
  except Exception:
    pass
  return pd.DataFrame()


def process_field(idx):
  rng = random.Random(idx * 9173 + int(time.time()))
  lg, bg = rng.uniform(0, 360), rng.uniform(-25, 25)
  fk = f"GAL_{lg:.2f}_{bg:.2f}"
  with LOCK:
    if fk in visited:
      return
    visited.add(fk)
    with open(V_FIELDS, "a", encoding="utf-8") as f:
      f.write(fk + "\n")

  g = SkyCoord(l=lg * u.deg, b=bg * u.deg, frame="galactic").icrs
  df = fetch_gaia_cone(g.ra.deg, g.dec.deg)
  if df.empty:
    return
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
    return

  with LOCK:
    STATS["stars"] += len(df)
  df["vt"] = 4.74 * np.hypot(df["pmra"], df["pmdec"]) / df["parallax"]
  df["mg"] = df["phot_g_mean_mag"] + 5.0 * np.log10(df["parallax"] / 100.0)
  feats = df[["mg", "bp_rp", "ruwe", "vt"]].values
  preds = IsolationForest(
      n_estimators=100, contamination=0.01, random_state=42
  ).fit_predict(feats)

  for i, row in enumerate(df.itertuples()):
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
      rad = 45.0 if kat in ("OPEN_CLUSTER", "STELLAR_STREAM") else 18.0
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


print("=== MOTOR 2: GAIA DR3 + AI ANOMALIE (16 VLAKIEN) ===", flush=True)
t0 = time.time()
t_end = t0 + 5.2 * 3600.0
for batch in range(0, 10000, 16):
  if time.time() >= t_end:
    break
  with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    list(ex.map(process_field, range(batch, batch + 16)))
  mins = int((time.time() - t0) // 60)
  print(
      f"[GAIA {mins:>3}m] Hviezd: {STATS['stars']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
