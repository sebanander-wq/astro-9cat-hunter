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
import lightkurve as lk
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.ensemble import IsolationForest
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
DIR_NO = OUT / "NO_SIMBAD"
DIR_SM = OUT / "SIMBAD_MATCH"
for d in (OUT, DIR_NO, DIR_SM):
  d.mkdir(parents=True, exist_ok=True)

VISITED_FIELDS_FILE = OUT / "visited_fields.txt"
VISITED_TICS_FILE = OUT / "visited_tics.txt"

LOCK = threading.Lock()
v_fields = (
    set(VISITED_FIELDS_FILE.read_text(encoding="utf-8").splitlines())
    if VISITED_FIELDS_FILE.exists()
    else set()
)
v_tics = (
    set(VISITED_TICS_FILE.read_text(encoding="utf-8").splitlines())
    if VISITED_TICS_FILE.exists()
    else set()
)

S = requests.Session()
S.headers.update(
    {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AstroHunter/2.1"}
)
S.mount(
    "https://",
    HTTPAdapter(
        pool_connections=32,
        pool_maxsize=32,
        max_retries=Retry(
            total=2, backoff_factor=0.3, status_forcelist=[429, 502, 503, 504]
        ),
    ),
)

KNOWN_OTYPES = (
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
STATS = {
    "gaia_stars": 0,
    "tess_curves": 0,
    "fink_alerts": 0,
    "no_simbad": 0,
    "simbad_match": 0,
}


def save_hit(row):
  with LOCK:
    df = pd.DataFrame([row])
    grp = row["match_group"]
    kat = row["category"]
    main_csv = OUT / f"{grp}_ALL_9CAT.csv"
    sub_csv = OUT / grp / f"{grp}_{kat}.csv"
    df.to_csv(main_csv, mode="a", header=not main_csv.exists(), index=False)
    df.to_csv(sub_csv, mode="a", header=not sub_csv.exists(), index=False)
    if grp == "NO_SIMBAD":
      STATS["no_simbad"] += 1
      print(
          f"  [NO_SIMBAD    | {kat:<18}] {row['obj_id']:<24} |"
          f" RA={row['ra']:<9} DEC={row['dec']:<9} | {row['metrics']}",
          flush=True,
      )
    else:
      STATS["simbad_match"] += 1
def classify_catalogs(ra, dec, rad_arcsec=18.0):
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
        if any(k in sim_txt.upper() for k in KNOWN_OTYPES):
          return "KNOWN", sim_txt
    else:
      return "SIMBAD_MATCH", f"SIMBAD_HTTP_{r.status_code}"
  except Exception:
    return "SIMBAD_MATCH", "SIMBAD_TIMEOUT_SAVED"

  try:
    vz = Vizier(row_limit=3)
    vz.TIMEOUT = 5
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
    vres = vz.query_region(
        c, radius=rad_arcsec * u.arcsec, catalog=["B/vsx/vsx", "VII/294"]
    )
    if vres is not None and len(vres) > 0:
      return "KNOWN", "VSX_OR_TOI"
  except Exception:
    pass

  if not sim_hit:
    return "NO_SIMBAD", "100%_NEW"
  return "SIMBAD_MATCH", sim_txt
def scan_rubin_fink():
  print(
      "[FAZA A] Skenujem najnovsie tranzienty Vera C. Rubin / Fink...",
      flush=True,
  )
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
          json={"class": fink_cls, "n": 150},
          timeout=12,
      )
      if r.status_code != 200:
        continue
      alerts = r.json()
      with LOCK:
        STATS["fink_alerts"] += len(alerts)
      for al in alerts:
        ra, dec = float(al.get("i:ra", 0)), float(al.get("i:dec", 0))
        oid = str(al.get("i:objectId", "")).strip()
        if not oid or (ra == 0 and dec == 0):
          continue
        grp, det = classify_catalogs(ra, dec, 18.0)
        if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
          save_hit({
              "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source": "GITHUB_RUBIN_FINK",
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


def query_gaia_post(ra_deg, dec_deg):
  adql = (
      "SELECT TOP 4000"
      " source_id,ra,dec,bp_rp,parallax,phot_g_mean_mag,ruwe,pmra,pmdec,radial_velocity_error"
      " FROM gaiadr3.gaia_source WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra_deg:.4f},{dec_deg:.4f},1.4))=1"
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
        timeout=15,
    )
    if r.status_code == 200 and len(r.text) > 120 and "source_id" in r.text:
      return pd.read_csv(StringIO(r.text))
  except Exception:
    pass

  adql_vz = (
      'SELECT TOP 4000 "Source" AS source_id, "RA_ICRS" AS ra, "DE_ICRS" AS'
      ' dec, "BP-RP" AS bp_rp, "Plx" AS parallax, "Gmag" AS phot_g_mean_mag,'
      ' "RUWE" AS ruwe, "pmRA" AS pmra, "pmDE" AS pmdec, 0.0 AS'
      ' radial_velocity_error FROM "I/355/gaiadr3" WHERE'
      f" CONTAINS(POINT('ICRS',\"RA_ICRS\",\"DE_ICRS\"),CIRCLE('ICRS',{ra_deg:.4f},{dec_deg:.4f},1.4))=1"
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
        timeout=15,
    )
    if rv.status_code == 200 and len(rv.text) > 120 and "source_id" in rv.text:
      return pd.read_csv(StringIO(rv.text))
  except Exception:
    pass
  return pd.DataFrame()


def scan_gaia_field(idx):
  rng = random.Random(idx * 7919 + int(time.time()))
  lg, bg = rng.uniform(0, 360), rng.uniform(-22, 22)
  fk = f"GAL_{lg:.2f}_{bg:.2f}"
  with LOCK:
    if fk in v_fields:
      return
    v_fields.add(fk)
    with open(VISITED_FIELDS_FILE, "a", encoding="utf-8") as f:
      f.write(fk + "\n")

  g = SkyCoord(l=lg * u.deg, b=bg * u.deg, frame="galactic").icrs
  df = query_gaia_post(g.ra.deg, g.dec.deg)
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
  if len(df) < 25:
    return

  with LOCK:
    STATS["gaia_stars"] += len(df)
  df["vt"] = 4.74 * np.hypot(df["pmra"], df["pmdec"]) / df["parallax"]
  df["mg"] = df["phot_g_mean_mag"] + 5.0 * np.log10(df["parallax"] / 100.0)
  preds = IsolationForest(
      n_estimators=80, contamination=0.01, random_state=42
  ).fit_predict(df[["mg", "bp_rp", "ruwe", "vt"]].values)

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
      grp, det = classify_catalogs(float(row.ra), float(row.dec), rad)
      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_hit({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_GAIA_DR3",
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


def scan_tess_mast_cone(idx):
  rng = random.Random(idx * 3571 + int(time.time()))
  ra0, dec0 = rng.uniform(0, 360), rng.uniform(-78, 78)
  t_cone_start = time.time()
  try:
    sr = lk.search_lightcurve(
        f"{ra0:.3f} {dec0:.3f}", radius=1500, mission="TESS", author="SPOC"
    )
    if len(sr) == 0:
      return
    for item in sr[:10]:
      if time.time() - t_cone_start > 45.0:
        break
      tname = str(item.target_name).strip()
      with LOCK:
        if tname in v_tics:
          continue
        v_tics.add(tname)
        STATS["tess_curves"] += 1
        with open(VISITED_TICS_FILE, "a", encoding="utf-8") as f:
          f.write(tname + "\n")

      lc = item.download().remove_nans().normalize()
      if len(lc) < 400:
        continue
      y = lc.flux.value
      med, std = np.nanmedian(y), np.nanstd(y)
      if std < 0.0008 or std > 0.45:
        continue

      bls = lc.to_periodogram(method="bls", period=np.linspace(0.5, 12.0, 750))
      bper, bsnr, bdepth = (
          float(bls.period_at_max_power.value),
          float(np.max(bls.snr)),
          float(bls.depth_at_max_power),
      )
      ls = lc.to_periodogram(
          method="lombscargle", minimum_period=0.005, maximum_period=10.0
      )
      lper, lpow = float(ls.period_at_max_power.value), float(np.max(ls.power))
      lfap = float(ls.false_alarm_probability(lpow))

      kat, met = None, ""
      if bsnr > 9.5 and 0.0005 <= bdepth <= 0.035 and lpow < 0.35:
        kat, met = (
            "CTOI_CANDIDATE",
            f"P={bper:.3f}d|SNR={bsnr:.1f}|Depth={bdepth*100:.2f}%",
        )
      elif bsnr > 12.0 and bdepth > 0.035:
        kat, met = (
            "EB_CANDIDATE",
            f"P={bper:.3f}d|SNR={bsnr:.1f}|Depth={bdepth*100:.1f}%",
        )
      elif 0.005 <= lper <= 0.08 and lfap < 1e-12 and lpow > 0.15:
        kat, met = "NEUTRON_STAR", f"P={lper*24:.2f}h|Pow={lpow:.2f}"
      elif lfap < 1e-15 and lpow > 0.25:
        kat, met = "VARIABLE_CANDIDATE", f"P={lper:.3f}d|Pow={lpow:.2f}"
      elif np.max(y) - med > 6.5 * std and np.sum(y > med + 4.5 * std) >= 4:
        kat, met = "SUPERNOVA", f"Flare={(np.max(y)-med)/std:.1f}sigma"

      if kat:
        grp, det = classify_catalogs(float(lc.ra), float(lc.dec), 18.0)
        if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
          save_hit({
              "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source": "GITHUB_TESS_SPOC",
              "category": kat,
              "obj_id": f"TIC {tname}",
              "ra": round(float(lc.ra), 6),
              "dec": round(float(lc.dec), 6),
              "visible_sk": float(lc.dec) > -15.0,
              "metrics": met,
              "match_group": grp,
              "simbad_detail": det,
          })
  except Exception:
    pass
print("=== GITHUB ACTIONS 24/7 9-CAT LOVEC SPUSTENY ===", flush=True)
t_start = time.time()
t_end = t_start + 5.25 * 3600.0

scan_rubin_fink()
print(
    f"[FINK HOTOVO] Alertov: {STATS['fink_alerts']} | NO_SIMBAD:"
    f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
    flush=True,
)

for step in range(10000):
  if time.time() >= t_end:
    break
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(scan_gaia_field, range(step * 8, step * 8 + 8)))
  scan_tess_mast_cone(step)
  mins = int((time.time() - t_start) // 60)
  print(
      f"[{mins:>3} min] Gaia hviezd: {STATS['gaia_stars']:,} | TESS kriviek:"
      f" {STATS['tess_curves']:,} | NO_SIMBAD: {STATS['no_simbad']} |"
      f" SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )

print("=== 5.25H BLOK DOKONCENY - UKLADAM DO REPOZITARA ===", flush=True)


