import concurrent.futures
from datetime import datetime, timezone
from pathlib import Path
import random
import threading
import time
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.gaia import Gaia
from astroquery.mast import Catalogs, Observations
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
import lightkurve as lk
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.ensemble import IsolationForest
from urllib3.util.retry import Retry

OUT_DIR = Path("OBJEVY")
DIR_NO_SIMBAD = OUT_DIR / "NO_SIMBAD"
DIR_SIMBAD_MATCH = OUT_DIR / "SIMBAD_MATCH"
for d in (OUT_DIR, DIR_NO_SIMBAD, DIR_SIMBAD_MATCH):
  d.mkdir(parents=True, exist_ok=True)

CSV_NO_SIMBAD = OUT_DIR / "NO_SIMBAD_ALL_9CAT.csv"
CSV_SIMBAD_MATCH = OUT_DIR / "SIMBAD_MATCH_ALL_9CAT.csv"
VISITED_TICS = OUT_DIR / "visited_tics.txt"
VISITED_FIELDS = OUT_DIR / "visited_fields.txt"

Gaia.TIMEOUT, Observations.TIMEOUT, Catalogs.TIMEOUT = 8, 8, 8
LOCK = threading.Lock()
v_tics = (
    set(VISITED_TICS.read_text(encoding="utf-8").splitlines())
    if VISITED_TICS.exists()
    else set()
)
v_fields = (
    set(VISITED_FIELDS.read_text(encoding="utf-8").splitlines())
    if VISITED_FIELDS.exists()
    else set()
)

SESSION = requests.Session()
SESSION.mount(
    "https://",
    HTTPAdapter(
        pool_connections=64,
        pool_maxsize=64,
        max_retries=Retry(total=1, backoff_factor=0.3),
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
def save_hit(row):
  with LOCK:
    df = pd.DataFrame([row])
    kat = row["category"]
    if row["match_group"] == "NO_SIMBAD":
      df.to_csv(
          CSV_NO_SIMBAD, mode="a", header=not CSV_NO_SIMBAD.exists(), index=False
      )
      kf = DIR_NO_SIMBAD / f"NO_SIMBAD_{kat}.csv"
      df.to_csv(kf, mode="a", header=not kf.exists(), index=False)
      print(
          f"[CLOUD NO_SIMBAD    | {kat:<18}] {row['obj_id']:<22} |"
          f" RA={row['ra']:<9} DEC={row['dec']:<9} | {row['metrics']}",
          flush=True,
      )
    else:
      df.to_csv(
          CSV_SIMBAD_MATCH,
          mode="a",
          header=not CSV_SIMBAD_MATCH.exists(),
          index=False,
      )
      kf = DIR_SIMBAD_MATCH / f"SIMBAD_MATCH_{kat}.csv"
      df.to_csv(kf, mode="a", header=not kf.exists(), index=False)


def check_simbad_vsx(ra, dec, radius_arcsec=18.0):
  c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
  sim_hit, sim_txt = False, ""
  try:
    sb = Simbad()
    sb.add_votable_fields("otype")
    sb.TIMEOUT = 4
    res = sb.query_region(c, radius=radius_arcsec * u.arcsec)
    if res is not None and len(res) > 0:
      sim_hit = True
      oid_col = "main_id" if "main_id" in res.colnames else res.colnames[0]
      ot_col = "otype" if "otype" in res.colnames else res.colnames[-1]
      sim_txt = f"{res[oid_col][0]} ({res[ot_col][0]})"
      if any(k in sim_txt.upper() for k in KNOWN_OTYPES):
        return "KNOWN", sim_txt
  except Exception:
    return "ERR", ""

  try:
    vz = Vizier(row_limit=3)
    vz.TIMEOUT = 4
    vres = vz.query_region(
        c, radius=radius_arcsec * u.arcsec, catalog=["B/vsx/vsx", "VII/294"]
    )
    if vres is not None and len(vres) > 0:
      return "KNOWN", "VSX_OR_TOI"
  except Exception:
    pass

  return ("NO_SIMBAD" if not sim_hit else "SIMBAD_MATCH"), (
      "100%_NEW" if not sim_hit else sim_txt
  )
def analyze_tess_row(row_info):
  tic, data_url, sek = row_info
  with LOCK:
    if tic in v_tics:
      return
    v_tics.add(tic)
    with open(VISITED_TICS, "a", encoding="utf-8") as f:
      f.write(tic + "\n")
  try:
    r = SESSION.get(f"https://stsci.edu{data_url}", timeout=12)
    if r.status_code != 200:
      return
    tmp = OUT_DIR / f"tmp_{tic}.fits"
    tmp.write_bytes(r.content)
    lc = lk.read(str(tmp)).remove_nans().normalize()
    tmp.unlink(missing_ok=True)
    if len(lc) < 400:
      return
    t, y = lc.time.value, lc.flux.value
    med, std = np.nanmedian(y), np.nanstd(y)
    if std < 0.0008 or std > 0.45:
      return

    bls = lc.to_periodogram(method="bls", period=np.linspace(0.5, 12.0, 1000))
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

    kat, metrics = None, ""
    if bsnr > 9.5 and 0.0005 <= bdepth <= 0.035 and lpow < 0.35:
      kat, metrics = (
          "CTOI_CANDIDATE",
          f"P={bper:.3f}d|SNR={bsnr:.1f}|Depth={bdepth*100:.2f}%",
      )
    elif bsnr > 12.0 and bdepth > 0.035:
      kat, metrics = (
          "EB_CANDIDATE",
          f"P={bper:.3f}d|SNR={bsnr:.1f}|Depth={bdepth*100:.1f}%",
      )
    elif 0.005 <= lper <= 0.08 and lfap < 1e-12 and lpow > 0.15:
      kat, metrics = "NEUTRON_STAR", f"P={lper*24:.2f}h|Pow={lpow:.2f}"
    elif lfap < 1e-15 and lpow > 0.25:
      kat, metrics = "VARIABLE_CANDIDATE", f"P={lper:.3f}d|Pow={lpow:.2f}"
    elif np.max(y) - med > 6.5 * std and np.sum(y > med + 4.5 * std) >= 4:
      kat, metrics = "SUPERNOVA", f"Flare={(np.max(y)-med)/std:.1f}sigma"
    if not kat:
      return

    ra, dec = float(lc.meta.get("RA_OBJ", 0.0)), float(
        lc.meta.get("DEC_OBJ", 0.0)
    )
    if ra == 0.0 and dec == 0.0:
      return
    grp, det = check_simbad_vsx(ra, dec, 18.0)
    if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
      save_hit({
          "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "source": "CLOUD_TESS",
          "category": kat,
          "obj_id": f"TIC {tic}",
          "ra": round(ra, 6),
          "dec": round(dec, 6),
          "visible_sk": dec > -15.0,
          "metrics": metrics,
          "match_group": grp,
          "simbad_detail": det,
      })
  except Exception:
    pass
def scan_gaia_field(idx):
  rng = random.Random(idx + int(time.time()))
  lg, bg = rng.uniform(0, 360), rng.uniform(-18, 18)
  fk = f"GAL_{lg:.2f}_{bg:.2f}"
  with LOCK:
    if fk in v_fields:
      return 0
    v_fields.add(fk)
    with open(VISITED_FIELDS, "a", encoding="utf-8") as f:
      f.write(fk + "\n")
  try:
    g = SkyCoord(l=lg * u.deg, b=bg * u.deg, frame="galactic").icrs
    tbl = Gaia.launch_job(
        "SELECT TOP 5000"
        " source_id,ra,dec,bp_rp,parallax,phot_g_mean_mag,ruwe,pmra,pmdec,radial_velocity_error"
        " FROM gaiadr3.gaia_source WHERE"
        f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{g.ra.deg:.4f},{g.dec.deg:.4f},1.5))=1"
        " AND parallax > 0.15 AND phot_g_mean_mag < 16.5"
    ).get_results()
    if tbl is None or len(tbl) < 20:
      return 0
    df = tbl.to_pandas().dropna(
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
    if len(df) < 20:
      return 0
    df["vt"] = 4.74 * np.hypot(df["pmra"], df["pmdec"]) / df["parallax"]
    df["mg"] = df["phot_g_mean_mag"] + 5.0 * np.log10(df["parallax"] / 100.0)
    preds = IsolationForest(
        n_estimators=100, contamination=0.01, random_state=42
    ).fit_predict(df[["mg", "bp_rp", "ruwe", "vt"]].values)

    for i, r in enumerate(df.itertuples()):
      kat = None
      if r.ruwe > 3.2 and (r.radial_velocity_error or 0) > 20.0:
        kat = "ISOLATED_BH"
      elif r.mg > 8.2 and r.bp_rp < 0.2 and r.vt > 260:
        kat = "NEUTRON_STAR"
      elif r.mg < -5.0 and r.bp_rp > 2.3:
        kat = "RED_SUPERGIANT"
      elif r.vt > 340.0 and r.ruwe < 1.35:
        kat = "STELLAR_STREAM"
      elif r.bp_rp < -0.3 and r.ruwe > 2.1:
        kat = "AGN_CANDIDATE"
      elif r.parallax > 1.5 and r.phot_g_mean_mag < 12.5 and r.vt < 15.0:
        kat = "OPEN_CLUSTER"
      elif preds[i] == -1:
        kat = "ANOMALY_CANDIDATE"
      if kat:
        grp, det = check_simbad_vsx(
            float(r.ra),
            float(r.dec),
            45.0 if kat in ("OPEN_CLUSTER", "STELLAR_STREAM") else 18.0,
        )
        if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
          save_hit({
              "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source": "CLOUD_GAIA_DR3",
              "category": kat,
              "obj_id": f"Gaia DR3 {r.source_id}",
              "ra": round(float(r.ra), 6),
              "dec": round(float(r.dec), 6),
              "visible_sk": float(r.dec) > -15.0,
              "metrics": (
                  f"G={r.phot_g_mean_mag:.1f}|Mg={r.mg:.1f}|RUWE={r.ruwe:.1f}|Vt={r.vt:.0f}"
              ),
              "match_group": grp,
              "simbad_detail": det,
          })
    return len(df)
  except Exception:
    return 0
def scan_rubin_fink_and_sso():
  for typ in [
      "Unknown",
      "SN candidate",
      "Solar System candidate",
      "Microlensing candidate",
      "AGN candidate",
  ]:
    try:
      r = SESSION.post(
          "https://fink-portal.org",
          json={"class": typ, "n": 150},
          timeout=10,
      )
      if r.status_code == 200:
        for al in r.json():
          ra, dec = float(al.get("i:ra", 0)), float(al.get("i:dec", 0))
          oid = str(al.get("i:objectId", ""))
          if not oid or ra == 0:
            continue
          kat = (
              "ASTEROID_COMET"
              if "Solar" in typ
              else (
                  "SUPERNOVA"
                  if "SN" in typ
                  else (
                      "ISOLATED_BH"
                      if "Micro" in typ
                      else (
                          "AGN_CANDIDATE"
                          if "AGN" in typ
                          else "ANOMALY_CANDIDATE"
                      )
                  )
              )
          )
          grp, det = check_simbad_vsx(ra, dec, 18.0)
          if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
            save_hit({
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": "CLOUD_RUBIN_FINK",
                "category": kat,
                "obj_id": oid,
                "ra": round(ra, 6),
                "dec": round(dec, 6),
                "visible_sk": dec > -15.0,
                "metrics": typ,
                "match_group": grp,
                "simbad_detail": det,
            })
    except Exception:
      pass

  try:
    rs = SESSION.get(
        "https://esa.int",
        params={
            "request": "doQuery",
            "lang": "adql",
            "format": "json",
            "query": (
                "SELECT TOP 1000 source_id, AVG(ra), AVG(dec), AVG(g_mag),"
                " (MAX(g_mag)-MIN(g_mag)) FROM gaiadr3.sso_observation WHERE"
                " g_mag IS NOT NULL GROUP BY source_id HAVING"
                " (MAX(g_mag)-MIN(g_mag)) > 1.4 AND COUNT(*) >= 8"
            ),
        },
        timeout=20,
    )
    if rs.status_code == 200:
      for row in rs.json().get("data", []):
        ra, dec = float(row[1]), float(row[2])
        grp, det = check_simbad_vsx(ra, dec, 18.0)
        if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
          save_hit({
              "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source": "CLOUD_GAIA_SSO",
              "category": "ASTEROID_COMET",
              "obj_id": f"GaiaSSO_{row[0]}",
              "ra": round(ra, 6),
              "dec": round(dec, 6),
              "visible_sk": dec > -15.0,
              "metrics": f"Mag={float(row[3]):.1f}|Amp={float(row[4]):.2f}m",
              "match_group": grp,
              "simbad_detail": det,
          })
  except Exception:
    pass
t0 = time.time()
t_tess_end = t0 + 2.5 * 3600.0
t_total_end = t0 + 5.4 * 3600.0

print("=== CLOUD PHASE 1: TESS LIGHT CURVES (48 THREADS, 2.5h) ===", flush=True)
sektory = list(range(1, 86))
random.shuffle(sektory)
for sek in sektory:
  if time.time() >= t_tess_end:
    break
  try:
    obs = Observations.query_criteria(
        collection="TESS",
        dataproduct_type="timeseries",
        sequence_number=sek,
        t_exptime=120,
    )
    if obs is None or len(obs) == 0:
      continue
    prods = Observations.get_product_list(obs[:2500])
    lc_prods = Observations.filter_products(
        prods, productSubGroupDescription="LC", extension="fits"
    )
    ulohy = [
        (str(r["target_name"]).lstrip("0"), str(r["dataURL"]), int(sek))
        for r in lc_prods
        if str(r["target_name"]).lstrip("0") not in v_tics
    ]
    random.shuffle(ulohy)
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as ex:
      list(ex.map(analyze_tess_row, ulohy[:1500]))
  except Exception:
    continue

print(
    "=== CLOUD PHASE 2: GAIA DR3 + RUBIN/FINK + COMETS (16 THREADS, 2.9h) ===",
    flush=True,
)
scan_rubin_fink_and_sso()
celkom_gaia = 0
for batch in range(0, 10000, 16):
  if time.time() >= t_total_end:
    break
  with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    res = list(ex.map(scan_gaia_field, range(batch, batch + 16)))
  celkom_gaia += sum(res)
  print(f"  [CLOUD GAIA] Checked stars: {celkom_gaia:,}", flush=True)

print("=== CLOUD RUN COMPLETE! RESULTS SAVED IN OBJEVY/ ===", flush=True)
