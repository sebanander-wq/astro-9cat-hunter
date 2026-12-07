import concurrent.futures
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import random
import threading
import time
from astropy.coordinates import SkyCoord
import astropy.units as u
import lightkurve as lk
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import IsolationForest

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
LOCK = threading.Lock()
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0"})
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
STATS = {"checked": 0, "no_simbad": 0, "simbad_match": 0}


def check_simbad(ra, dec, rad_arcsec=18.0):
  deg_r = rad_arcsec / 3600.0
  q = (
      "SELECT TOP 2 main_id, otype FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )
  try:
    r = S.get(
        "https://unistra.fr",
        params={"request": "doQuery", "lang": "adql", "format": "csv", "query": q},
        timeout=6,
    )
    if r.status_code == 200:
      lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
      if len(lines) > 1:
        txt = lines[1].replace('"', "")
        if any(k in txt.upper() for k in KNOWN):
          return "KNOWN", txt
        return "SIMBAD_MATCH", txt
      return "NO_SIMBAD", "100%_NEW"
  except Exception:
    pass
  return "SIMBAD_MATCH", "SIMBAD_RETRY"


def save_hit(row):
  with LOCK:
    df = pd.DataFrame([row])
    grp, kat = row["match_group"], row["category"]
    main_csv = OUT / f"{grp}_ALL_9CAT.csv"
    sub_csv = OUT / grp / f"{grp}_{kat}.csv"
    df.to_csv(main_csv, mode="a", header=not main_csv.exists(), index=False)
    df.to_csv(sub_csv, mode="a", header=not sub_csv.exists(), index=False)
    if grp == "NO_SIMBAD":
      STATS["no_simbad"] += 1
      print(
          f"[GITHUB NO_SIMBAD | {kat:<17}] {row['obj_id']:<22} |"
          f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
          flush=True,
      )
    else:
      STATS["simbad_match"] += 1


def scan_rubin_fink():
  for typ in [
      "Unknown",
      "SN candidate",
      "Solar System candidate",
      "Microlensing candidate",
      "AGN candidate",
  ]:
    try:
      r = S.post(
          "https://fink-portal.org",
          json={"class": typ, "n": 150},
          timeout=10,
      )
      if r.status_code == 200:
        for al in r.json():
          ra, dec, oid = (
              float(al.get("i:ra", 0)),
              float(al.get("i:dec", 0)),
              str(al.get("i:objectId", "")),
          )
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
          grp, det = check_simbad(ra, dec)
          if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
            save_hit({
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": "GITHUB_FINK",
                "category": kat,
                "obj_id": oid,
                "ra": round(ra, 6),
                "dec": round(dec, 6),
                "metrics": typ,
                "match_group": grp,
                "simbad_detail": det,
            })
    except Exception:
      pass


def scan_gaia_batch(idx):
  rng = random.Random(idx + 50000 + int(time.time()))
  lg, bg = rng.uniform(0, 360), rng.uniform(-20, 20)
  g = SkyCoord(l=lg * u.deg, b=bg * u.deg, frame="galactic").icrs
  q = (
      "SELECT TOP 4000"
      " source_id,ra,dec,bp_rp,parallax,phot_g_mean_mag,ruwe,pmra,pmdec,radial_velocity_error"
      " FROM gaiadr3.gaia_source WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{g.ra.deg:.4f},{g.dec.deg:.4f},1.4))=1"
      " AND parallax > 0.2 AND phot_g_mean_mag < 16.0"
  )
  try:
    r = S.get(
        "https://esa.int",
        params={"request": "doQuery", "lang": "adql", "format": "csv", "query": q},
        timeout=15,
    )
    if r.status_code != 200 or len(r.text) < 100:
      return
    df = pd.read_csv(StringIO(r.text)).dropna(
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
      return
    with LOCK:
      STATS["checked"] += len(df)
    df["vt"] = 4.74 * np.hypot(df["pmra"], df["pmdec"]) / df["parallax"]
    df["mg"] = df["phot_g_mean_mag"] + 5.0 * np.log10(df["parallax"] / 100.0)
    preds = IsolationForest(
        n_estimators=80, contamination=0.01, random_state=42
    ).fit_predict(df[["mg", "bp_rp", "ruwe", "vt"]].values)
    for i, row in enumerate(df.itertuples()):
      kat = None
      if row.ruwe > 3.2 and (row.radial_velocity_error or 0) > 20.0:
        kat = "ISOLATED_BH"
      elif row.mg > 8.2 and row.bp_rp < 0.2 and row.vt > 260:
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
        grp, det = check_simbad(
            float(row.ra),
            float(row.dec),
            45.0 if kat in ("OPEN_CLUSTER", "STELLAR_STREAM") else 18.0,
        )
        if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
          save_hit({
              "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source": "GITHUB_GAIA",
              "category": kat,
              "obj_id": f"Gaia DR3 {row.source_id}",
              "ra": round(float(row.ra), 6),
              "dec": round(float(row.dec), 6),
              "metrics": (
                  f"G={row.phot_g_mean_mag:.1f}|Mg={row.mg:.1f}|RUWE={row.ruwe:.1f}|Vt={row.vt:.0f}"
              ),
              "match_group": grp,
              "simbad_detail": det,
          })
  except Exception:
    pass


def scan_tess_mast(idx):
  rng = random.Random(idx + 77777 + int(time.time()))
  ra0, dec0 = rng.uniform(0, 360), rng.uniform(-75, 75)
  try:
    sr = lk.search_lightcurve(
        f"{ra0:.3f} {dec0:.3f}", radius=1200, mission="TESS", author="SPOC"
    )
    for item in sr[:15]:
      lc = item.download().remove_nans().normalize()
      if len(lc) < 400:
        continue
      y = lc.flux.value
      med, std = np.nanmedian(y), np.nanstd(y)
      if std < 0.0008 or std > 0.45:
        continue
      bls = lc.to_periodogram(method="bls", period=np.linspace(0.5, 12.0, 800))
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
      if kat:
        grp, det = check_simbad(float(lc.ra), float(lc.dec))
        if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
          save_hit({
              "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source": "GITHUB_TESS",
              "category": kat,
              "obj_id": str(item.target_name),
              "ra": round(float(lc.ra), 6),
              "dec": round(float(lc.dec), 6),
              "metrics": met,
              "match_group": grp,
              "simbad_detail": det,
          })
  except Exception:
    pass


print("=== GITHUB ACTIONS 24/7 LOVEC SPUSTENY ===", flush=True)
scan_rubin_fink()
t_end = time.time() + 5.3 * 3600
for step in range(5000):
  if time.time() >= t_end:
    break
  with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
    list(ex.map(scan_gaia_batch, range(step * 10, step * 10 + 10)))
  scan_tess_mast(step)
  print(
      f"[GITHUB STAV] Preverenych: {STATS['checked']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
