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
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_GAIA = OUT / "visited_gaia_bright.txt"

visited = (
    set(V_GAIA.read_text(encoding="utf-8").splitlines())
    if V_GAIA.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-Gaia/9.1"})
SIMBAD_TAP_URL = "https://" + "simbad.cds.unistra.fr/simbad/sim-tap/sync"

KNOWN = (
    "V*",
    "EB*",
    "PULS",
    "ELLIP",
    "ROTV",
    "ECL",
    "QSO",
    "AGN",
    "BLLAC",
    "PSR",
    "NS*",
    "BH",
    "WD*",
    "CV*",
    "OPCL",
    "CL*",
    "ASSOC",
)
STATS = {"scanned": 0, "no_simbad": 0, "simbad_match": 0}


def check_simbad_vsx(ra, dec, rad_arcsec=10.0):
  deg_r = rad_arcsec / 3600.0
  q = (
      "SELECT TOP 3 main_id, otype FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )
  sim_hit, sim_txt = False, ""
  try:
    r = S.post(
        SIMBAD_TAP_URL,
        data={
            "request": "doQuery",
            "lang": "adql",
            "format": "csv",
            "query": q,
        },
        timeout=12,
    )
    if r.status_code == 200 and "main_id" in r.text:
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
    vz.TIMEOUT = 8
    vres = vz.query_region(
        SkyCoord(ra=ra * u.deg, dec=dec * u.deg),
        radius=rad_arcsec * u.arcsec,
        catalog=["B/vsx/vsx", "VII/294"],
    )
    if vres is not None and len(vres) > 0:
      return "KNOWN", "VSX_OR_QSO"
  except Exception:
    pass

  return ("NO_SIMBAD" if not sim_hit else "SIMBAD_MATCH"), (
      "100%_NEW" if not sim_hit else sim_txt
  )


def save_hit(row):
  df = pd.DataFrame([row])
  grp, kat = row["match_group"], row["category"]
  all_file = OUT / f"GAIA_{grp}_ALL.csv"
  cat_file = OUT / grp / f"GAIA_{grp}_{kat}.csv"
  df.to_csv(all_file, mode="a", header=not all_file.exists(), index=False)
  df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)

  if grp == "NO_SIMBAD":
    STATS["no_simbad"] += 1
    print(
        f"  [GAIA NO_SIMBAD    | {kat:<18}] {row['obj_id']:<28} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1
    print(
        f"  [GAIA SIMBAD_MATCH | {kat:<18}] {row['obj_id']:<28} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )


print(
    "=== LOVEC GAIA DR3 v9.1 (BH, PULZARY/NS, KVAZARY, HALO PRUDY & REALNE"
    " CLUSTERS) SPUSTENY ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))
while time.time() < t_end:
  ra_c = rng.uniform(0.0, 360.0)
  dec_c = rng.uniform(-80.0, 80.0)
  mode = rng.choice(
      ["BH_VAR", "PULSAR_WD", "QUASAR_Z", "HALO_STREAM", "REAL_CLUSTER"]
  )

  if mode == "REAL_CLUSTER":
    b_target = rng.uniform(-18.0, 18.0)
    l_target = rng.uniform(0.0, 360.0)
    c_gal = SkyCoord(l=l_target * u.deg, b=b_target * u.deg, frame="galactic").icrs
    ra_c, dec_c = float(c_gal.ra.deg), float(c_gal.dec.deg)
    adql = f"""
        SELECT TOP 400 source_id, ra, dec, parallax, pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe
        FROM gaiadr3.gaia_source
        WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra_c:.4f},{dec_c:.4f},0.6))
          AND phot_g_mean_mag < 17.5 AND parallax BETWEEN 0.3 AND 5.0
          AND parallax_over_error > 5.0
        """
    try:
      cdf = Gaia.launch_job(adql).get_results().to_pandas()
    except Exception:
      time.sleep(5)
      continue

    if cdf is not None and len(cdf) >= 25:
      STATS["scanned"] += len(cdf)
      X = np.column_stack([
          cdf["ra"].values * np.cos(np.deg2rad(cdf["dec"].values)) * 4.0,
          cdf["dec"].values * 4.0,
          cdf["parallax"].values * 2.5,
          cdf["pmra"].values * 0.8,
          cdf["pmdec"].values * 0.8,
      ])
      labels = DBSCAN(eps=0.85, min_samples=8).fit_predict(X)
      for lbl in set(labels):
        if lbl == -1:
          continue
        members = cdf[labels == lbl]
        n_mem = len(members)
        if n_mem < 8:
          continue
        ra_m = float(members["ra"].mean())
        dec_m = float(members["dec"].mean())
        plx_m = float(members["parallax"].mean())
        pm_m = float(np.hypot(members["pmra"].mean(), members["pmdec"].mean()))
        cid = f"GaiaCluster-{int(ra_m*100)}_{int(dec_m*100)}"
        if cid in visited:
          continue
        visited.add(cid)
        with open(V_GAIA, "a", encoding="utf-8") as f:
          f.write(cid + "\n")

        grp, det = check_simbad_vsx(ra_m, dec_m, rad_arcsec=180.0)
        if grp == "NO_SIMBAD":
          save_hit({
              "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source": "GITHUB_GAIA_AI",
              "category": "OPEN_CLUSTER",
              "obj_id": cid,
              "ra": round(ra_m, 6),
              "dec": round(dec_m, 6),
              "visible_sk": dec_m > -15.0,
              "metrics": (
                  f"Members={n_mem}|Plx={plx_m:.2f}mas|Dist~{1000/plx_m:.0f}pc|PM={pm_m:.2f}mas/yr"
              ),
              "match_group": "NO_SIMBAD",
              "simbad_detail": "100%_NEW_CLUSTER",
          })
    time.sleep(2)
    continue

  if mode == "BH_VAR":
    where_extra = (
        "phot_g_mean_mag < 15.5 AND parallax > 0.5 AND (ruwe > 12.0 OR"
        " radial_velocity_error > 15.0)"
    )
  elif mode == "PULSAR_WD":
    where_extra = (
        "phot_g_mean_mag < 19.5 AND parallax > 1.0 AND bp_rp < -0.20"
    )
  elif mode == "QUASAR_Z":
    where_extra = (
        "phot_g_mean_mag BETWEEN 17.0 AND 20.3 AND ABS(parallax) < 0.25 AND"
        " SQRT(pmra*pmra + pmdec*pmdec) < 0.15 AND ABS(b) > 20.0"
    )
  else:
    where_extra = (
        "phot_g_mean_mag < 18.5 AND parallax > 0.3 AND (4.74 * SQRT(pmra*pmra +"
        " pmdec*pmdec) / parallax) > 260.0"
    )

  adql = f"""
    SELECT TOP 80 source_id, ra, dec, parallax, pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe,
           radial_velocity_error, teff_gspphot
    FROM gaiadr3.gaia_source
    WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra_c:.4f},{dec_c:.4f},1.8))
      AND {where_extra}
    """

  try:
    df = Gaia.launch_job(adql).get_results().to_pandas()
  except Exception:
    time.sleep(5)
    continue

  if df is None or len(df) == 0:
    time.sleep(1)
    continue

  STATS["scanned"] += len(df)
  feats = (
      df[["phot_g_mean_mag", "bp_rp", "ruwe", "parallax"]].fillna(0.0).values
  )
  anom_scores = (
      IsolationForest(contamination=0.12, random_state=42).fit_predict(feats)
      if len(df) >= 12
      else np.ones(len(df))
  )

  for idx, r in df.iterrows():
    if time.time() >= t_end:
      break
    sid = str(r["source_id"])
    if sid in visited:
      continue
    visited.add(sid)
    with open(V_GAIA, "a", encoding="utf-8") as f:
      f.write(sid + "\n")

    ra, dec = float(r["ra"]), float(r["dec"])
    plx = float(r.get("parallax", 0.0) or 0.0)
    gmag = float(r.get("phot_g_mean_mag", 20.0) or 20.0)
    bprp = float(r.get("bp_rp", 0.0) or 0.0)
    ruwe = float(r.get("ruwe", 1.0) or 1.0)
    rverr = float(r.get("radial_velocity_error", 0.0) or 0.0)
    pm = np.hypot(
        float(r.get("pmra", 0.0) or 0.0), float(r.get("pmdec", 0.0) or 0.0)
    )
    vt = (4.74 * pm / plx) if plx > 0.1 else 0.0
    mg = (gmag + 5.0 * np.log10(plx / 100.0)) if plx > 0.05 else 99.0

    kat, met = None, ""
    if plx > 1.0 and bprp < -0.22 and mg > 9.5:
      kat = "NEUTRON_STAR"
      met = (
          f"G={gmag:.2f}|bp_rp={bprp:.2f}|Mg={mg:.1f}|Plx={plx:.2f}|Horuci"
          " pulsar/WD"
      )
    elif plx > 0.5 and (ruwe > 15.0 or rverr > 18.0) and gmag < 15.2:
      kat = "ISOLATED_BH"
      met = (
          f"G={gmag:.2f}|RUWE={ruwe:.1f}|RV_err={rverr:.1f}km/s|Vt={vt:.0f}km/s"
      )
    elif abs(plx) < 0.25 and pm < 0.15 and gmag > 17.0:
      kat = "AGN_CANDIDATE"
      met = f"G={gmag:.2f}|PM={pm:.3f}mas/yr|Plx={plx:.3f}|Kvazar kandidat"
    elif vt > 280.0 and plx > 0.3:
      kat = "STELLAR_STREAM"
      met = (
          f"G={gmag:.2f}|Vt={vt:.0f}km/s|RUWE={ruwe:.1f}|Hyper-rychla halo"
          " hviezda"
      )
    elif anom_scores[idx] == -1 and ruwe > 8.0 and vt > 400.0:
      kat = "ANOMALY_CANDIDATE"
      met = f"G={gmag:.2f}|RUWE={ruwe:.1f}|Vt={vt:.0f}km/s|Gaia AI Anomalia"

    if not kat:
      continue

    grp, det = check_simbad_vsx(ra, dec, rad_arcsec=10.0)
    if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
      save_hit({
          "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "source": "GITHUB_GAIA_AI",
          "category": kat,
          "obj_id": f"Gaia DR3 {sid}",
          "ra": round(ra, 6),
          "dec": round(dec, 6),
          "visible_sk": dec > -15.0,
          "metrics": met,
          "match_group": grp,
          "simbad_detail": det,
      })
    time.sleep(0.15)

  mins = int((time.time() - t0) // 60)
  print(
      f"[GAIA {mins:>3}m] Preverenych: {STATS['scanned']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
  time.sleep(2)
