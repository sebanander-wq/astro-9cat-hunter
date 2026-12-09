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

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_GAIA = OUT / "visited_gaia_ids.txt"

visited = (
    set(V_GAIA.read_text(encoding="utf-8").splitlines())
    if V_GAIA.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-Gaia-Sci/9.1"})

SIMBAD_TAP_URL = "https://unistra.fr"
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
    "CL*",
    "OPN",
)
STATS = {"rows": 0, "no_simbad": 0, "simbad_match": 0}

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
        timeout=10,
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
    vz.TIMEOUT = 6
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

def is_real_cluster_core(ra, dec, pmra, pmdec):
  try:
    qc = f"""
        SELECT COUNT(*) AS n
        FROM gaiadr3.gaia_source
        WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.133))
          AND phot_g_mean_mag < 17.5
          AND ABS(pmra - ({pmra})) < 1.2
          AND ABS(pmdec - ({pmdec})) < 1.2
        """
    res = Gaia.launch_job(qc).get_results()
    return int(res[0]["n"]) >= 15
  except Exception:
    return False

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
    "=== VEDECKY LOVEC GAIA DR3 v9.1 (ALLWISE QSO + KOPY + FAINT NO_SIMBAD) ===",
    flush=True,
)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
  r_min = rng.randint(0, 9980)
  mode = rng.choice(["BH_ANOM", "FAINT_HALO", "QSO_ALLWISE"])
  try:
    if mode == "QSO_ALLWISE":
      q = f"""
            SELECT TOP 1500 g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.bp_rp,
                   g.parallax, g.parallax_over_error, g.pmra, g.pmdec, g.ruwe,
                   g.radial_velocity_error, q.redshift_qsoc
            FROM gaiadr3.gaia_source g
            JOIN gaiadr3.qso_candidates q ON g.source_id = q.source_id
            JOIN gaiadr3.allwise_best_neighbour w ON g.source_id = w.source_id
            WHERE g.random_index BETWEEN {r_min*180000} AND {(r_min+6)*180000}
              AND g.phot_g_mean_mag < 18.0
              AND ABS(g.b) > 20.0
              AND q.classprob_dsc_combmod_quasar > 0.90
            """
    elif mode == "FAINT_HALO":
      q = f"""
            SELECT TOP 2500 source_id, ra, dec, phot_g_mean_mag, bp_rp,
                   parallax, parallax_over_error, pmra, pmdec, ruwe,
                   radial_velocity_error, 0.0 AS redshift_qsoc
            FROM gaiadr3.gaia_source
            WHERE random_index BETWEEN {r_min*180000} AND {(r_min+4)*180000}
              AND phot_g_mean_mag BETWEEN 16.0 AND 19.2
              AND parallax_over_error > 6.0
              AND ABS(b) > 15.0
            """
    else:
      q = f"""
            SELECT TOP 2500 source_id, ra, dec, phot_g_mean_mag, bp_rp,
                   parallax, parallax_over_error, pmra, pmdec, ruwe,
                   radial_velocity_error, 0.0 AS redshift_qsoc
            FROM gaiadr3.gaia_source
            WHERE random_index BETWEEN {r_min*180000} AND {(r_min+4)*180000}
              AND phot_g_mean_mag < 16.2
              AND parallax_over_error > 5.0
              AND ABS(b) > 12.0
            """

    df = Gaia.launch_job(q).get_results().to_pandas()
    if len(df) < 50:
      continue

    STATS["rows"] += len(df)
    df["sid_str"] = "Gaia DR3 " + df["source_id"].astype(str)
    df = df[~df["sid_str"].isin(visited)].copy()
    if len(df) == 0:
      continue

    df["vt"] = np.where(
        df["parallax"] > 0,
        4.74 * np.hypot(df["pmra"], df["pmdec"]) / df["parallax"],
        0.0,
    )
    df["mg"] = np.where(
        df["parallax"] > 0,
        df["phot_g_mean_mag"] + 5.0 * np.log10(df["parallax"] / 100.0),
        np.nan,
    )

    feats = df[["phot_g_mean_mag", "bp_rp", "ruwe", "vt", "mg"]].fillna(0.0)
    iso = IsolationForest(contamination=0.015, random_state=42)
    df["ai_out"] = iso.fit_predict(feats)

    cands = []
    for _, r in df.iterrows():
      kat, met = None, ""
      if mode == "QSO_ALLWISE":
        kat = "AGN_CANDIDATE"
        met = f"G={r['phot_g_mean_mag']:.2f}|z={r['redshift_qsoc']:.3f}|AllWISE=OK"
      elif (
          r["ruwe"] >= 18.0
          and pd.notna(r["radial_velocity_error"])
          and r["radial_velocity_error"] >= 22.0
      ):
        kat = "ISOLATED_BH"
        met = f"G={r['phot_g_mean_mag']:.1f}|Mg={r['mg']:.1f}|RUWE={r['ruwe']:.1f}|Vt={r['vt']:.0f}"
      elif r["vt"] >= 320.0 and r["ruwe"] <= 1.35:
        kat = "STELLAR_STREAM"
        met = f"G={r['phot_g_mean_mag']:.1f}|Mg={r['mg']:.1f}|RUWE={r['ruwe']:.1f}|Vt={r['vt']:.0f}"
      elif (
          r["parallax"] > 1.2
          and r["phot_g_mean_mag"] < 12.2
          and r["vt"] < 14.0
          and r["ruwe"] < 1.3
      ):
        if is_real_cluster_core(
            float(r["ra"]), float(r["dec"]), float(r["pmra"]), float(r["pmdec"])
        ):
          kat = "OPEN_CLUSTER"
          met = f"G={r['phot_g_mean_mag']:.1f}|Plx={r['parallax']:.2f}|Vt={r['vt']:.1f}|ClusterCore>=15"
      elif r["ai_out"] == -1 and (r["ruwe"] >= 8.0 or r["vt"] >= 450.0):
        kat = "ANOMALY_CANDIDATE"
        met = f"G={r['phot_g_mean_mag']:.1f}|Mg={r['mg']:.1f}|RUWE={r['ruwe']:.1f}|Vt={r['vt']:.0f}"

      if kat:
        cands.append((r, kat, met))

    for r, kat, met in cands[:40]:
      if time.time() >= t_end:
        break
      sid = r["sid_str"]
      visited.add(sid)
      with open(V_GAIA, "a", encoding="utf-8") as f:
        f.write(sid + "\n")

      ra, dec = float(r["ra"]), float(r["dec"])
      grp, det = check_simbad_vsx(ra, dec, rad_arcsec=10.0)
      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_gaia({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_GAIA_SCI_V9",
            "category": kat,
            "obj_id": sid,
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "visible_sk": dec > -15.0,
            "metrics": met,
            "match_group": grp,
            "simbad_detail": det,
        })
      time.sleep(0.15)

  except Exception as e:
    print(f"[INFO GAIA] {type(e).__name__}: {e}", flush=True)
    time.sleep(4)

  mins = int((time.time() - t0) // 60)
  print(
      f"[GAIA {mins:>3}m] Riadkov: {STATS['rows']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
  time.sleep(2)

print("=== BLOK GAIA DOKONCENY - UKLADAM OBJEVY ===", flush=True)
