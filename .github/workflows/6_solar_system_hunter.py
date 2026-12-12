from datetime import datetime, timezone
import os
import random
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.gaia import Gaia
from astroquery.imcce import Skybot
from astroquery.simbad import Simbad
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

RUNTIME_SECONDS = 325 * 60  # 5 hodin 25 minut
START_TIME = time.time()

BASE_DIR = "OBJEVY"
NO_SIMBAD_DIR = os.path.join(BASE_DIR, "NO_SIMBAD")
KNOWN_DIR = os.path.join(BASE_DIR, "KNOWN")
os.makedirs(NO_SIMBAD_DIR, exist_ok=True)
os.makedirs(KNOWN_DIR, exist_ok=True)

COLUMNS = [
    "timestamp_utc",
    "source_mission",
    "category",
    "object_id",
    "ra_deg",
    "dec_deg",
    "mag",
    "speed_arcsec_hr",
    "eccentricity",
    "inclination_deg",
    "simbad_status",
    "mpc_status",
    "metrics",
]


def load_seen_ids():
  seen = set()
  for folder in [NO_SIMBAD_DIR, KNOWN_DIR]:
    if not os.path.exists(folder):
      continue
    for fn in os.listdir(folder):
      if fn.endswith(".csv"):
        try:
          df = pd.read_csv(os.path.join(folder, fn), usecols=["object_id"])
          seen.update(df["object_id"].astype(str).tolist())
        except Exception:
          pass
  return seen


SEEN_IDS = load_seen_ids()


def save_discovery(row_dict, is_known=False):
  obj_id = str(row_dict["object_id"])
  if obj_id in SEEN_IDS:
    return
  SEEN_IDS.add(obj_id)

  cat = row_dict["category"]
  target_dir = KNOWN_DIR if is_known else NO_SIMBAD_DIR
  filepath = os.path.join(target_dir, f"SSO_{cat}.csv")

  df_new = pd.DataFrame([row_dict], columns=COLUMNS)
  write_header = not os.path.exists(filepath)
  df_new.to_csv(filepath, mode="a", header=write_header, index=False)
  tag = "KNOWN" if is_known else "NO_SIMBAD_NEW"
  print(
      f"[OBJAV | {tag}] {cat} | {obj_id} | RA={row_dict['ra_deg']:.5f},"
      f" DEC={row_dict['dec_deg']:.5f} | {row_dict['metrics']}"
  )


def check_simbad_and_mpc(ra, dec, epoch_jd=None):
  coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
  sim_known = False
  sim_name = "NONE"
  try:
    s_res = Simbad.query_region(coord, radius=10 * u.arcsec)
    if s_res is not None and len(s_res) > 0:
      sim_known = True
      sim_name = str(s_res[0]["MAIN_ID"])
  except Exception:
    sim_name = "SIMBAD_ERR"

  mpc_known = False
  mpc_name = "UNCATALOGED_MPC"
  if epoch_jd is not None:
    try:
      sb = Skybot.cone_search(coord, 15 * u.arcsec, epoch_jd)
      if sb is not None and len(sb) > 0:
        mpc_known = True
        mpc_name = str(sb[0]["Name"])
    except Exception:
      mpc_name = "MPC_CHECK_TIMEOUT"

  return sim_known, sim_name, mpc_known, mpc_name


def scan_alerce_sso_stream():
  """Tahanie zivych pohybujucich sa objektov a NEO alertov z ALeRCE ZTF streamu."""
  url = "https://alerce.online"
  params = {
      "classifier": "lc_classifier",
      "class": "Asteroid",
      "page": random.randint(1, 30),
      "page_size": 50,
      "order_by": "lastmjd",
      "order_mode": "DESC",
  }
  try:
    r = requests.get(url, params=params, timeout=25)
    if r.status_code != 200 or not r.text.strip():
      return
    items = r.json().get("items", [])
    checked = 0
    for it in items:
      oid = str(it.get("oid", ""))
      if not oid or oid in SEEN_IDS:
        continue
      ra = float(it.get("meanra", 0.0))
      dec = float(it.get("meandec", 0.0))
      ndet = int(it.get("ndet", 0))
      first_mjd = float(it.get("firstmjd", 0.0))
      last_mjd = float(it.get("lastmjd", 0.0))
      deltajd = max(last_mjd - first_mjd, 1e-4)
      mag = float(it.get("g_r_max", it.get("magpsf", 19.5)) or 19.5)
      checked += 1

      speed_arcsec_hr = 0.0
      epoch_jd = last_mjd + 2400000.5
      try:
        det_url = f"https://alerce.online{oid}/detections"
        dr = requests.get(det_url, timeout=12)
        if dr.status_code == 200 and dr.text.strip():
          dets = dr.json()
          if isinstance(dets, list) and len(dets) >= 2:
            dets_sorted = sorted(dets, key=lambda x: x.get("mjd", 0))
            d0, d1 = dets_sorted[0], dets_sorted[-1]
            dt_hr = max((d1["mjd"] - d0["mjd"]) * 24.0, 0.01)
            c0 = SkyCoord(d0["ra"] * u.deg, d0["dec"] * u.deg)
            c1 = SkyCoord(d1["ra"] * u.deg, d1["dec"] * u.deg)
            dist_arcsec = c0.separation(c1).arcsec
            speed_arcsec_hr = dist_arcsec / dt_hr
            epoch_jd = d1["mjd"] + 2400000.5
      except Exception:
        pass

      if speed_arcsec_hr > 35.0 or ndet <= 4:
        sim_k, sim_n, mpc_k, mpc_n = check_simbad_and_mpc(ra, dec, epoch_jd)
        cat = (
            "UNCATALOGED_NEO_OR_FAST_MOVER"
            if speed_arcsec_hr > 60.0
            else "ZTF_MOVING_OBJECT_CANDIDATE"
        )
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_mission": "ZTF_ALeRCE_SSO",
            "category": cat,
            "object_id": oid,
            "ra_deg": ra,
            "dec_deg": dec,
            "mag": round(mag, 2),
            "speed_arcsec_hr": round(speed_arcsec_hr, 2),
            "eccentricity": np.nan,
            "inclination_deg": np.nan,
            "simbad_status": sim_n,
            "mpc_status": mpc_n,
            "metrics": (
                f"speed={speed_arcsec_hr:.1f} arcsec/hr | ndet={ndet} |"
                f" span={deltajd:.3f}d | MPC={mpc_n}"
            ),
        }
        save_discovery(row, is_known=(sim_k or mpc_k))
    print(f"  [ALeRCE SSO] Skontrolovanych {checked} novych ZTF objektov.")
  except Exception as e:
    print(f"  [ALeRCE SSO info] {e}")


def scan_gaia_sso_orbits():
  """Hladanie asteroidov a komet s extremnou excentricitou alebo sklonom v Gaia DR3 (spravne ADQL stlpce)."""
  offset = random.randint(0, 1500)
  query = f"""
    SELECT TOP 40
        o.number_mp, o.denomination,
        o.eccentricity, o.inclination, o.semi_major_axis
    FROM gaiadr3.sso_orbits AS o
    WHERE o.eccentricity > 0.55 OR o.inclination > 35.0
    OFFSET {offset}
    """
  try:
    job = Gaia.launch_job(query)
    df = job.get_results().to_pandas()
    if len(df) == 0:
      return

    checked = 0
    for _, r in df.iterrows():
      denom = str(r.get("denomination", "")).strip()
      num_mp = r.get("number_mp")
      has_mp = pd.notna(num_mp) and int(num_mp or 0) > 0
      oid = f"GaiaSSO_{int(num_mp)}_{denom}" if has_mp else f"GaiaSSO_{denom}"
      if not denom or oid in SEEN_IDS:
        continue

      # Dotiahnutie poslednej polohy RA, DEC a G magnitudy z gaiadr3.sso_observation
      safe_denom = denom.replace("'", "''")
      q_obs = f"""
            SELECT TOP 1 ra, dec, g_mag
            FROM gaiadr3.sso_observation
            WHERE denomination = '{safe_denom}'
            """
      obs_df = Gaia.launch_job(q_obs).get_results().to_pandas()
      if len(obs_df) == 0:
        continue

      ra = float(obs_df.iloc[0]["ra"])
      dec = float(obs_df.iloc[0]["dec"])
      mag = float(obs_df.iloc[0].get("g_mag", 18.0) or 18.0)
      ecc = float(r.get("eccentricity", 0.0) or 0.0)
      inc = float(r.get("inclination", 0.0) or 0.0)
      sma = float(r.get("semi_major_axis", 0.0) or 0.0)
      checked += 1

      if ecc >= 1.0:
        cat = "HYPERBOLIC_INTERSTELLAR_CANDIDATE"
      elif ecc >= 0.75:
        cat = "EXTREME_ECCENTRICITY_COMET_OR_NEO"
      else:
        cat = "HIGH_INCLINATION_TNO_OR_CENTAUR"

      sim_k, sim_n, _, _ = check_simbad_and_mpc(ra, dec, None)
      mpc_lbl = f"MPC_{int(num_mp)}" if has_mp else f"UNNUMBERED_{denom}"

      row = {
          "timestamp_utc": datetime.now(timezone.utc).isoformat(),
          "source_mission": "Gaia_DR3_SSO",
          "category": cat,
          "object_id": oid,
          "ra_deg": ra,
          "dec_deg": dec,
          "mag": round(mag, 2),
          "speed_arcsec_hr": np.nan,
          "eccentricity": round(ecc, 5),
          "inclination_deg": round(inc, 2),
          "simbad_status": sim_n,
          "mpc_status": mpc_lbl,
          "metrics": (
              f"e={ecc:.5f} | inc={inc:.2f} deg | a={sma:.3f} AU | {mpc_lbl}"
          ),
      }
      save_discovery(row, is_known=(sim_k or has_mp))
    print(f"  [Gaia SSO] Skontrolovanych {checked} drah z gaiadr3.sso_orbits.")
  except Exception as e:
    print(f"  [Gaia SSO info] {e}")


def main():
  print("=== SPUSTAM MODUL 6: SOLAR SYSTEM & MOVING OBJECTS HUNTER (5.5h) ===")
  cycle = 0
  while (time.time() - START_TIME) < RUNTIME_SECONDS:
    cycle += 1
    elapsed_min = (time.time() - START_TIME) / 60.0
    print(f"\n--- Cyklus #{cycle} | Uplynulo: {elapsed_min:.1f} / 325 min ---")
    scan_alerce_sso_stream()
    scan_gaia_sso_orbits()
    time.sleep(10)
  print("=== MODUL 6 USPESNE DOKONCIL 5.5H BEH ===")


if __name__ == "__main__":
  main()

