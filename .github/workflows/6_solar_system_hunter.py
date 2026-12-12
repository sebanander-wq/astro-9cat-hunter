from datetime import datetime, timezone
import os
import random
import time
import warnings
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u
from astroquery.gaia import Gaia
from astroquery.imcce import Skybot
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")

RUNTIME_SECONDS = 325 * 60  # 5 hodin 25 minut
START_TIME = time.time()

BASE_DIR = "OBJEVY"
NO_SIMBAD_DIR = os.path.join(BASE_DIR, "NO_SIMBAD")
KNOWN_DIR = os.path.join(BASE_DIR, "KNOWN")
os.makedirs(NO_SIMBAD_DIR, exist_ok=True)
os.makedirs(KNOWN_DIR, exist_ok=True)

ALERCE_URL = "https://api.alerce.online/ztf/v1/objects/"
SIMBAD_TAP_URLS = [
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
]
SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"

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


def make_session():
  # Session s automatickym opakovanim pri vypadkoch (429/5xx/timeout)
  s = requests.Session()
  retry = Retry(
      total=4,
      connect=4,
      read=3,
      backoff_factor=2,
      status_forcelist=[429, 500, 502, 503, 504],
      allowed_methods=frozenset(["GET", "POST"]),
      raise_on_status=False,
  )
  ad = HTTPAdapter(max_retries=retry)
  s.mount("https://", ad)
  s.mount("http://", ad)
  s.headers.update({"User-Agent": "sso-hunter/1.1 (python-requests)"})
  return s


SESSION = make_session()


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


def check_simbad(ra, dec, radius_arcsec=10.0):
  """SIMBAD cez TAP (nezavisle od verzie astroquery). Vrati (known, name)."""
  adql = (
      "SELECT TOP 1 main_id FROM basic WHERE "
      f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius_arcsec / 3600.0}))"
  )
  payload = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
  for url in SIMBAD_TAP_URLS:
    try:
      r = SESSION.post(url, data=payload, timeout=30)
      time.sleep(0.3)  # SIMBAD limit ~5-6 dotazov/s
      text = r.text.strip()
      if r.status_code != 200 or not text or text.startswith("<"):
        continue
      lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
      if len(lines) >= 2:
        return True, lines[1].strip().strip('"')
      return False, "NONE"
    except requests.exceptions.RequestException:
      continue
  return False, "SIMBAD_ERROR"


def check_mpc_skybot(ra, dec, epoch_jd):
  """Skybot (IMCCE): zname teleso na danom mieste a case? Vrati (known, name)."""
  coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
  try:
    # location I41 = Palomar Mountain (ZTF); epoch musi byt Time objekt
    sb = Skybot.cone_search(
        coord, 15 * u.arcsec, Time(epoch_jd, format="jd"), location="I41"
    )
    if sb is not None and len(sb) > 0:
      return True, str(sb["Name"][0])
    return False, "UNCATALOGED_MPC"
  except RuntimeError as e:
    # Skybot hlasi prazdne pole ako vynimku -> nic znameho na tomto mieste
    if "No solar system object" in str(e):
      return False, "UNCATALOGED_MPC"
    return False, "MPC_CHECK_TIMEOUT"
  except Exception:
    return False, "MPC_CHECK_TIMEOUT"


def check_simbad_and_mpc(ra, dec, epoch_jd=None):
  sim_known, sim_name = check_simbad(ra, dec)

  mpc_known = False
  mpc_name = "UNCATALOGED_MPC"
  if epoch_jd is not None:
    mpc_known, mpc_name = check_mpc_skybot(ra, dec, epoch_jd)

  return sim_known, sim_name, mpc_known, mpc_name


def check_sbdb(name):
  """JPL SBDB podla oznacenia. Vrati (known, label); known=None pri chybe."""
  try:
    r = SESSION.get(SBDB_URL, params={"sstr": name}, timeout=25)
    if r.status_code == 200:
      obj = r.json().get("object", {})
      return True, str(obj.get("fullname", name)).strip()
    if r.status_code == 300:  # viac zhod = urcite existuje
      return True, name
    if r.status_code == 404:
      return False, "NOT_IN_SBDB"
  except Exception:
    pass
  return None, "SBDB_ERROR"


def scan_alerce_sso_stream():
  """Tahanie zivych pohybujucich sa objektov a NEO alertov z ALeRCE ZTF streamu."""
  params = {
      # asteroid je trieda stamp_classifier-a (lc_classifier ju nema)
      "classifier": "stamp_classifier",
      "class": "asteroid",
      "ranking": 1,
      "page": random.randint(1, 40),
      "page_size": 50,
      "order_by": "lastmjd",
      "order_mode": "DESC",
  }
  try:
    r = SESSION.get(
        ALERCE_URL,
        params=params,
        headers={"Accept": "application/json"},
        timeout=30,
    )
    if r.status_code != 200 or not r.text.strip().startswith("{"):
      print(f"  [ALeRCE SSO info] HTTP {r.status_code}: {r.text[:150]!r}")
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
      mag = 19.5  # g_r_max je farebny index, nie magnituda -> berieme magpsf z detekcie
      checked += 1

      speed_arcsec_hr = 0.0
      epoch_jd = last_mjd + 2400000.5
      try:
        det_url = f"{ALERCE_URL}{oid}/detections"
        dr = SESSION.get(
            det_url, headers={"Accept": "application/json"}, timeout=20
        )
        if dr.status_code == 200 and dr.text.strip().startswith("["):
          dets = dr.json()
          if len(dets) >= 1:
            dets_sorted = sorted(dets, key=lambda x: x.get("mjd", 0))
            d0, d1 = dets_sorted[0], dets_sorted[-1]
            # pohybujuci sa objekt: pozicia musi byt z POSLEDNEJ detekcie, nie priemer
            ra = float(d1["ra"])
            dec = float(d1["dec"])
            epoch_jd = d1["mjd"] + 2400000.5
            if d1.get("magpsf") is not None:
              mag = float(d1["magpsf"])
            if len(dets) >= 2:
              dt_hr = max((d1["mjd"] - d0["mjd"]) * 24.0, 0.01)
              c0 = SkyCoord(d0["ra"] * u.deg, d0["dec"] * u.deg)
              c1 = SkyCoord(d1["ra"] * u.deg, d1["dec"] * u.deg)
              dist_arcsec = c0.separation(c1).arcsec
              speed_arcsec_hr = dist_arcsec / dt_hr
      except Exception:
        pass

      if speed_arcsec_hr > 30.0 or ndet <= 3:
        sim_k, sim_n, mpc_k, mpc_n = check_simbad_and_mpc(ra, dec, epoch_jd)
        if mpc_n == "MPC_CHECK_TIMEOUT":
          # kontrola zlyhala -> neukladat ako novy objekt, skusime nabuduce
          continue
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
        # znamy = podla MPC/Skybot. SIMBAD (hviezdy/galaxie) neurcuje, ci je asteroid znamy
        save_discovery(row, is_known=mpc_k)
    print(f"  [ALeRCE SSO] Skontrolovanych {checked} ZTF moving objektov.")
  except Exception as e:
    print(f"  [ALeRCE SSO info] {e}")


def scan_gaia_sso_orbits():
  """Hladanie VYHRADNE necislovanych (novych) asteroidov a komet s extremnou drahou v Gaia DR3."""
  # ADQL nepodporuje OFFSET -> nahodny rez v hlavnej poloosi
  a_lo = random.uniform(0.7, 8.0)
  a_hi = a_lo + 0.5
  query = f"""
    SELECT TOP 40
        o.number_mp, o.denomination,
        o.eccentricity, o.inclination, o.semi_major_axis
    FROM gaiadr3.sso_orbits AS o
    WHERE o.number_mp IS NULL
      AND (o.eccentricity > 0.55 OR o.inclination > 35.0)
      AND o.semi_major_axis BETWEEN {a_lo:.3f} AND {a_hi:.3f}
    """
  try:
    job = Gaia.launch_job(query)
    df = job.get_results().to_pandas()
    if len(df) == 0:
      print(f"  [Gaia SSO] Prazdny rez a={a_lo:.2f}-{a_hi:.2f} AU.")
      return

    checked = 0
    for _, r in df.iterrows():
      denom = str(r.get("denomination", "")).strip()
      oid = f"GaiaSSO_UNNUM_{denom}"
      if not denom or oid in SEEN_IDS:
        continue

      safe_denom = denom.replace("'", "")
      q_obs = f"SELECT TOP 1 ra, dec, g_mag FROM gaiadr3.sso_observation WHERE denomination = '{safe_denom}'"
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
      elif ecc >= 0.55:
        cat = "EXTREME_ECCENTRICITY_COMET_OR_NEO"
      else:
        cat = "HIGH_INCLINATION_TNO_OR_CENTAUR"

      sim_k, sim_n = check_simbad(ra, dec)
      # Skutocna kontrola: je oznacenie dnes v JPL SBDB (cislovane/pomenovane/zname)?
      mpc_k, mpc_lbl = check_sbdb(denom)
      if mpc_k is None:
        continue  # kontrola zlyhala -> skusime nabuduce
      if not mpc_k:
        mpc_lbl = f"UNNUMBERED_{denom}"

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
      save_discovery(row, is_known=mpc_k)
    print(f"  [Gaia SSO] Skontrolovanych {checked} necislovanych drah.")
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
