
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from datetime import datetime, timezone
from io import StringIO
import json
import os
import random
import re
import socket
import time
import warnings

from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u
from astroquery.imcce import Skybot
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")
socket.setdefaulttimeout(20)

RUNTIME_SECONDS = float(os.getenv("RUNTIME_MIN", "325")) * 60
START_TIME = time.time()

BASE_DIR = "OBJEVY"
NO_SIMBAD_DIR = os.path.join(BASE_DIR, "NO_SIMBAD")
KNOWN_DIR = os.path.join(BASE_DIR, "KNOWN")
os.makedirs(NO_SIMBAD_DIR, exist_ok=True)
os.makedirs(KNOWN_DIR, exist_ok=True)

ALERCE_URL = "https://api.alerce.online/ztf/v1/objects/"
SCOUT_URL = "https://ssd-api.jpl.nasa.gov/scout.api"
PCCP_URL = "https://minorplanetcenter.net/iau/NEO/pccp_tabular.html"
TNS_URL = "https://www.wis-tns.org/api/get/search"
SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"
GAIA_TAP_URLS = ["https://gea.esac.esa.int/tap-server/tap/sync"]
SIMBAD_TAP_URLS = [
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
]

AST_MAX_AGE_DAYS = float(os.getenv("AST_MAX_AGE_DAYS", "2"))
SN_MAX_AGE_DAYS = float(os.getenv("SN_MAX_AGE_DAYS", "5"))
SN_MAX_FIRST_AGE_DAYS = float(os.getenv("SN_MAX_FIRST_AGE_DAYS", "30"))
SN_MIN_PROB = float(os.getenv("SN_MIN_PROB", "0.8"))
SN_MAX_MAG = float(os.getenv("SN_MAX_MAG", "20.5"))
NEO_SCORE_MIN = float(os.getenv("NEO_SCORE_MIN", "25"))
COMET_SCORE_MIN = float(os.getenv("COMET_SCORE_MIN", "40"))
MAX_PAGES = 10

TNS_KEY = os.getenv("TNS_API_KEY", "")
TNS_BOT_ID = os.getenv("TNS_BOT_ID", "")
TNS_BOT_NAME = os.getenv("TNS_BOT_NAME", "")

HTTP_TIMEOUT = (8, 20)       # (pripojenie, cakanie na data) - prisny limit pre KAZDE sietove volanie
HTTP_TOTAL_CAP = 40.0        # s: celkovy strop na odpoved (aj ked data pomaly kvapkaju)
FUTURE_TIMEOUT = 40          # s: limit na future.result(...)

try:
  Skybot.TIMEOUT = 25      # astroquery: vlastny timeout, ak ho trieda pouziva
except Exception:
  pass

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


def log(msg):
  print(msg, flush=True)


def make_session():
  # Session s obmedzenym opakovanim (timeouty sa neopakuju, aby sa beh nezdrzoval)
  s = requests.Session()
  retry = Retry(
      total=2,
      connect=2,
      read=0,
      status=2,
      backoff_factor=1.0,
      status_forcelist=[429, 500, 502, 503, 504],
      allowed_methods=frozenset(["GET", "POST"]),
      raise_on_status=False,
  )
  ad = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=16)
  s.mount("https://", ad)
  s.mount("http://", ad)
  s.headers.update({"User-Agent": "sso-sn-hunter/2.0 (python-requests)"})
  return s


SESSION = make_session()
SKY_POOL = ThreadPoolExecutor(max_workers=4)


def http_request(method, url, **kw):
  """requests s timeout=(8, 20) a celkovym stropom 40 s na stiahnutie odpovede."""
  kw.pop("timeout", None)
  t0 = time.time()
  r = SESSION.request(method, url, timeout=HTTP_TIMEOUT, stream=True, **kw)
  try:
    parts = []
    for chunk in r.iter_content(chunk_size=65536):
      parts.append(chunk)
      if time.time() - t0 > HTTP_TOTAL_CAP:
        raise requests.exceptions.ReadTimeout("prekroceny celkovy limit odpovede")
    r._content = b"".join(parts)
    r._content_consumed = True
  finally:
    r.close()
  return r


def now_mjd():
  return time.time() / 86400.0 + 40587.0


def load_seen_ids():
  seen = set()
  for folder in [NO_SIMBAD_DIR, KNOWN_DIR]:
    if not os.path.exists(folder):
      continue
    for fn in os.listdir(folder):
      if fn.endswith(".csv") and (fn.startswith("SSO_") or fn.startswith("SN_")):
        try:
          df = pd.read_csv(os.path.join(folder, fn), usecols=["object_id"])
          seen.update(df["object_id"].astype(str).tolist())
        except Exception:
          pass
  return seen


SEEN_IDS = load_seen_ids()
CHECKED = set()      # objekty uz vyhodnotene v tomto behu (aj ked sa neulozili)


def save_discovery(row_dict, is_known=False):
  obj_id = str(row_dict["object_id"])
  if obj_id in SEEN_IDS:
    return
  SEEN_IDS.add(obj_id)

  cat = row_dict["category"]
  prefix = "SN" if cat.startswith("SUPERNOVA") else "SSO"
  target_dir = KNOWN_DIR if is_known else NO_SIMBAD_DIR
  filepath = os.path.join(target_dir, f"{prefix}_{cat}.csv")

  df_new = pd.DataFrame([row_dict], columns=COLUMNS)
  write_header = not os.path.exists(filepath)
  df_new.to_csv(filepath, mode="a", header=write_header, index=False)
  tag = "KNOWN" if is_known else "NO_SIMBAD_NEW"
  log(
      f"[OBJAV | {tag}] {cat} | {obj_id} | RA={row_dict['ra_deg']:.5f},"
      f" DEC={row_dict['dec_deg']:.5f} | {row_dict['metrics']}"
  )


# ----------------------------------------------------------------------
# Pomocne parsery suradnic
# ----------------------------------------------------------------------
def parse_ra_deg(x):
  s = str(x).strip()
  if not s or s.lower() in ("nan", "none"):
    raise ValueError("prazdna RA")
  if re.search(r"[:\s]", s):
    p = [float(v) for v in re.split(r"[:\s]+", s) if v]
    return 15.0 * (p[0] + (p[1] if len(p) > 1 else 0) / 60.0 + (p[2] if len(p) > 2 else 0) / 3600.0)
  return float(s)


def parse_dec_deg(x):
  s = str(x).strip()
  if not s or s.lower() in ("nan", "none"):
    raise ValueError("prazdna Dec")
  if re.search(r"[:\s]", s):
    p = [v for v in re.split(r"[:\s]+", s) if v]
    sign = -1.0 if p[0].startswith("-") else 1.0
    d = abs(float(p[0]))
    return sign * (d + (float(p[1]) if len(p) > 1 else 0) / 60.0 + (float(p[2]) if len(p) > 2 else 0) / 3600.0)
  return float(s)


# ----------------------------------------------------------------------
# TAP (SIMBAD / Gaia) s prisnymi timeoutmi
# ----------------------------------------------------------------------
def tap_csv(urls, adql):
  """ADQL -> DataFrame. None = sluzba nedostupna/timeout/chyba."""
  payload = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
  for url in urls:
    try:
      r = http_request("POST", url, data=payload)
    except requests.exceptions.RequestException:
      continue
    text = r.text.strip()
    if r.status_code != 200 or not text or text.startswith("<"):
      continue
    try:
      return pd.read_csv(StringIO(text), comment="#")
    except pd.errors.EmptyDataError:
      return pd.DataFrame()
    except Exception:
      continue
  return None


def simbad_hits(ra, dec, radius_arcsec=10.0):
  """Zoznam (main_id, otype) v okruhu; None = SIMBAD nedostupny."""
  adql = (
      "SELECT TOP 5 main_id, otype FROM basic WHERE "
      f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius_arcsec / 3600.0}))"
  )
  df = tap_csv(SIMBAD_TAP_URLS, adql)
  time.sleep(0.3)  # SIMBAD limit ~5-6 dotazov/s
  if df is None:
    return None
  if len(df) == 0 or "main_id" not in df.columns:
    return []
  ot = df["otype"] if "otype" in df.columns else pd.Series([""] * len(df))
  return [(str(a).strip(), str(b).strip()) for a, b in zip(df["main_id"], ot)]


def check_simbad(ra, dec, radius_arcsec=10.0):
  """Informativny SIMBAD stav pre pohybujuce sa objekty. Vrati (known, name)."""
  hits = simbad_hits(ra, dec, radius_arcsec)
  if hits is None:
    return False, "SIMBAD_ERROR"
  if hits:
    return True, hits[0][0]
  return False, "NONE"


# ----------------------------------------------------------------------
# MPC / Skybot / SBDB / TNS
# ----------------------------------------------------------------------
def check_mpc_skybot(ra, dec, epoch_jd):
  """Skybot (IMCCE): zname teleso na danom mieste a case? Vrati (known, name)."""
  def _call():
    coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
    # location I41 = Palomar Mountain (ZTF); epoch musi byt Time objekt
    return Skybot.cone_search(coord, 15 * u.arcsec, Time(epoch_jd, format="jd"), location="I41")

  fut = SKY_POOL.submit(_call)
  try:
    sb = fut.result(timeout=FUTURE_TIMEOUT)
    if sb is not None and len(sb) > 0:
      return True, str(sb["Name"][0])
    return False, "UNCATALOGED_MPC"
  except (FuturesTimeout, TimeoutError):
    return False, "MPC_CHECK_TIMEOUT"
  except RuntimeError as e:
    # Skybot hlasi prazdne pole ako vynimku -> nic znameho na tomto mieste
    if "No solar system object" in str(e):
      return False, "UNCATALOGED_MPC"
    return False, "MPC_CHECK_TIMEOUT"
  except Exception:
    return False, "MPC_CHECK_TIMEOUT"


def check_sbdb(name):
  """JPL SBDB podla oznacenia. Vrati (known, label); known=None pri chybe."""
  try:
    r = http_request("GET", SBDB_URL, params={"sstr": name})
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


def check_tns(ra, dec, radius_arcsec=5.0):
  """TNS cross-match (len ak je nastaveny API kluc). Vrati (known, label); known=None = nekontrolovane/chyba."""
  if not (TNS_KEY and TNS_BOT_ID and TNS_BOT_NAME):
    return None, "TNS_NOT_CHECKED"
  headers = {"User-Agent": 'tns_marker{"tns_id":"%s","type":"bot","name":"%s"}' % (TNS_BOT_ID, TNS_BOT_NAME)}
  data = {
      "api_key": TNS_KEY,
      "data": json.dumps({"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": str(radius_arcsec), "units": "arcsec"}),
  }
  try:
    r = http_request("POST", TNS_URL, headers=headers, data=data)
    if r.status_code != 200:
      return None, "TNS_CHECK_FAILED"
    reply = r.json().get("data", {}).get("reply", [])
    if isinstance(reply, list) and reply:
      return True, f"{reply[0].get('prefix', '')} {reply[0].get('objname', '')}".strip()
    return False, "NOT_IN_TNS"
  except Exception:
    return None, "TNS_CHECK_FAILED"


# ----------------------------------------------------------------------
# ALeRCE: iba NAJNOVSIE objekty (zoradene podla lastmjd, strankuje sa kym nie su prilis stare)
# ----------------------------------------------------------------------
def alerce_recent(classifier, klass, max_age_days, min_prob=None, max_pages=MAX_PAGES):
  cutoff = now_mjd() - max_age_days
  for page in range(1, max_pages + 1):
    params = {
        "classifier": classifier,
        "class": klass,
        "ranking": 1,
        "page": page,
        "page_size": 50,
        "order_by": "lastmjd",
        "order_mode": "DESC",
    }
    if min_prob is not None:
      params["probability"] = min_prob
    r = http_request("GET", ALERCE_URL, params=params, headers={"Accept": "application/json"})
    if r.status_code in (400, 422) and "probability" in params:
      params.pop("probability")           # API nepozna filter -> filtrujeme na klientovi
      r = http_request("GET", ALERCE_URL, params=params, headers={"Accept": "application/json"})
    if r.status_code != 200 or not r.text.strip().startswith("{"):
      log(f"  [ALeRCE {klass}] HTTP {r.status_code}: {r.text[:120]!r}")
      return
    items = r.json().get("items", [])
    if not items:
      return
    if page == 1:
      newest = max(float(i.get("lastmjd", 0) or 0) for i in items)
      log(f"  [ALeRCE {klass}] najnovsi objekt je {now_mjd() - newest:.1f} dni stary")
    any_recent = False
    for it in items:
      if float(it.get("lastmjd", 0) or 0) >= cutoff:
        any_recent = True
        yield it
    if not any_recent:
      return


def fetch_detections(oid):
  r = http_request("GET", f"{ALERCE_URL}{oid}/detections", headers={"Accept": "application/json"})
  if r.status_code == 200 and r.text.strip().startswith("["):
    return sorted(r.json(), key=lambda x: x.get("mjd", 0))
  return None


# ----------------------------------------------------------------------
# Vetva 1: pohybujuce sa objekty (ZTF asteroid trieda)
# ----------------------------------------------------------------------
def scan_alerce_sso_stream():
  """Najnovsie ZTF pohybujuce sa objekty; neznamy v MPC (Skybot) = kandidat na novy asteroid/kometu."""
  try:
    checked = 0
    for it in alerce_recent("stamp_classifier", "asteroid", AST_MAX_AGE_DAYS):
      oid = str(it.get("oid", ""))
      if not oid or oid in SEEN_IDS or oid in CHECKED:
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
        dets = fetch_detections(oid)
        if dets:
          d0, d1 = dets[0], dets[-1]
          # pohybujuci sa objekt: pozicia musi byt z POSLEDNEJ detekcie, nie priemer
          ra, dec = float(d1["ra"]), float(d1["dec"])
          epoch_jd = d1["mjd"] + 2400000.5
          if d1.get("magpsf") is not None:
            mag = float(d1["magpsf"])
          if len(dets) >= 2:
            dt_hr = max((d1["mjd"] - d0["mjd"]) * 24.0, 0.01)
            c0 = SkyCoord(d0["ra"] * u.deg, d0["dec"] * u.deg)
            c1 = SkyCoord(d1["ra"] * u.deg, d1["dec"] * u.deg)
            speed_arcsec_hr = c0.separation(c1).arcsec / dt_hr
      except Exception:
        pass

      if speed_arcsec_hr > 30.0 or ndet <= 3:
        mpc_k, mpc_n = check_mpc_skybot(ra, dec, epoch_jd)
        if mpc_n == "MPC_CHECK_TIMEOUT":
          continue          # kontrola zlyhala -> neukladat, skusime v dalsom cykle
        sim_k, sim_n = check_simbad(ra, dec)
        cat = ("UNCATALOGED_NEO_OR_FAST_MOVER" if speed_arcsec_hr > 60.0
               else "ZTF_MOVING_OBJECT_CANDIDATE")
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
      CHECKED.add(oid)
    log(f"  [ALeRCE SSO] Skontrolovanych {checked} najnovsich ZTF moving objektov.")
  except Exception as e:
    log(f"  [ALeRCE SSO info] {e}")


# ----------------------------------------------------------------------
# Vetva 2: kandidati na supernovy (mlade, stacionarne, SN trieda)
# ----------------------------------------------------------------------
def scan_alerce_supernovae():
  """Najnovsie ZTF objekty triedy SN: aspon 2 detekcie, mlade, stacionarne, dost jasne."""
  try:
    checked = 0
    mjd_now = now_mjd()
    for it in alerce_recent("stamp_classifier", "SN", SN_MAX_AGE_DAYS, min_prob=SN_MIN_PROB):
      oid = str(it.get("oid", ""))
      if not oid or oid in SEEN_IDS or oid in CHECKED:
        continue
      prob = it.get("probability")
      if prob is not None and float(prob) < SN_MIN_PROB:
        continue
      ndet = int(it.get("ndet", 0))
      first_mjd = float(it.get("firstmjd", 0.0))
      if ndet < 2 or (mjd_now - first_mjd) > SN_MAX_FIRST_AGE_DAYS:
        CHECKED.add(oid)
        continue
      checked += 1

      dets = fetch_detections(oid)
      if not dets or len(dets) < 2:
        continue          # detekcie sa nepodarilo ziskat -> skusime znova
      ras = np.array([float(d["ra"]) for d in dets])
      decs = np.array([float(d["dec"]) for d in dets])
      ra, dec = float(np.median(ras)), float(np.median(decs))
      spread = float(np.max(SkyCoord(ras * u.deg, decs * u.deg).separation(
          SkyCoord(ra * u.deg, dec * u.deg)).arcsec))
      mags = [float(d["magpsf"]) for d in dets if d.get("magpsf") is not None]
      if spread > 1.5 or not mags:
        CHECKED.add(oid)           # pohybuje sa / bez fotometrie -> nie je SN
        continue
      mag_last, mag_peak = mags[-1], min(mags)
      rise = mags[0] - mag_last    # >0 = jasnie
      if mag_last > SN_MAX_MAG and mag_peak > SN_MAX_MAG:
        CHECKED.add(oid)
        continue

      hits = simbad_hits(ra, dec, 5.0)
      if hits is None:
        continue                   # SIMBAD nedostupny -> nabuduce
      sn_hits = [h for h in hits if h[1].startswith("SN") or h[1] in ("No*", "No?", "CV*", "CV?")]
      host = hits[0][0] if hits else "NONE"
      tns_k, tns_n = check_tns(ra, dec)
      if TNS_KEY and tns_k is None:
        continue                   # TNS je nastaveny, ale kontrola zlyhala -> nabuduce
      known = bool(sn_hits) or bool(tns_k)
      sim_n = sn_hits[0][0] if sn_hits else (f"HOST:{host}" if hits else "NONE")

      row = {
          "timestamp_utc": datetime.now(timezone.utc).isoformat(),
          "source_mission": "ZTF_ALeRCE_SN",
          "category": "SUPERNOVA_CANDIDATE",
          "object_id": oid,
          "ra_deg": ra,
          "dec_deg": dec,
          "mag": round(mag_last, 2),
          "speed_arcsec_hr": np.nan,
          "eccentricity": np.nan,
          "inclination_deg": np.nan,
          "simbad_status": sim_n,
          "mpc_status": "N/A",
          "metrics": (
              f"ndet={ndet} | age_d={mjd_now - first_mjd:.1f} | rise_mag={rise:.2f} | "
              f"peak={mag_peak:.2f} | spread={spread:.2f} arcsec | prob={prob} | tns={tns_n}"
          ),
      }
      save_discovery(row, is_known=known)
      CHECKED.add(oid)
    log(f"  [ALeRCE SN] Vyhodnotenych {checked} najnovsich SN kandidatov.")
  except Exception as e:
    log(f"  [ALeRCE SN info] {e}")


# ----------------------------------------------------------------------
# Vetva 3: JPL Scout / NEOCP - nepotvrdene NEO a komet-podobne objekty
# ----------------------------------------------------------------------
def _f(x, default=0.0):
  try:
    return float(x)
  except (TypeError, ValueError):
    return default


def scan_scout_neocp():
  """NEOCP cez JPL Scout: objekty cakajuce na potvrdenie (este bez oficialneho oznacenia)."""
  try:
    r = http_request("GET", SCOUT_URL, headers={"Accept": "application/json"})
    if r.status_code != 200:
      log(f"  [Scout] HTTP {r.status_code}")
      return
    data = r.json().get("data", [])
    new = 0
    for d in data:
      name = str(d.get("objectName", "")).strip()
      if not name or name in SEEN_IDS:
        continue
      neo, tj = _f(d.get("neoScore")), _f(d.get("tisserandScore"))
      if neo < NEO_SCORE_MIN and tj < COMET_SCORE_MIN:
        continue
      try:
        ra, dec = parse_ra_deg(d.get("ra")), parse_dec_deg(d.get("dec"))
      except Exception:
        continue
      comet_like = tj >= COMET_SCORE_MIN and tj >= neo
      cat = "NEOCP_UNCONFIRMED_COMET_LIKE" if comet_like else "NEOCP_UNCONFIRMED_NEO"
      rate = _f(d.get("rate"))
      row = {
          "timestamp_utc": datetime.now(timezone.utc).isoformat(),
          "source_mission": "JPL_Scout_NEOCP",
          "category": cat,
          "object_id": name,
          "ra_deg": ra,
          "dec_deg": dec,
          "mag": round(_f(d.get("Vmag"), 99.0), 2),
          "speed_arcsec_hr": round(rate * 60.0, 2),
          "eccentricity": np.nan,
          "inclination_deg": np.nan,
          "simbad_status": "N/A",
          "mpc_status": "NEOCP_UNCONFIRMED",
          "metrics": (
              f"neoScore={neo:.0f} | tjScore={tj:.0f} | pha={_f(d.get('phaScore')):.0f} | "
              f"ndet={int(_f(d.get('nObs')))} | arc_h={_f(d.get('arc')):.1f} | H={_f(d.get('H')):.1f} | "
              f"rating={d.get('rating')} | moid={d.get('moid')} | speed={rate * 60.0:.1f}"
          ),
      }
      save_discovery(row, is_known=False)
      new += 1
    log(f"  [Scout/NEOCP] {len(data)} objektov na NEOCP, {new} novych kandidatov.")
  except Exception as e:
    log(f"  [Scout info] {e}")


# ----------------------------------------------------------------------
# Vetva 4: MPC PCCP - mozne nove komety
# ----------------------------------------------------------------------
def _find_col(cols, *needles):
  for c in cols:
    cl = str(c).lower()
    if any(n in cl for n in needles):
      return c
  return None


def scan_pccp_comets():
  """Possible Comet Confirmation Page: nepotvrdene komety (HTML tabulka)."""
  try:
    r = http_request("GET", PCCP_URL)
    if r.status_code != 200:
      log(f"  [PCCP] HTTP {r.status_code}")
      return
    try:
      tables = pd.read_html(StringIO(r.text))
    except Exception as e:
      log(f"  [PCCP] tabulku sa nepodarilo nacitat ({e}) - je nainstalovany lxml?")
      return
    table = next((t for t in tables if _find_col(t.columns, "desig") is not None), None)
    if table is None:
      log("  [PCCP] tabulka s docasnym oznacenim nenajdena (zmenil sa format stranky?)")
      return
    c_id = _find_col(table.columns, "desig")
    c_ra, c_dec = _find_col(table.columns, "r.a", "ra"), _find_col(table.columns, "decl", "dec")
    c_v, c_n = _find_col(table.columns, "v"), _find_col(table.columns, "nobs")
    c_arc, c_h = _find_col(table.columns, "arc"), _find_col(table.columns, "h")
    new = 0
    for _, row_t in table.iterrows():
      name = str(row_t[c_id]).strip()
      if not name or name.lower() == "nan" or name in SEEN_IDS:
        continue
      try:
        ra, dec = parse_ra_deg(row_t[c_ra]), parse_dec_deg(row_t[c_dec])
      except Exception:
        continue
      row = {
          "timestamp_utc": datetime.now(timezone.utc).isoformat(),
          "source_mission": "MPC_PCCP",
          "category": "PCCP_POSSIBLE_COMET",
          "object_id": name,
          "ra_deg": ra,
          "dec_deg": dec,
          "mag": round(_f(row_t[c_v] if c_v is not None else None, 99.0), 2),
          "speed_arcsec_hr": np.nan,
          "eccentricity": np.nan,
          "inclination_deg": np.nan,
          "simbad_status": "N/A",
          "mpc_status": "PCCP_UNCONFIRMED",
          "metrics": (
              f"ndet={int(_f(row_t[c_n] if c_n is not None else None))} | "
              f"arc_d={_f(row_t[c_arc] if c_arc is not None else None):.2f} | "
              f"H={_f(row_t[c_h] if c_h is not None else None):.1f} | possible comet (PCCP)"
          ),
      }
      save_discovery(row, is_known=False)
      new += 1
    log(f"  [PCCP] {len(table)} moznych komet na stranke, {new} novych.")
  except Exception as e:
    log(f"  [PCCP info] {e}")


# ----------------------------------------------------------------------
# Vetva 5: Gaia DR3 necislovane drahy (zriedka prinesie nieco nove)
# ----------------------------------------------------------------------
def scan_gaia_sso_orbits():
  """Necislovane asteroidy/komety s extremnou drahou v Gaia DR3; znamy = je v JPL SBDB."""
  # ADQL nepodporuje OFFSET -> nahodny rez v hlavnej poloosi
  a_lo = random.uniform(0.7, 8.0)
  a_hi = a_lo + 0.5
  query = (
      "SELECT TOP 40 o.number_mp, o.denomination, o.eccentricity, o.inclination, o.semi_major_axis "
      "FROM gaiadr3.sso_orbits AS o WHERE o.number_mp IS NULL "
      "AND (o.eccentricity > 0.55 OR o.inclination > 35.0) "
      f"AND o.semi_major_axis BETWEEN {a_lo:.3f} AND {a_hi:.3f}"
  )
  try:
    df = tap_csv(GAIA_TAP_URLS, query)
    if df is None:
      log("  [Gaia SSO] sluzba nedostupna / timeout")
      return
    if len(df) == 0:
      log(f"  [Gaia SSO] Prazdny rez a={a_lo:.2f}-{a_hi:.2f} AU.")
      return

    checked = 0
    for _, r in df.iterrows():
      denom = str(r.get("denomination", "")).strip()
      oid = f"GaiaSSO_UNNUM_{denom}"
      if not denom or denom.lower() == "nan" or oid in SEEN_IDS:
        continue
      safe_denom = denom.replace("'", "")
      obs = tap_csv(GAIA_TAP_URLS,
                    f"SELECT TOP 1 ra, dec, g_mag FROM gaiadr3.sso_observation WHERE denomination = '{safe_denom}'")
      if obs is None or len(obs) == 0:
        continue
      ra, dec = float(obs.iloc[0]["ra"]), float(obs.iloc[0]["dec"])
      mag = _f(obs.iloc[0].get("g_mag"), 18.0)
      ecc, inc, sma = _f(r.get("eccentricity")), _f(r.get("inclination")), _f(r.get("semi_major_axis"))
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
          "metrics": f"e={ecc:.5f} | inc={inc:.2f} deg | a={sma:.3f} AU | {mpc_lbl}",
      }
      save_discovery(row, is_known=mpc_k)
    log(f"  [Gaia SSO] Skontrolovanych {checked} necislovanych drah.")
  except Exception as e:
    log(f"  [Gaia SSO info] {e}")


def main():
  log("=== SPUSTAM MODUL 6: SOLAR SYSTEM, COMETS & SUPERNOVA HUNTER (5.5h) ===")
  if not (TNS_KEY and TNS_BOT_ID and TNS_BOT_NAME):
    log("TNS nie je nastaveny (TNS_API_KEY/TNS_BOT_ID/TNS_BOT_NAME) - SN kandidati sa v TNS NEkontroluju.")
  cycle = 0
  while (time.time() - START_TIME) < RUNTIME_SECONDS:
    cycle += 1
    elapsed_min = (time.time() - START_TIME) / 60.0
    log(f"\n--- Cyklus #{cycle} | Uplynulo: {elapsed_min:.1f} / {RUNTIME_SECONDS / 60:.0f} min ---")
    scan_alerce_sso_stream()
    scan_alerce_supernovae()
    if cycle % 2 == 1:
      scan_scout_neocp()
    if cycle % 4 == 1:
      scan_pccp_comets()
    if cycle % 15 == 1:
      scan_gaia_sso_orbits()
    time.sleep(10)
  log("=== MODUL 6 USPESNE DOKONCIL BEH ===")


if __name__ == "__main__":
  main()
