#!/usr/bin/env python3
"""
MODUL 7: Overenie + Beta-VAE / IsolationForest zebricek + publikacne grafy.

Vstup : VSETKY CSV pod OBJEVY/ (NO_SIMBAD, KNOWN, SIMBAD_MATCH, RAW_*, TEST_*, *_ALL.csv ...).
        Povodne zaradenie do priecinka sa ignoruje - kazdy objekt sa overi znova a
        vysledok sa porovna s povodnym oznacenim (RECLASSIFICATION_REPORT.csv).
Vystup: OBJEVY/MASTER_NEURAL_RANKED_NO_SIMBAD.csv   zebricek overenych novych objektov
        OBJEVY/REJECTED_KNOWN.csv                   co a preco sa vyradilo ako znamy objekt
        OBJEVY/PENDING_CHECK.csv                    co sa nepodarilo overit (siet/limit) -> nabuduce
        OBJEVY/RECLASSIFICATION_REPORT.csv          povodne oznacenie vs. vysledok overenia (VSETKY objekty)
        OBJEVY/INPUT_INVENTORY.csv                  ktore subory sa precitali / preskocili a preco
        OBJEVY/SUMMARY_NEURAL.md                    top N prehlad
        OBJEVY/PLOTS_ZENODO_AMAVET/*.png            300 DPI grafy

Premenne prostredia (volitelne):
  VERIFY_BUDGET_MIN (310) max. cas na online overovanie
  BATCH_SIZE (150)        objektov v jednom hromadnom TAP dotaze
  CHECKPOINT_EVERY (15000) po kolkych novo overenych sa robi commit+push (GIT_CHECKPOINT=1)
  PARALLEL_BATCHES (3)    kolko davok bezi sucasne
  SOFT_CHECKS (1)         VSX + TOI
  CACHE_TTL_DAYS    (14)  ako dlho platí vysledok overenia
  TOP_N             (25)
  OBS_DEC_MIN       (-10) deklinacia, od ktorej je objekt dobre pozorovatelny zo Slovenska
"""

from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from io import StringIO
from pathlib import Path
import os
import re
import socket
import subprocess
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from requests.adapters import HTTPAdapter
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")
socket.setdefaulttimeout(20)      # poistka pre akukolvek kniznicu bez vlastneho timeoutu
torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

# ----------------------------------------------------------------------
# Konfiguracia
# ----------------------------------------------------------------------
BASE_DIR = Path("OBJEVY")
NO_SIMBAD_DIR = BASE_DIR / "NO_SIMBAD"
PLOTS_DIR = BASE_DIR / "PLOTS_ZENODO_AMAVET"
MASTER_CSV = BASE_DIR / "MASTER_NEURAL_RANKED_NO_SIMBAD.csv"
CACHE_CSV = BASE_DIR / ".verification_cache.csv"
REJECTED_CSV = BASE_DIR / "REJECTED_KNOWN.csv"
PENDING_CSV = BASE_DIR / "PENDING_CHECK.csv"
SUMMARY_MD = BASE_DIR / "SUMMARY_NEURAL.md"
RECLASS_CSV = BASE_DIR / "RECLASSIFICATION_REPORT.csv"
INVENTORY_CSV = BASE_DIR / "INPUT_INVENTORY.csv"

NO_SIMBAD_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

BUDGET_MIN = float(os.getenv("VERIFY_BUDGET_MIN", "310"))
CACHE_TTL_DAYS = int(os.getenv("CACHE_TTL_DAYS", "14"))
TOP_N = int(os.getenv("TOP_N", "25"))
OBS_DEC_MIN = float(os.getenv("OBS_DEC_MIN", "-10"))
REQUEST_PAUSE = 0.3          # SIMBAD limit ~5-6 dotazov/s
MAX_CONSECUTIVE_FAILS = 15   # po tolkych zlyhaniach za sebou povazujeme sluzbu za nedostupnu

SIMBAD_URLS = [
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
]
GAIA_URLS = ["https://gea.esac.esa.int/tap-server/tap/sync"]
SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"

SIMBAD_RADIUS_STELLAR = 10.0     # arcsec (vlastny pohyb hviezd)
SIMBAD_RADIUS_EXTRAGAL = 3.0     # arcsec (v hlbokych poliach by 10" vyradilo skoro vsetko)

CATEGORY_PRIORITY = {
    "HYPERBOLIC_INTERSTELLAR_CANDIDATE": 1,
    "ISOLATED_BH": 2,
    "ISOLATED_BH_CANDIDATE": 2,
    "EARLY_UNIVERSE_DROPOUT_GALAXY": 3,
    "ULTRA_HIGH_Z_OR_DUSTY_AGN": 3,
    "ULTRA_HIGH_Z_CANDIDATE": 3,
    "SPEC_CONFIRMED_HIGHZ": 3,
    "PHOT_CANDIDATE_UNCONFIRMED": 3,
    "TRANSIT_OR_EB": 4,
    "EXOPLANET_OR_TRANSIT_CANDIDATE": 4,
    "SUPERNOVA": 5,
    "SUPERNOVA_CANDIDATE": 5,
    "CV_NOVA": 6,
    "AGN_TRANSIENT": 7,
    "AGN_OR_QUASAR_CANDIDATE": 7,
    "UNCATALOGED_NEO_OR_FAST_MOVER": 8,
    "EXTREME_ECCENTRICITY_COMET_OR_NEO": 8,
    "ZTF_MOVING_OBJECT_CANDIDATE": 8,
    "HIGH_INCLINATION_TNO_OR_CENTAUR": 8,
    "YSO_PROTOSTAR_CANDIDATE": 9,
    "STELLAR_STREAM": 10,
    "STELLAR_STREAM_CANDIDATE": 10,
    "PERIODIC_VAR": 11,
    "PERIODIC_VARIABLE": 11,
    "GAIA_ANOMALY": 12,
    "ANOMALY_CANDIDATE": 12,
}
EXCLUDED_CATEGORIES = {"OPEN_CLUSTER", "OPEN_CLUSTER_CANDIDATE"}

SSO_TOKENS = ("SSO", "NEO", "COMET", "HYPERBOLIC", "MOVING", "TNO", "CENTAUR", "FAST_MOVER", "ASTEROID")
EXTRAGAL_TOKENS = ("HIGH_Z", "DROPOUT", "AGN", "QSO", "QUASAR", "GALAXY", "SPEC_CONFIRMED", "PHOT_CANDIDATE")
VAR_TOKENS = {"VAR", "VARIABLE", "TRANSIT", "EB", "CV", "NOVA", "PERIODIC"}
AGN_TOKENS = ("AGN", "QSO", "QUASAR")


def log(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------
def make_session():
    s = requests.Session()
    retry = Retry(
        total=2, connect=2, read=0, status=2, backoff_factor=1.0,   # read=0: timeout sa NEopakuje, davka sa radsej rozdeli
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET", "POST"]),
        raise_on_status=False,
    )
    ad = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=48)
    s.mount("https://", ad)
    s.mount("http://", ad)
    s.headers.update({"User-Agent": "neural-ranker/2.0 (github-actions; python-requests)"})
    return s


SESSION = make_session()

HTTP_TIMEOUT = (8, 20)        # (pripojenie, cakanie na data) - prisny limit pre KAZDE sietove volanie
HTTP_TOTAL_CAP = 40.0         # s: maximalny celkovy cas jednej odpovede (aj ked data pomaly kvapkaju)
FUTURE_TIMEOUT = 40           # s: limit na jednotlive future.result(...)


def http_request(method, url, **kw):
    """requests s timeout=(8, 20) + celkovy strop 40 s na stiahnutie odpovede."""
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


def tap_csv(urls, adql, timeout=None):
    """ADQL -> DataFrame. None = sluzba nedostupna/chyba/timeout, prazdny DataFrame = bez vysledku."""
    payload = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": "100000", "QUERY": adql}
    for url in urls:
        try:
            r = http_request("POST", url, data=payload)
        except requests.RequestException:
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


# ----------------------------------------------------------------------
# Konfiguracia davkoveho overovania
# ----------------------------------------------------------------------
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "150"))
PARALLEL_BATCHES = max(1, int(os.getenv("PARALLEL_BATCHES", "3")))
BATCH_SIZES = [BATCH_SIZE] + [x for x in (30, 5, 1) if x < BATCH_SIZE]   # ustup pri chybe
SBDB_WORKERS = 8
SBDB_PAUSE = 0.05            # s, proti HTTP 429
ROW_CAP = 1990               # ak dotaz vrati tolkoto riadkov, mohol byt orezany -> delit
BATCH_TIMEOUT = 180
CONE_LIMIT = 240             # s: strop na jeden cone_batch vratane rozdelovania (zvysok = FAILED)
OUTER_FUTURE_TIMEOUT = CONE_LIMIT + 120
CHECKPOINT_EVERY = int(os.getenv("CHECKPOINT_EVERY", "15000"))
GIT_CHECKPOINT = os.getenv("GIT_CHECKPOINT", "0") == "1"      # v Actions = 1 (priebezny commit+push)
MAX_PARTS_BEFORE_COMPACT = 40
PARTS_DIR = BASE_DIR / ".cache_parts"
FAILED_CSV = BASE_DIR / ".verification_failed.csv"
FAILED_HEADER = ["cache_key", "reason", "attempts", "last_utc"]

SBDB_POOL = ThreadPoolExecutor(max_workers=SBDB_WORKERS)
TAP_POOL = ThreadPoolExecutor(max_workers=4 * PARALLEL_BATCHES)
OUTER_POOL = ThreadPoolExecutor(max_workers=PARALLEL_BATCHES)

VIZIER_URLS = ["https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"]
TOI_URLS = ["https://exoplanetarchive.ipac.caltech.edu/TAP/sync"]
SOFT_CHECKS = os.getenv("SOFT_CHECKS", "1") == "1"      # VSX + TOI (ich vypadok neblokuje)
SOFT_STATE = {"vsx": True, "toi": True}                   # po 3 neuspechoch za sebou sa vypne
SOFT_FAILS = {"vsx": 0, "toi": 0}
TRANSIENT_OTYPES = {"SN", "SN*", "SN?", "No*", "No?", "CV*", "CV?", "DN*", "NL*", "AM*", "Nv*"}

OUTPUT_NAME_RE = re.compile(
    r"^(MASTER_|REJECTED_|PENDING_|SUMMARY_|RECLASSIFICATION_|INPUT_INVENTORY|\.)", re.I
)
EXTRA_EXCLUDE = re.compile(os.getenv("INPUT_EXCLUDE", r"(?!)"))     # defaultne nic navyse

RA_ALIASES = ("ra_deg", "ra", "raj2000", "ra_icrs", "ra_j2000", "meanra", "radeg",
              "ra_degree", "_raj2000", "ra_gaia", "ra_x")
DEC_ALIASES = ("dec_deg", "dec", "dej2000", "dec_icrs", "dec_j2000", "meandec", "decdeg",
               "dec_degree", "_dej2000", "dec_gaia", "dec_x")
ID_ALIASES = ("object_id", "objectid", "oid", "tic_id", "tic", "source_id", "gaia_source_id",
              "gaia_id", "id", "designation", "name")
CAT_ALIASES = ("category", "finkclass", "fink_class", "classification", "class", "type")
SSO_COLS = ("speed_arcsec_hr", "eccentricity", "inclination_deg", "denomination")
CACHE_HEADER = ["cache_key", "state", "reason", "sky_clean", "checked_utc"]


def is_sso(category, source_file="", mission=""):
    c = str(category).upper()
    f = str(source_file).upper()
    return (
        (f.startswith("SSO_") and "QSO" not in f)      # SSO_QSO_* je zmiesany subor
        or str(mission).upper().endswith("_SSO")
        or any(t in c for t in SSO_TOKENS)
    )


def is_extragal(category):
    c = str(category).upper()
    return any(t in c for t in EXTRAGAL_TOKENS)


def is_transient(category):
    c = str(category).upper()
    tokens = set(c.split("_"))
    return (any(t in c for t in ("SUPERNOVA", "TRANSIENT", "KILONOVA"))
            or bool(tokens & {"SN", "NOVA", "TDE", "FLARE", "OUTBURST"}))


def truthy(x):
    return str(x).strip().lower() in ("true", "1", "t", "yes")


def make_display_id(oid, mission="", source_file=""):
    """Citatelne ID pre grafy/zebricek: Gaia DR3 source_id, TIC, oznacenie asteroidu ..."""
    o = str(oid).strip()
    if o.startswith("GaiaSSO_UNNUM_"):
        return o.replace("GaiaSSO_UNNUM_", "")
    if o.startswith("GaiaSSO_"):
        return o.replace("GaiaSSO_", "")
    tag = (str(mission) + " " + str(source_file)).upper()
    if o.isdigit() and "GAIA" in tag:
        return f"Gaia DR3 {o}"
    if o.isdigit() and ("TESS" in tag or "TIC" in tag):
        return f"TIC {o}"
    m = re.fullmatch(r"TIC[_\s]?(\d+)", o, re.I)
    return f"TIC {m.group(1)}" if m else o


# ----------------------------------------------------------------------
# Davkove kuzelove dotazy (OR CONTAINS) + klientske priradenie zhod
# ----------------------------------------------------------------------
EMPTY = pd.DataFrame()


def _or_clauses(items, ra_col, dec_col):
    return " OR ".join(
        f"1=CONTAINS(POINT('ICRS', {ra_col}, {dec_col}), "
        f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad / 3600.0:.8f}))"
        for _, ra, dec, rad in items
    )


def _store_matches(chunk, df, ra_col, dec_col, results):
    for c in chunk:
        results[c[0]] = EMPTY
    if df is None or len(df) == 0 or ra_col not in df.columns or dec_col not in df.columns:
        return
    rr = pd.to_numeric(df[ra_col], errors="coerce")
    dd = pd.to_numeric(df[dec_col], errors="coerce")
    ok = (rr.notna() & dd.notna() & (dd.abs() <= 90)).values
    df = df[ok].reset_index(drop=True)
    if len(df) == 0:
        return
    rr, dd = rr[ok].values, dd[ok].values
    osc = SkyCoord(np.array([c[1] for c in chunk]) * u.deg, np.array([c[2] for c in chunk]) * u.deg)
    rads = np.array([c[3] for c in chunk], dtype=float)
    hsc = SkyCoord(rr * u.deg, dd * u.deg)
    io, ih, sep, _ = hsc.search_around_sky(osc, rads.max() * u.arcsec)
    sep_as = sep.arcsec
    good = sep_as <= rads[io]
    groups = {}
    for o, h, sp in zip(io[good], ih[good], sep_as[good]):
        groups.setdefault(int(o), []).append((int(h), float(sp)))
    for o, lst in groups.items():
        sub = df.iloc[[x[0] for x in lst]].copy()
        sub["sep_as"] = [x[1] for x in lst]
        results[chunk[o][0]] = sub.sort_values("sep_as").reset_index(drop=True)


def cone_batch(items, build_query, urls, ra_col, dec_col, timeout=None):
    """items: [(key, ra, dec, rad_arcsec)] -> (results: key->DataFrame, failed: set(key)).
    Pri chybe/timeoute/orezani sa davka rekurzivne rozdeli (150 -> 30 -> 5 -> 1)."""
    results, failed = {}, set()
    t_end = time.time() + CONE_LIMIT

    def solve(chunk):
        if time.time() > t_end:               # casovy strop: zvysok sa oznaci ako zlyhany, beh sa neblokuje
            failed.update(c[0] for c in chunk)
            return
        df = tap_csv(urls, build_query(_or_clauses(chunk, ra_col, dec_col)))
        truncated = df is not None and len(df) >= ROW_CAP
        if (df is None or truncated) and len(chunk) > 1:
            nxt = max([x for x in BATCH_SIZES if x < len(chunk)] or [1])
            for i in range(0, len(chunk), nxt):
                solve(chunk[i:i + nxt])
            return
        if df is None:
            failed.update(c[0] for c in chunk)
            return
        _store_matches(chunk, df, ra_col, dec_col, results)

    for i in range(0, len(items), max(BATCH_SIZES[0], 1)):
        solve(items[i:i + BATCH_SIZES[0]])
    return results, failed


def q_simbad(cl):
    return f"SELECT main_id, otype, ra, dec FROM basic WHERE {cl}"


def q_gaia(cl):
    return ("SELECT source_id, ra, dec, phot_g_mean_mag, phot_variable_flag, "
            "in_qso_candidates, in_galaxy_candidates FROM gaiadr3.gaia_source WHERE " + cl)


def q_vsx(cl):
    return f'SELECT Name, Type, RAJ2000, DEJ2000 FROM "B/vsx/vsx" WHERE {cl}'


def q_toi(cl):
    return f"SELECT toi, tid, ra, dec FROM toi WHERE {cl}"


# ----------------------------------------------------------------------
# Overovanie
# ----------------------------------------------------------------------
def verify_sso(obj_id):
    name = re.sub(r"^GaiaSSO(_UNNUM)?_", "", str(obj_id)).strip()
    if not name or name.upper().startswith("ZTF"):
        # ZTF alerty nemaju oznacenie ani cas pozorovania v CSV -> nemozno znovu overit
        return "NEW", "SSO_ZTF_NOT_RECHECKED", "N/A"
    try:
        rs = http_request("GET", SBDB_URL, params={"sstr": name})
    except requests.RequestException:
        return "FAILED", "SBDB_UNREACHABLE", "N/A"
    finally:
        time.sleep(SBDB_PAUSE)
    if rs.status_code in (200, 300):
        return "KNOWN", f"KNOWN_SBDB:{name}", "N/A"
    if rs.status_code == 404:
        return "NEW", "VERIFIED_NEW_SSO", "N/A"
    return "FAILED", f"SBDB_HTTP_{rs.status_code}", "N/A"


def _safe_cone(fut, items):
    """Vysledok cone_batch s casovym limitom; pri timeoute/chybe su vsetky objekty davky FAILED."""
    try:
        return fut.result(timeout=CONE_LIMIT + 60)
    except (FuturesTimeout, TimeoutError):
        log("[TAP davka prekrocila casovy limit - oznacujem ako zlyhanu]")
    except Exception as e:
        log(f"[TAP davka zlyhala: {e}]")
    return {}, {c[0] for c in items}


def _soft_update(kind, items, failed):
    """Po 3 uplne neuspesnych davkach za sebou sa dana mekka kontrola v tomto behu vypne."""
    if items and len(failed) >= len(items):
        SOFT_FAILS[kind] += 1
        if SOFT_FAILS[kind] >= 3 and SOFT_STATE[kind]:
            SOFT_STATE[kind] = False
            log(f"!!! mekka kontrola {kind.upper()} opakovane zlyhava - vypinam ju pre zvysok behu")
    elif items:
        SOFT_FAILS[kind] = 0


def verify_batch(recs):
    """Overi davku zaznamov. Vrati zoznam (stav, dovod, cistota_oblohy); stav: NEW | KNOWN | FAILED."""
    n = len(recs)
    out = [None] * n
    cats = [str(r["category"]).upper() for r in recs]
    sso = [is_sso(cats[i], recs[i].get("source_file", ""), recs[i].get("source_mission", ""))
           for i in range(n)]

    # SSO: paralelne cez SBDB (8 vlakien)
    sso_futs = {i: SBDB_POOL.submit(verify_sso, str(recs[i]["object_id"])) for i in range(n) if sso[i]}

    fixed = [i for i in range(n) if not sso[i]]
    sim_res = gaia_res = vsx_res = toi_res = {}
    sim_fail = gaia_fail = vsx_fail = toi_fail = set()
    var_idx, toi_idx = [], []
    if fixed:
        pos = lambda i: (float(recs[i]["ra_deg"]), float(recs[i]["dec_deg"]))
        sim_items = [(i, *pos(i), SIMBAD_RADIUS_EXTRAGAL if is_extragal(cats[i]) else SIMBAD_RADIUS_STELLAR)
                     for i in fixed]
        gaia_items = [(i, *pos(i), 6.0) for i in fixed]
        if SOFT_CHECKS:
            if SOFT_STATE["vsx"]:
                var_idx = [i for i in fixed if (set(cats[i].split("_")) & VAR_TOKENS) and not is_transient(cats[i])]
            if SOFT_STATE["toi"]:
                toi_idx = [i for i in fixed if ("TRANSIT" in cats[i] or "EXOPLANET" in cats[i])
                           and not is_transient(cats[i])]
        vsx_items = [(i, *pos(i), 5.0) for i in var_idx]
        toi_items = [(i, *pos(i), 6.0) for i in toi_idx]

        f_sim = TAP_POOL.submit(cone_batch, sim_items, q_simbad, SIMBAD_URLS, "ra", "dec")
        f_gaia = TAP_POOL.submit(cone_batch, gaia_items, q_gaia, GAIA_URLS, "ra", "dec")
        f_vsx = TAP_POOL.submit(cone_batch, vsx_items, q_vsx, VIZIER_URLS, "RAJ2000", "DEJ2000") if vsx_items else None
        f_toi = TAP_POOL.submit(cone_batch, toi_items, q_toi, TOI_URLS, "ra", "dec") if toi_items else None
        sim_res, sim_fail = _safe_cone(f_sim, sim_items)
        gaia_res, gaia_fail = _safe_cone(f_gaia, gaia_items)
        if f_vsx:
            vsx_res, vsx_fail = _safe_cone(f_vsx, vsx_items)
            _soft_update("vsx", vsx_items, vsx_fail)
        if f_toi:
            toi_res, toi_fail = _safe_cone(f_toi, toi_items)
            _soft_update("toi", toi_items, toi_fail)

    var_set, toi_set = set(var_idx), set(toi_idx)
    for i in fixed:
        cat = cats[i]
        tokens = set(cat.split("_"))
        transient = is_transient(cat)

        if i in sim_fail:
            out[i] = ("FAILED", "SIMBAD_UNREACHABLE", "N/A")
            continue
        hits = sim_res.get(i, EMPTY)
        if len(hits):
            if transient:
                # hostitel (galaxia/hviezda) nie je znamy transient; pocita sa len transientny otype
                tr = hits[hits["otype"].astype(str).map(lambda o: o in TRANSIENT_OTYPES or o.startswith("SN"))]
                if len(tr):
                    out[i] = ("KNOWN", f"KNOWN_SIMBAD_TRANSIENT:{str(tr.iloc[0]['main_id']).strip()}"
                                       f"({str(tr.iloc[0]['otype']).strip()})", "N/A")
                    continue
            else:
                h = hits.iloc[0]
                out[i] = ("KNOWN", f"KNOWN_SIMBAD:{str(h['main_id']).strip()}({str(h['otype']).strip()})", "N/A")
                continue

        if i in gaia_fail:
            out[i] = ("FAILED", "GAIA_UNREACHABLE", "N/A")
            continue
        g = gaia_res.get(i, EMPTY)
        sky = "CLEAN_ISOLATED"
        if len(g):
            near = g[g["sep_as"] <= 2.0]
            n_far = int(len(g) - len(near))
            if len(near):
                top = near.iloc[0]
                if (tokens & VAR_TOKENS) and str(top.get("phot_variable_flag", "")).upper() == "VARIABLE":
                    out[i] = ("KNOWN", "KNOWN_GAIA_VARI", "N/A")
                    continue
                if any(t in cat for t in AGN_TOKENS) and not transient and truthy(top.get("in_qso_candidates", False)):
                    out[i] = ("KNOWN", "KNOWN_GAIA_QSO", "N/A")
                    continue
                if ("DROPOUT" in cat or "HIGH_Z" in cat) and top["sep_as"] <= 1.5:
                    out[i] = ("KNOWN", "GAIA_STAR_AT_POSITION", "N/A")
                    continue
            if n_far > 0:
                sky = f"NEIGHBOR_WARNING({n_far}_stars)"

        notes = []
        if i in var_set:
            if i in vsx_fail:
                notes.append("VSX_SKIPPED")
            else:
                v = vsx_res.get(i, EMPTY)
                if len(v):
                    nm = str(v.iloc[0]["Name"]) if "Name" in v.columns else str(v.iloc[0, 0])
                    out[i] = ("KNOWN", f"KNOWN_VSX:{nm.strip()}", "N/A")
                    continue
                notes.append("VSX_OK")
        if i in toi_set:
            if i in toi_fail:
                notes.append("TOI_SKIPPED")
            else:
                t = toi_res.get(i, EMPTY)
                if len(t):
                    out[i] = ("KNOWN", f"KNOWN_TOI-{t.iloc[0]['toi']}" if "toi" in t.columns else "KNOWN_TOI", "N/A")
                    continue
                notes.append("TOI_OK")
        out[i] = ("NEW", "VERIFIED_NEW_UNCATALOGED" + (f"[{','.join(notes)}]" if notes else ""), sky)

    # kazdy SBDB pozadavok ma strop 40 s; cakanie zahrna aj front vlakien (8 workerov)
    t_end = time.time() + FUTURE_TIMEOUT + 2.0 * len(sso_futs)
    for i, f in sso_futs.items():
        try:
            out[i] = f.result(timeout=max(0.1, t_end - time.time()))
        except (FuturesTimeout, TimeoutError):
            out[i] = ("FAILED", "SBDB_TIMEOUT", "N/A")
        except Exception:
            out[i] = ("FAILED", "SBDB_ERROR", "N/A")
    return out


# ----------------------------------------------------------------------
# Cache (casti po checkpointoch) + zoznam zlyhani + priebezny git checkpoint
# ----------------------------------------------------------------------
_PART = {"path": None, "rows": 0, "n": 0}


def _read_cache_df(path):
    try:
        df = pd.read_csv(path, dtype=str).fillna("")
    except Exception:
        return None
    return df if set(CACHE_HEADER) <= set(df.columns) else None


def load_cache():
    """Nacita hlavny subor aj vsetky casti (.cache_parts/part_*.csv); neskorsie riadky prepisu skorsie."""
    files = []
    if CACHE_CSV.exists():
        files.append(CACHE_CSV)
    if PARTS_DIR.exists():
        files += sorted(PARTS_DIR.glob("part_*.csv"))
    cutoff = datetime.now(timezone.utc) - timedelta(days=CACHE_TTL_DAYS)
    out = {}
    for f in files:
        df = _read_cache_df(f)
        if df is None:
            if f == CACHE_CSV:
                f.unlink(missing_ok=True)       # stary/poskodeny format -> zacat nanovo
            continue
        for r in df.to_dict("records"):
            try:
                ts = datetime.fromisoformat(r["checked_utc"])
            except ValueError:
                continue
            if ts >= cutoff and r["state"] in ("NEW", "KNOWN"):
                out[r["cache_key"]] = r
            else:
                out.pop(r["cache_key"], None)
    return out


def append_cache(entries):
    """Priebezne pripisanie do aktualnej casti (maly subor vhodny pre git commit)."""
    if not entries:
        return
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    if _PART["path"] is None:
        _PART["n"] += 1
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        _PART["path"] = PARTS_DIR / f"part_{stamp}_{_PART['n']:03d}.csv"
        _PART["rows"] = 0
    new_file = not _PART["path"].exists()
    pd.DataFrame(entries, columns=CACHE_HEADER).to_csv(_PART["path"], mode="a", header=new_file, index=False)
    _PART["rows"] += len(entries)


def rotate_part():
    _PART["path"], _PART["rows"] = None, 0


def compact_cache_if_needed(cache):
    """Ked je casti prilis vela, zlucia sa do hlavneho suboru (inak by repo rastlo zbytocne)."""
    parts = sorted(PARTS_DIR.glob("part_*.csv")) if PARTS_DIR.exists() else []
    if len(parts) <= MAX_PARTS_BEFORE_COMPACT or not cache:
        return
    tmp = CACHE_CSV.with_suffix(".tmp")
    pd.DataFrame(list(cache.values()), columns=CACHE_HEADER).to_csv(tmp, index=False)
    tmp.replace(CACHE_CSV)
    for f in parts:
        f.unlink(missing_ok=True)
    rotate_part()
    log(f"Cache zhutena: {len(cache)} zaznamov, {len(parts)} casti zlucenych")


def load_failed():
    if not FAILED_CSV.exists():
        return {}
    try:
        df = pd.read_csv(FAILED_CSV, dtype=str).fillna("")
        if not set(FAILED_HEADER) <= set(df.columns):
            return {}
        return {r["cache_key"]: {"reason": r["reason"], "attempts": int(r["attempts"] or 0),
                                 "last_utc": r["last_utc"]} for r in df.to_dict("records")}
    except Exception:
        return {}


def save_failed(failed):
    if not failed:
        FAILED_CSV.unlink(missing_ok=True)
        return
    rows = [{"cache_key": k, **v} for k, v in failed.items()]
    tmp = FAILED_CSV.with_suffix(".tmp")
    pd.DataFrame(rows, columns=FAILED_HEADER).to_csv(tmp, index=False)
    tmp.replace(FAILED_CSV)


def _git(*args, timeout=180):
    return subprocess.run(["git", *args], capture_output=True, text=True, timeout=timeout)


def git_checkpoint(message):
    """git add + commit + pull --rebase + push (s opakovanim). Chyba nikdy neukonci beh."""
    if not GIT_CHECKPOINT:
        return
    try:
        for path in (PARTS_DIR, FAILED_CSV):
            if path.exists() or path == PARTS_DIR:
                _git("add", "-A", "--", str(path))
        if _git("diff", "--staged", "--quiet").returncode == 0:
            return
        c = _git("commit", "-q", "-m", message)
        if c.returncode != 0:
            log(f"[git commit zlyhal: {c.stderr.strip()[:150]}]")
            return
        branch = os.getenv("GITHUB_REF_NAME", "main")
        for attempt in range(1, 5):
            r1 = _git("pull", "--rebase", "--autostash", "origin", branch)
            if r1.returncode == 0:
                r2 = _git("push", "origin", f"HEAD:{branch}")
                if r2.returncode == 0:
                    log(f"[checkpoint pushnuty: {message}]")
                    return
            time.sleep(5 * attempt)
        log("[checkpoint push zlyhal po 4 pokusoch - pokracujem, ulozi ho zaverecny krok]")
    except Exception as e:
        log(f"[git checkpoint chyba: {e}]")


def checkpoint(failed_state, label):
    save_failed(failed_state)
    git_checkpoint(f"Neural Ranker checkpoint {label} [skip ci]")
    rotate_part()


# ----------------------------------------------------------------------
# Nacitanie VSETKYCH vstupov (aj KNOWN, SIMBAD_MATCH, RAW, TEST ...)
# ----------------------------------------------------------------------
def _pick(cols_lower, aliases):
    for a in aliases:
        if a in cols_lower:
            return cols_lower[a]
    return None


def infer_label(rel):
    r = "/" + rel.upper().replace("\\", "/")
    name = r.rsplit("/", 1)[-1]
    if "/KNOWN/" in r:
        return "KNOWN"
    if "NO_SIMBAD" in r:
        return "NO_SIMBAD"
    if "SIMBAD_MATCH" in r:
        return "SIMBAD_MATCH"
    if name.startswith("TEST_"):
        return "TEST"
    if name.startswith("RAW_"):
        return "RAW"
    return "UNLABELED"


def infer_category_from_name(stem):
    s = stem.upper()
    if "QSO" in s:
        return "AGN_OR_QUASAR_CANDIDATE"
    if "SSO" in s:
        return "ZTF_MOVING_OBJECT_CANDIDATE"
    if "FINK" in s or "ZTF" in s:
        return "ZTF_TRANSIENT_CANDIDATE"
    if "TESS" in s or "TLS" in s:
        return "TRANSIT_OR_EB"
    if "GAIA" in s:
        return "GAIA_ANOMALY"
    if "JWST" in s:
        return "ULTRA_HIGH_Z_OR_DUSTY_AGN"
    return "UNKNOWN"


def parse_coords(ra_s, dec_s):
    ra = pd.to_numeric(ra_s, errors="coerce")
    dec = pd.to_numeric(dec_s, errors="coerce")
    if ra.notna().mean() < 0.5:                  # mozno sexagezimalne (hh:mm:ss)
        try:
            sc = SkyCoord(ra_s.astype(str).values, dec_s.astype(str).values, unit=(u.hourangle, u.deg))
            ra = pd.Series(sc.ra.deg, index=ra_s.index)
            dec = pd.Series(sc.dec.deg, index=ra_s.index)
        except Exception:
            pass
    return ra, dec


def read_inputs():
    frames, inventory = [], []
    for csv_path in sorted(BASE_DIR.rglob("*.csv")):
        rel = csv_path.relative_to(BASE_DIR).as_posix()
        if any(part.startswith(".") for part in csv_path.relative_to(BASE_DIR).parts):
            continue                       # skryte subory/priecinky (.cache_parts, cache ...) nie su vstup
        if PLOTS_DIR.name in csv_path.parts or OUTPUT_NAME_RE.match(csv_path.name) \
                or EXTRA_EXCLUDE.search(rel):
            continue
        inv = {"file": rel, "label": infer_label(rel), "rows": 0, "valid_rows": 0,
               "ra_col": "", "dec_col": "", "id_col": "", "cat_col": "", "status": ""}
        try:
            head = pd.read_csv(csv_path, nrows=0).columns
            low = {c.lower().strip(): c for c in head}
            id_col = _pick(low, ID_ALIASES)
            # ID citame ako text (Gaia source_id ma 19 cifier, float by ho znicil)
            df = pd.read_csv(csv_path, on_bad_lines="skip", low_memory=False,
                             dtype={id_col: str} if id_col else None)
        except Exception as e:
            inv["status"] = f"READ_ERROR:{str(e)[:60]}"
            inventory.append(inv)
            continue
        inv["rows"] = len(df)
        if len(df) == 0:
            inv["status"] = "EMPTY"
            inventory.append(inv)
            continue
        ra_col, dec_col = _pick(low, RA_ALIASES), _pick(low, DEC_ALIASES)
        cat_col = _pick(low, CAT_ALIASES)
        inv.update(ra_col=ra_col or "", dec_col=dec_col or "", id_col=id_col or "", cat_col=cat_col or "")
        if not ra_col or not dec_col:
            inv["status"] = "NO_COORDINATES"
            inventory.append(inv)
            continue

        out = df.copy()
        out["ra_deg"], out["dec_deg"] = parse_coords(df[ra_col], df[dec_col])
        out = out.dropna(subset=["ra_deg", "dec_deg"])
        out = out[(out["dec_deg"].abs() <= 90) & out["ra_deg"].between(-0.001, 360.001)]
        if len(out) == 0:
            inv["status"] = "NO_VALID_COORDINATES"
            inventory.append(inv)
            continue

        if id_col:
            out["object_id"] = df.loc[out.index, id_col].astype(str).str.strip()
        else:
            out["object_id"] = [f"POS_{r:.5f}_{d:+.5f}" for r, d in zip(out["ra_deg"], out["dec_deg"])]
        fallback = infer_category_from_name(csv_path.stem)
        if cat_col:
            cat = df.loc[out.index, cat_col].astype(str).str.upper().str.strip().str.replace(r"\s+", "_", regex=True)
            cat = cat.where(~cat.isin(["", "NAN", "NONE"]), fallback)
        else:
            cat = pd.Series(fallback, index=out.index)
        sso_cols = [c for c in SSO_COLS if c in low]
        if sso_cols:      # radky s dynamikou drahy/rychlostou su pohybliive objekty
            hint = df.loc[out.index, [low[c] for c in sso_cols]].notna().any(axis=1)
            cat = cat.where(~(hint & ~cat.apply(is_sso)), "ZTF_MOVING_OBJECT_CANDIDATE")
        out["category"] = cat
        if "source_mission" not in out.columns:
            out["source_mission"] = csv_path.stem.split("_")[0]
        if "metrics" not in out.columns:
            out["metrics"] = ""
        out["metrics"] = out["metrics"].fillna("").astype(str)
        out["source_file"] = csv_path.name
        out["source_location"] = rel
        out["original_label"] = inv["label"]
        out = out[~out["category"].isin(EXCLUDED_CATEGORIES)]
        # pamat: ponechat len stlpce potrebne pre overenie a priznaky
        keep = ["ra_deg", "dec_deg", "object_id", "category", "source_mission", "metrics",
                "source_file", "source_location", "original_label", "timestamp_utc"]
        keep += [c for c in NUM_COLS + list(SSO_COLS) if c in out.columns and c not in keep]
        out = out[[c for c in dict.fromkeys(keep) if c in out.columns]]     # bez duplicit stlpcov
        inv["valid_rows"] = len(out)
        inv["status"] = "OK"
        inventory.append(inv)
        frames.append(out)

    if inventory:
        pd.DataFrame(inventory).to_csv(INVENTORY_CSV, index=False)
        bad = [i for i in inventory if i["status"] != "OK"]
        log(f"Inventar: {len(inventory)} CSV suborov, {len(inventory) - len(bad)} nacitanych, "
            f"{len(bad)} preskocenych (pozri {INVENTORY_CSV.name})")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _join(a, b):
    return ";".join(sorted(set(str(a).split(";")) | set(str(b).split(";"))))


def dedupe(df):
    """ID duplikaty (aj medzi suborami/priecinkami) + polohove (2") pre nepohybliive objekty.
    Zachova zoznam vsetkych suborov a povodnych oznaceni, v ktorych sa objekt vyskytol."""
    df = df.copy()
    df["is_sso"] = [is_sso(c, f, m) for c, f, m in
                    zip(df["category"], df["source_file"], df["source_mission"])]
    df["_key"] = np.where(
        df["is_sso"], df["object_id"],
        df["object_id"] + "|" + df["ra_deg"].round(3).astype(str) + "|" + df["dec_deg"].round(3).astype(str),
    )
    locs, labs = {}, {}
    for k, loc, lab in zip(df["_key"], df["source_location"], df["original_label"]):
        locs.setdefault(k, set()).add(loc)
        labs.setdefault(k, set()).add(lab)
    df = df.drop_duplicates("_key").reset_index(drop=True)
    df["source_locations"] = [";".join(sorted(locs[k])) for k in df["_key"]]
    df["original_labels"] = [";".join(sorted(labs[k])) for k in df["_key"]]
    df["also_flagged_as"] = ""

    sso = df[df["is_sso"]]
    fixed = df[~df["is_sso"]].copy()
    if len(fixed) > 1:
        fixed["_rank"] = fixed["category"].map(CATEGORY_PRIORITY).fillna(50)
        fixed = fixed.sort_values("_rank", kind="stable").reset_index(drop=True)
        sc = SkyCoord(fixed["ra_deg"].values * u.deg, fixed["dec_deg"].values * u.deg)
        i1, i2, _, _ = sc.search_around_sky(sc, 2.0 * u.arcsec)
        drop, also = set(), {}
        for a, b in zip(i1, i2):
            a, b = int(a), int(b)
            if a < b and b not in drop and a not in drop:
                drop.add(b)
                also.setdefault(a, set()).add(str(fixed.at[b, "category"]))
                fixed.at[a, "source_locations"] = _join(fixed.at[a, "source_locations"], fixed.at[b, "source_locations"])
                fixed.at[a, "original_labels"] = _join(fixed.at[a, "original_labels"], fixed.at[b, "original_labels"])
        for a, cats in also.items():
            fixed.at[a, "also_flagged_as"] = ";".join(sorted(cats - {str(fixed.at[a, "category"])}))
        fixed = fixed.drop(index=list(drop)).drop(columns=["_rank"]).reset_index(drop=True)
    return pd.concat([sso, fixed], ignore_index=True).drop(columns=["_key"])


def reclassify(original_labels, verdict):
    labs = set(str(original_labels).split(";"))
    said_known = bool(labs & {"KNOWN", "SIMBAD_MATCH"})
    said_new = "NO_SIMBAD" in labs
    if verdict == "NEW":
        if said_known and said_new:
            return "LABEL_CONFLICT_NOW_NEW"
        return "PROMOTED_TO_NEW" if said_known else "CONFIRMED_NEW"
    if verdict == "KNOWN":
        if said_known and said_new:
            return "LABEL_CONFLICT_NOW_KNOWN"
        return "DEMOTED_TO_KNOWN" if said_new else "CONFIRMED_KNOWN"
    return "PENDING"


def load_and_verify_all():
    empty = pd.DataFrame()
    combined = read_inputs()
    if len(combined) == 0:
        return empty, empty, empty, empty
    n_raw = len(combined)
    combined = dedupe(combined)
    log(f"Vstup: {n_raw} riadkov -> {len(combined)} unikatnych objektov po deduplikacii")

    # PRIORITNA FRONTA: najvzacnejsie kategorie sa overuju ako prve
    combined["_prio"] = combined["category"].map(CATEGORY_PRIORITY).fillna(50)
    combined = combined.sort_values("_prio", kind="stable").drop(columns=["_prio"]).reset_index(drop=True)
    n = len(combined)

    states = np.full(n, "PENDING", dtype=object)
    reasons = np.full(n, "", dtype=object)
    skies = np.full(n, "N/A", dtype=object)
    pend_reason = np.full(n, "", dtype=object)

    # --- NADVIAZANIE: cache (hlavny subor + casti) a zoznam predoslych zlyhani ---
    cache = load_cache()
    failed_state = load_failed()
    keys = [f"{o}_{r:.4f}_{d:.4f}" for o, r, d in zip(combined["object_id"], combined["ra_deg"], combined["dec_deg"])]
    todo_new, todo_retry = [], []
    for i, k in enumerate(keys):
        c = cache.get(k)
        if c:
            states[i], reasons[i], skies[i] = c["state"], c["reason"], c["sky_clean"]
            failed_state.pop(k, None)
        elif k in failed_state:
            todo_retry.append(i)          # v minulosti zlyhal/timeout -> az na koniec fronty
        else:
            todo_new.append(i)
    todo = todo_new + todo_retry
    log(f"Nadviazanie: {n - len(todo)} uz overenych (cache), {len(todo_new)} novych neoverenych, "
        f"{len(todo_retry)} s predoslou chybou (na konci fronty) | davky po {BATCH_SIZE}, "
        f"{PARALLEL_BATCHES} paralelne")

    t0 = time.time()
    deadline = t0 + BUDGET_MIN * 60.0
    state = {"aborted": False, "new_total": 0, "since_ckpt": 0, "ckpt_no": 0}
    now_iso = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")

    def process_queue(indices, label):
        """Prejde frontu po skupinach davok. Vrati indexy, ktore zlyhali (siet/timeout)."""
        failed_idx, bad_groups, done = [], 0, 0
        step = BATCH_SIZE * PARALLEL_BATCHES
        for s0 in range(0, len(indices), step):
            if state["aborted"] or time.time() > deadline:
                for i in indices[s0:]:
                    pend_reason[i] = "SERVICE_DOWN" if state["aborted"] else "BUDGET_EXHAUSTED"
                break
            group = indices[s0:s0 + step]
            chunks = [group[j:j + BATCH_SIZE] for j in range(0, len(group), BATCH_SIZE)]
            futs = [OUTER_POOL.submit(verify_batch, combined.loc[ch].to_dict("records")) for ch in chunks]
            entries, n_fail = [], 0
            for ch, fut in zip(chunks, futs):
                try:
                    res = fut.result(timeout=OUTER_FUTURE_TIMEOUT)
                except (FuturesTimeout, TimeoutError):
                    log("[davka prekrocila casovy limit - objekty idu na koniec fronty]")
                    res = [("FAILED", "BATCH_TIMEOUT", "N/A")] * len(ch)
                except Exception as e:      # neocakavana chyba v davke -> objekty ostanu PENDING
                    log(f"[davka zlyhala: {e}]")
                    res = [("FAILED", "BATCH_EXCEPTION", "N/A")] * len(ch)
                for i, (st, rs, sk) in zip(ch, res):
                    k = keys[i]
                    if st == "FAILED":
                        pend_reason[i] = rs
                        failed_idx.append(i)
                        n_fail += 1
                        prev = failed_state.get(k, {}).get("attempts", 0)
                        failed_state[k] = {"reason": rs, "attempts": prev + 1, "last_utc": now_iso()}
                    else:
                        states[i], reasons[i], skies[i] = st, rs, sk
                        entries.append({"cache_key": k, "state": st, "reason": rs,
                                        "sky_clean": sk, "checked_utc": now_iso()})
                        cache[k] = entries[-1]
                        failed_state.pop(k, None)
            append_cache(entries)               # priebezne na disk po kazdej skupine davok
            done += len(group)
            state["new_total"] += len(entries)
            state["since_ckpt"] += len(entries)
            el = time.time() - t0
            rate = state["new_total"] / el if el > 0 else 0.0
            eta = (len(indices) - done) / rate / 60.0 if rate > 0 else float("inf")
            log(f"[{label} {100.0 * done / max(len(indices), 1):5.1f}%] {done}/{len(indices)} | "
                f"{rate:.1f} obj/s | zostava ~{eta:.0f} min | zlyhane v skupine: {n_fail}")
            bad_groups = bad_groups + 1 if n_fail >= 0.9 * len(group) else 0
            if bad_groups >= 3:
                log("!!! 3 skupiny za sebou prakticky bez odpovede - sluzby su nedostupne, koncim overovanie")
                state["aborted"] = True
            if state["since_ckpt"] >= CHECKPOINT_EVERY:       # kazdych 15 000 novo overenych
                state["ckpt_no"] += 1
                checkpoint(failed_state, f"#{state['ckpt_no']} ({state['new_total']} overenych)")
                state["since_ckpt"] = 0
        return failed_idx

    failed = process_queue(todo, "fronta")
    for attempt in (1, 2):                      # opakovanie zlyhanych z tohto behu (cielom je PENDING = 0)
        if failed and not state["aborted"] and time.time() < deadline:
            log(f"Opakujem {len(failed)} zlyhanych objektov (pokus {attempt})")
            time.sleep(20)
            failed = process_queue(failed, f"retry{attempt}")
    save_failed(failed_state)
    compact_cache_if_needed(cache)

    # ZTF pohybliive objekty sa nedaju znovu overit -> povodne 'zname' sa necha (konzervativne)
    for i in np.where(reasons == "SSO_ZTF_NOT_RECHECKED")[0]:
        if set(str(combined.at[i, "original_labels"]).split(";")) & {"KNOWN", "SIMBAD_MATCH"}:
            states[i], reasons[i] = "KNOWN", "KEPT_ORIGINAL_KNOWN_NOT_RECHECKABLE"

    combined["verdict"] = states
    combined["verification_status"] = reasons
    combined["sky_cleanliness"] = skies
    combined["reclassification"] = [reclassify(l, s) if s in ("NEW", "KNOWN") else "PENDING"
                                    for l, s in zip(combined["original_labels"], states)]
    combined["pending_reason"] = pend_reason

    is_new, is_known = states == "NEW", states == "KNOWN"
    verified = combined[is_new].drop(columns=["verdict", "pending_reason"]).reset_index(drop=True)
    known_log = combined.loc[is_known, ["object_id", "category", "ra_deg", "dec_deg", "verification_status",
                                       "original_labels", "source_locations", "reclassification"]] \
        .rename(columns={"verification_status": "reject_reason"}).reset_index(drop=True)
    pending = combined[~(is_new | is_known)].reset_index(drop=True)
    report = combined[["object_id", "category", "ra_deg", "dec_deg", "original_labels", "source_locations",
                       "verdict", "verification_status", "reclassification"]] \
        .rename(columns={"verification_status": "reason"})
    report.loc[~(is_new | is_known), "reason"] = pend_reason[~(is_new | is_known)]

    log(f"=== OVERENIE: {len(verified)} NOVYCH | {len(known_log)} ZNAMYCH | "
        f"{len(pending)} NEOVERENYCH (PENDING) | cas {(time.time() - t0) / 60:.1f} min ===")
    return verified, known_log, pending, report


# ----------------------------------------------------------------------
# Priznaky
# ----------------------------------------------------------------------
NUM = r"(-?[0-9]+\.?[0-9]*)"
METRIC_PATTERNS = {
    "m_ruwe": rf"RUWE[=:\s]+{NUM}",
    "m_vt": rf"Vt[=:\s]+{NUM}",
    "m_depth": rf"(?:depth|hlbka)[=:\s]+{NUM}",
    "m_lspow": rf"(?:LSpow|power)[=:\s]+{NUM}",
    "m_period": rf"(?:\bP|period)[=:\s]+{NUM}",
    "m_rverr": rf"(?:rv_err|RV_err)[=:\s]+{NUM}",
    "m_drop": rf"(?:drop_or_red|color|W1-W2|z-W1)[=:\s]+{NUM}",
    "m_ecc": rf"\be[=:\s]+{NUM}",
    "m_ndet": rf"ndet[=:\s]+{NUM}",
    "m_speed": rf"speed[=:\s]+{NUM}",
}
PAIRS = [("ruwe", "m_ruwe"), ("vt_km_s", "m_vt"), ("depth_pct", "m_depth"),
         ("ls_power", "m_lspow"), ("period_days", "m_period"), ("eccentricity", "m_ecc"),
         ("speed_arcsec_hr", "m_speed"), ("color_index", "m_drop")]
NUM_COLS = ["mag", "mag_ab", "period_days", "depth_pct", "ls_power", "ruwe", "vt_km_s",
            "eccentricity", "inclination_deg", "color_index", "speed_arcsec_hr"]
LOG_COLS = ["ruwe", "vt_km_s", "ls_power", "period_days", "speed_arcsec_hr",
            "depth_pct", "m_rverr", "m_ndet"]


def build_features(df):
    """Ciselne priznaky BEZ polohy (RA/Dec by z 'neobvykleho miesta na oblohe' robili falosne anomalie)."""
    feats = pd.DataFrame(index=df.index)
    for col in NUM_COLS:
        feats[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan

    ms = df["metrics"].fillna("").astype(str)
    ext = {k: pd.to_numeric(ms.str.extract(p, expand=False), errors="coerce")
           for k, p in METRIC_PATTERNS.items()}
    for base, m in PAIRS:
        feats[base] = feats[base].fillna(ext[m])
    feats["m_rverr"] = ext["m_rverr"]
    feats["m_ndet"] = ext["m_ndet"]
    feats["mag"] = feats["mag"].fillna(feats["mag_ab"])
    feats = feats.drop(columns=["mag_ab"])

    for c in LOG_COLS:
        if c in feats:
            feats[c] = np.sign(feats[c]) * np.log1p(np.abs(feats[c]))

    cats = df["category"]
    for c in feats.columns:
        gm = feats.groupby(cats)[c].transform("median")
        feats[c] = feats[c].fillna(gm).fillna(feats[c].median()).fillna(0.0)

    keep = [c for c in feats.columns if feats[c].nunique() > 1]
    if not keep:
        feats = pd.DataFrame({"bias": np.zeros(len(df))}, index=df.index)
        return feats
    return feats[keep]


# ----------------------------------------------------------------------
# Beta-VAE
# ----------------------------------------------------------------------
class BetaVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 32), nn.LayerNorm(32), nn.SiLU(),
        )
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.LayerNorm(32), nn.SiLU(),
            nn.Linear(32, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, input_dim),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decoder(z), mu, logvar


def train_vae(X, seed, epochs=None, beta_max=0.05):
    torch.manual_seed(seed)
    n, d = X.shape
    bs = 64 if n < 5000 else (256 if n < 40000 else 1024)          # velke vstupy -> vacsie davky
    steps_per_epoch = int(np.ceil(n / bs))
    if epochs is None:
        epochs = int(np.clip(30000 / steps_per_epoch, 12, 150))     # strop ~30k krokov na model
    latent_dim = int(min(8, max(2, d)))
    model = BetaVAE(d, latent_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=min(bs, n), shuffle=True)
    warm = max(1, int(0.3 * epochs))

    model.train()
    for ep in range(epochs):
        beta = beta_max * min(1.0, ep / warm)      # KL warm-up
        for (xb,) in loader:
            opt.zero_grad()
            recon, mu, logvar = model(xb)
            rec = nn.functional.mse_loss(recon, xb)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            (rec + beta * kl).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(X)
        mu, _ = model.encode(xt)
        recon = model.decoder(mu)                    # deterministicky (z = mu)
        err = torch.mean((recon - xt) ** 2, dim=1).numpy()
    return err, mu.numpy()


def pct_rank(a):
    return pd.Series(a).rank(pct=True).values * 100.0


def group_pct(values, cats, min_size=5):
    """Percentil v ramci kategorie; male kategorie (<min_size) sa radia globalne."""
    s = pd.Series(np.asarray(values, dtype=float))
    c = pd.Series(np.asarray(cats))
    g = s.groupby(c).rank(pct=True)
    glob = s.rank(pct=True)
    size = c.map(c.value_counts())
    return np.where(size >= min_size, g, glob) * 100.0


def robust_z(values, cats, min_size=8):
    n, d = values.shape
    cats = np.asarray(cats)
    g_med = np.median(values, axis=0)
    g_mad = np.median(np.abs(values - g_med), axis=0) * 1.4826
    g_std = values.std(axis=0)
    floor = 0.1 * g_std + 1e-9
    z = np.zeros((n, d))
    for cat in np.unique(cats):
        idx = cats == cat
        if idx.sum() >= min_size:
            med = np.median(values[idx], axis=0)
            mad = np.median(np.abs(values[idx] - med), axis=0) * 1.4826
        else:
            med, mad = g_med, g_mad
        scale = np.maximum(np.where(mad < 1e-9, g_std, mad), floor)
        z[idx] = np.abs(values[idx] - med) / scale
    return np.clip(z, 0, 10)


def run_ranking(df):
    df = df.reset_index(drop=True)
    feats = build_features(df)
    X = np.clip(RobustScaler().fit_transform(feats.values), -10.0, 10.0).astype(np.float32)
    n, d = X.shape
    cats = df["category"].values

    if n >= 12 and d >= 2:
        errs, latent = [], None
        for seed in (42, 7, 123):
            e, mu = train_vae(X, seed)
            errs.append(pct_rank(e))
            if latent is None:
                latent = mu
        vae_score = np.mean(errs, axis=0)
        iso_lat = -IsolationForest(n_estimators=200, random_state=42).fit(latent).score_samples(latent)
        iso_x = -IsolationForest(n_estimators=200, random_state=42).fit(X).score_samples(X)
        iso_score = 0.5 * pct_rank(iso_lat) + 0.5 * pct_rank(iso_x)
    else:
        vae_score = pct_rank(np.linalg.norm(X, axis=1))
        iso_score = vae_score.copy()
        latent = X[:, : min(8, d)]
        if latent.shape[1] < 2:
            latent = np.hstack([latent, np.zeros((n, 2 - latent.shape[1]))])

    z = robust_z(feats.values, cats)
    top2 = np.sort(z, axis=1)[:, -2:].mean(axis=1) if d >= 2 else z[:, 0]
    driver = np.array(feats.columns)[z.argmax(axis=1)]

    comp = (0.35 * group_pct(vae_score, cats)
            + 0.30 * group_pct(iso_score, cats)
            + 0.35 * group_pct(top2, cats))

    sky = df["sky_cleanliness"].astype(str)
    clean_bonus = np.where(sky == "CLEAN_ISOLATED", 4.0, np.where(sky.str.startswith("NEIGHBOR"), -5.0, 0.0))
    visibility = np.where(df["dec_deg"] > OBS_DEC_MIN, 2.0, 0.0)
    single_det = np.where(df["metrics"].astype(str).str.contains(r"ndet=1(?![0-9])", regex=True), -8.0, 0.0)
    unchecked = np.where(df["verification_status"].astype(str).str.contains("NOT_RECHECKED"), -3.0, 0.0)

    df["neural_quality_score"] = np.clip(comp + clean_bonus + visibility + single_det + unchecked, 1.0, 99.9).round(2)
    df["anomaly_driver"] = driver
    df["category_rank"] = df["category"].map(CATEGORY_PRIORITY).fillna(50).astype(int)
    df["_pos"] = np.arange(n)

    out = df.sort_values(["category_rank", "neural_quality_score"], ascending=[True, False]).reset_index(drop=True)
    latent_sorted = latent[out["_pos"].values]       # zarovnane so zoradenym DataFrame
    out = out.drop(columns=["_pos"])
    out.insert(0, "global_rank", np.arange(1, len(out) + 1))
    out["ranked_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return out, latent_sorted


# ----------------------------------------------------------------------
# Grafy
# ----------------------------------------------------------------------
def safe_plot(fn):
    def wrapper(*a, **k):
        try:
            fn(*a, **k)
        except Exception as e:
            log(f"[graf {fn.__name__} zlyhal] {e}")
            plt.close("all")
    return wrapper


@safe_plot
def plot_sky(df):
    fig = plt.figure(figsize=(13, 6.5), dpi=300)
    ax = fig.add_subplot(111, projection="mollweide")
    ax.grid(True, color="#444444", linestyle="--", linewidth=0.6)
    ticks = list(range(-150, 151, 30))
    ax.set_xticklabels([f"{int(((-t) % 360) / 15)}h" for t in ticks], fontsize=8)

    top = df["category"].value_counts().head(12).index.tolist()
    cmap = plt.cm.tab20(np.linspace(0, 1, 20))
    for i, cat in enumerate(top):
        sub = df[df["category"] == cat]
        ra = np.where(sub["ra_deg"] > 180, sub["ra_deg"] - 360, sub["ra_deg"])
        ax.scatter(-np.radians(ra), np.radians(sub["dec_deg"]),
                   s=14 + 0.35 * sub["neural_quality_score"], alpha=0.85,
                   color=cmap[i], label=f"{cat} ({len(sub)})")
    rest = df[~df["category"].isin(top)]
    if len(rest):
        ra = np.where(rest["ra_deg"] > 180, rest["ra_deg"] - 360, rest["ra_deg"])
        ax.scatter(-np.radians(ra), np.radians(rest["dec_deg"]), s=12, alpha=0.6,
                   color="#888888", label=f"other ({len(rest)})")
    ax.set_title(f"All-Sky Distribution of Verified Uncataloged Candidates (N = {len(df)})", fontsize=13, fontweight="bold", pad=18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=3, fontsize=8)
    fig.savefig(PLOTS_DIR / "01_all_sky_mollweide.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


@safe_plot
def plot_latent(df, latent):
    if latent.shape[1] < 2 or len(df) < 3:
        return
    z2 = PCA(n_components=2).fit_transform(latent)
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    sc = ax.scatter(z2[:, 0], z2[:, 1], c=df["neural_quality_score"], cmap="plasma", s=35, alpha=0.85)
    plt.colorbar(sc, label="Neural Quality Score")
    best = df["neural_quality_score"].nlargest(10).index
    for rank, i in enumerate(best, 1):
        ax.annotate(f"#{rank}", (z2[i, 0], z2[i, 1]), fontsize=8, color="white",
                    xytext=(4, 4), textcoords="offset points")
    ax.set_title("Beta-VAE Latent Space (PCA) & Top 10 by Score", fontweight="bold")
    ax.set_xlabel("Latent PC1")
    ax.set_ylabel("Latent PC2")
    ax.grid(alpha=0.2)
    fig.savefig(PLOTS_DIR / "02_latent_space_pca.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


@safe_plot
def plot_categories(df):
    cs = (df.groupby("category")
          .agg(count=("object_id", "count"), mean_score=("neural_quality_score", "mean"),
               rank=("category_rank", "first"))
          .sort_values(["rank", "mean_score"], ascending=[True, False]))
    y = np.arange(len(cs))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, max(4.5, 0.4 * len(cs) + 2)), dpi=300, sharey=True)
    a1.barh(y, cs["count"], color="#00d4ff")
    a1.set_yticks(y)
    a1.set_yticklabels(cs.index, fontsize=9)
    a1.invert_yaxis()
    a1.set_xlabel("Verified new candidates")
    a1.set_title("Counts by category", fontweight="bold")
    a2.barh(y, cs["mean_score"], color="#ff9f1c")
    a2.set_xlim(0, 105)
    a2.set_xlabel("Mean neural quality score")
    a2.set_title("Detection quality", fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_category_quality_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


@safe_plot
def plot_missions(df):
    mc = df["source_mission"].astype(str).value_counts().head(10)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    bars = ax.bar(mc.index, mc.values, color="#2ec4b6")
    ax.set_ylabel("Number of verified candidates")
    ax.set_title("Multi-Mission Contribution", fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.2, f"{int(b.get_height())}",
                ha="center", va="bottom", fontsize=9)
    fig.savefig(PLOTS_DIR / "04_multi_mission_synergy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


@safe_plot
def plot_top(df):
    top = df.nsmallest(TOP_N, "global_rank")
    ids = top["display_id"] if "display_id" in top.columns else top["object_id"]
    labels = [f"#{r} {c[:28]} | {str(o)[:26]}" for r, c, o in zip(top["global_rank"], top["category"], ids)]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.32 * len(top) + 1.5)), dpi=300)
    ax.barh(np.arange(len(top)), top["neural_quality_score"], color="#e71d36")
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Neural Quality Score (0-100)")
    ax.set_title(f"Top {len(top)} Candidates by Neural Quality Score", fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_top_ranking.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Vystupy
# ----------------------------------------------------------------------
def write_summary(df, report, n_known, n_pending):
    lines = [
        "# Neural Ranker - suhrn",
        "",
        f"- Aktualizovane: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Overene nove kandidaty: **{len(df)}**",
        f"- Vyradene ako zname: {n_known}",
        f"- Neoverene (cakaju na dalsi beh): {n_pending}",
        "",
    ]
    if len(report):
        rc = report["reclassification"].value_counts()
        lines += ["## Prehodnotenie podla povodneho zaradenia", "",
                  "| zmena | pocet | vyznam |", "|---|---|---|"]
        meaning = {
            "CONFIRMED_NEW": "zaradene ako nove a overenie to potvrdilo",
            "CONFIRMED_KNOWN": "zaradene ako zname a overenie to potvrdilo",
            "PROMOTED_TO_NEW": "bolo v KNOWN/SIMBAD_MATCH, ale overenie nenaslo nic -> skontrolovat",
            "DEMOTED_TO_KNOWN": "bolo v NO_SIMBAD, ale existuje v katalogoch -> nie je objav",
            "LABEL_CONFLICT_NOW_NEW": "ten isty objekt bol v KNOWN aj NO_SIMBAD; teraz vychadza ako novy",
            "LABEL_CONFLICT_NOW_KNOWN": "ten isty objekt bol v KNOWN aj NO_SIMBAD; teraz vychadza ako znamy",
            "PENDING": "zatial neoverene",
        }
        for k, v in rc.items():
            lines.append(f"| {k} | {v} | {meaning.get(k, '')} |")
        lines.append("")
    lines += [
        f"## Top {TOP_N}",
        "",
        "| # | kategoria | skore | object_id | RA | Dec | overenie | povodne | hlavny priznak |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df.nsmallest(TOP_N, "global_rank").iterrows():
        lines.append(
            f"| {r['global_rank']} | {r['category']} | {r['neural_quality_score']} | {r.get('display_id', r['object_id'])} | "
            f"{r['ra_deg']:.4f} | {r['dec_deg']:.4f} | {r['verification_status']} | "
            f"{r.get('original_labels', '')} | {r['anomaly_driver']} |"
        )
    lines += ["", "Pozn.: 'overene nove' znamena len, ze objekt nie je v SIMBAD/Gaia/SBDB/VSX/TOI. "
                  "Nie je to potvrdenie objavu - treba overit v literature (a pri transientoch v TNS) "
                  "a pozorovanim."]
    text = "\n".join(lines) + "\n"
    SUMMARY_MD.write_text(text, encoding="utf-8")
    gh = os.getenv("GITHUB_STEP_SUMMARY")
    if gh:
        with open(gh, "a", encoding="utf-8") as f:
            f.write(text)


def main():
    t0 = time.time()
    df_verified, df_known, df_pending, df_report = load_and_verify_all()

    if len(df_report):
        df_report.to_csv(RECLASS_CSV, index=False)
    if len(df_known):
        df_known.to_csv(REJECTED_CSV, index=False)
    if len(df_pending):
        df_pending.to_csv(PENDING_CSV, index=False)
    elif PENDING_CSV.exists():
        PENDING_CSV.unlink()

    if len(df_verified) == 0:
        log("Zatial ziadne overene nove riadky.")
        return

    ranked, latent = run_ranking(df_verified)
    ranked["display_id"] = [make_display_id(o, m, f) for o, m, f in
                            zip(ranked["object_id"], ranked["source_mission"], ranked["source_file"])]
    priority = ["global_rank", "category", "neural_quality_score", "anomaly_driver", "sky_cleanliness",
                "verification_status", "reclassification", "original_labels", "source_locations",
                "also_flagged_as", "source_mission", "display_id", "object_id", "ra_deg", "dec_deg", "metrics",
                "source_file", "ranked_utc"]
    drop_cols = ("category_rank", "is_sso", "source_location", "original_label")
    other = [c for c in ranked.columns if c not in priority and c not in drop_cols]
    final = ranked[[c for c in priority if c in ranked.columns] + other]
    final.to_csv(MASTER_CSV, index=False)

    plt.style.use("dark_background")
    plot_sky(ranked)
    plot_latent(ranked, latent)
    plot_categories(ranked)
    plot_missions(ranked)
    plot_top(ranked)
    write_summary(ranked, df_report, len(df_known), len(df_pending))
    log(f"Hotovo za {time.time() - t0:.0f} s: {len(final)} overenych kandidatov -> {MASTER_CSV}")


if __name__ == "__main__":
    main()
