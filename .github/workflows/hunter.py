import concurrent.futures
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
import random
import re
import threading
import time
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

OUT_DIR = Path("OBJEVY")
DIR_NO_SIMBAD = OUT_DIR / "NO_SIMBAD"
DIR_SIMBAD_MATCH = OUT_DIR / "SIMBAD_MATCH"
for d in (OUT_DIR, DIR_NO_SIMBAD, DIR_SIMBAD_MATCH):
  d.mkdir(parents=True, exist_ok=True)

CSV_NO_SIMBAD = OUT_DIR / "NO_SIMBAD_ALL_9CAT.csv"
CSV_SIMBAD_MATCH = OUT_DIR / "SIMBAD_MATCH_ALL_9CAT.csv"
VISITED_TICS = OUT_DIR / "visited_tics.txt"
VISITED_FILES = OUT_DIR / "visited_gaia_files.txt"

LOCK = threading.Lock()
v_tics = (
    set(VISITED_TICS.read_text(encoding="utf-8").splitlines())
    if VISITED_TICS.exists()
    else set()
)
v_files = (
    set(VISITED_FILES.read_text(encoding="utf-8").splitlines())
    if VISITED_FILES.exists()
    else set()
)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})
SESSION.mount(
    "https://",
    HTTPAdapter(
        pool_connections=64,
        pool_maxsize=64,
        max_retries=Retry(total=1, backoff_factor=0.2),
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
STATS = {"no_simbad": 0, "simbad_match": 0, "checked": 0}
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
      STATS["no_simbad"] += 1
      print(
          f"[NO_SIMBAD    | {kat:<18}] {row['obj_id']:<22} |"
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
      STATS["simbad_match"] += 1


def check_simbad_vsx(ra, dec, radius_arcsec=18.0):
  deg_r = radius_arcsec / 3600.0
  sim_hit, sim_txt = False, ""
  try:
    q = (
        "SELECT TOP 3 main_id, otype FROM basic WHERE"
        f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
    )
    r = SESSION.get(
        "https://unistra.fr",
        params={
            "request": "doQuery",
            "lang": "adql",
            "format": "csv",
            "query": q,
        },
        timeout=6,
    )
    if r.status_code == 200:
      lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
      if len(lines) > 1:
        sim_hit = True
        sim_txt = lines[1].replace('"', "")
        if any(k in sim_txt.upper() for k in KNOWN_OTYPES):
          return "KNOWN", sim_txt
    else:
      return "SIMBAD_MATCH", "SIMBAD_HTTP_RETRY"
  except Exception:
    return "SIMBAD_MATCH", "SIMBAD_TIMEOUT_SAVED"

  try:
    vz = Vizier(row_limit=3)
    vz.TIMEOUT = 4
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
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
def analyze_tess_tic(row_info):
  tic, ra, dec, sek = row_info
  with LOCK:
    if tic in v_tics:
      return
    v_tics.add(tic)
    STATS["checked"] += 1
    with open(VISITED_TICS, "a", encoding="utf-8") as f:
      f.write(tic + "\n")
  try:
    sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS", sector=sek)
    if len(sr) == 0:
      return
    lc = sr[0].download().remove_nans().normalize()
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

    grp, det = check_simbad_vsx(ra, dec, 18.0)
    if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
      save_hit({
          "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "source": "DIRECT_MIT_TESS",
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
GAIA_CDN = "https://esa.int"
GAIA_COLS = [
    "source_id",
    "ra",
    "dec",
    "bp_rp",
    "parallax",
    "phot_g_mean_mag",
    "ruwe",
    "pmra",
    "pmdec",
    "radial_velocity_error",
]


def get_gaia_cdn_files():
  found = []
  try:
    r = SESSION.get(GAIA_CDN, timeout=12)
    if r.status_code == 200:
      dirs = re.findall(r'href="(\d+-\d+/)"', r.text)
      random.shuffle(dirs)
      for d in dirs[:12]:
        rd = SESSION.get(GAIA_CDN + d, timeout=10)
        if rd.status_code == 200:
          for fn in re.findall(r"GaiaSource_\d+-\d+\.csv\.gz", rd.text):
            found.append(d + fn)
  except Exception:
    pass
  return sorted(set(found))

  try:
    r = SESSION.get(GAIA_CDN, timeout=12)
    if r.status_code == 200:
      files = re.findall(r"GaiaSource_\d+-\d+\.csv\.gz", r.text)
      return sorted(set(files))
  except Exception:
    pass
  return []


def scan_gaia_direct_file(fname):
  with LOCK:
    if fname in v_files:
      return 0
    v_files.add(fname)
    with open(VISITED_FILES, "a", encoding="utf-8") as f:
      f.write(fname + "\n")
  try:
    resp = SESSION.get(GAIA_CDN + fname, timeout=20)
    if resp.status_code != 200:
      return 0
    df = pd.read_csv(
        BytesIO(resp.content),
        compression="gzip",
        comment="#",
        usecols=GAIA_COLS,
    )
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
    df = df[(df["parallax"] > 0.15) & (df["phot_g_mean_mag"] < 16.5)]
    if len(df) < 20:
      return 0
    with LOCK:
      STATS["checked"] += len(df)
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
              "source": "DIRECT_GAIA_CDN",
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
def scan_vera_rubin_fink():
  for typ in [
      "Unknown",
      "SN candidate",
      "Solar System candidate",
      "Microlensing candidate",
      "AGN candidate",
      "Early SN Ia candidate",
  ]:
    try:
      r = SESSION.post(
          "https://fink-portal.org",
          json={"class": typ, "n": 200},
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
                "source": "DIRECT_RUBIN_FINK",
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
t0 = time.time()
t_tess_end = t0 + 2.5 * 3600.0
t_total_end = t0 + 5.4 * 3600.0

print("=== FAZA 1: PRIAMY MIT TESS ARCHIV (24 VLAKIEN, 2.5h) ===", flush=True)
sektory = list(range(1, 86))
random.shuffle(sektory)
for sek in sektory:
  if time.time() >= t_tess_end:
    break
  try:
    csv_url = f"https://mit.edu{sek:03d}_v1.csv"
    resp = SESSION.get(csv_url, timeout=12)
    if resp.status_code != 200:
      continue
    df_t = pd.read_csv(StringIO(resp.text), comment="#")
    tic_col = [c for c in df_t.columns if "TIC" in c.upper()][0]
    ra_col = [c for c in df_t.columns if "RA" in c.upper()][0]
    dec_col = [c for c in df_t.columns if "DEC" in c.upper()][0]
    ulohy = [
        (str(r[tic_col]).strip(), float(r[ra_col]), float(r[dec_col]), int(sek))
        for _, r in df_t.iterrows()
        if str(r[tic_col]).strip() not in v_tics
    ]
    random.shuffle(ulohy)
    print(f"  [MIT TESS S{sek:03d}] Nacitanych {len(ulohy)} cielov...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
      list(ex.map(analyze_tess_tic, ulohy[:800]))
    print(
        f"  [STAV TESS] Preverenych: {STATS['checked']:,} | NO_SIMBAD:"
        f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
        flush=True,
    )
  except Exception:
    continue

print("=== FAZA 2: PRIAMY GAIA DR3 CDN ARCHIV + RUBIN/FINK (2.9h) ===", flush=True)
scan_vera_rubin_fink()
gaia_files = [f for f in get_gaia_cdn_files() if f not in v_files]
random.shuffle(gaia_files)
print(f"  [GAIA CDN] Najdenych {len(gaia_files)} priamych .csv.gz balikov!", flush=True)

for gf in gaia_files:
  if time.time() >= t_total_end:
    break
  n_stars = scan_gaia_direct_file(gf)
  if n_stars > 0:
    print(
        f"  [GAIA {gf}] +{n_stars:,} hviezd | Spolu preverenych:"
        f" {STATS['checked']:,} | NO_SIMBAD: {STATS['no_simbad']} |"
        f" SIMBAD_MATCH: {STATS['simbad_match']}",
        flush=True,
    )

print("=== BLOK DOKONCENY! VYSLEDKY ULOZENE V OBJEVY/ ===", flush=True)
