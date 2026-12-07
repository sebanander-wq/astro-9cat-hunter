import concurrent.futures
from datetime import datetime, timezone
from pathlib import Path
import random
import threading
import time
import warnings
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Observations
from astroquery.vizier import Vizier
import lightkurve as lk
import numpy as np
import pandas as pd
import requests
from transitleastsquares import transitleastsquares
import triceratops.triceratops as tr
from wotan import flatten

warnings.filterwarnings("ignore")
Observations.TIMEOUT = 15

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_TICS = OUT / "visited_tics_tls.txt"

LOCK = threading.Lock()
visited = (
    set(V_TICS.read_text(encoding="utf-8").splitlines())
    if V_TICS.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-TLS/2.0"})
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
    "PSR",
)
STATS = {"curves": 0, "no_simbad": 0, "simbad_match": 0}


def check_simbad_vsx(ra, dec):
  deg_r = 18.0 / 3600.0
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
        if any(k in sim_txt.upper() for k in KNOWN):
          return "KNOWN", sim_txt
    else:
      return "SIMBAD_MATCH", f"SIMBAD_HTTP_{r.status_code}"
  except Exception:
    return "SIMBAD_MATCH", "SIMBAD_RETRY"

  try:
    vz = Vizier(row_limit=3)
    vz.TIMEOUT = 5
    vres = vz.query_region(
        SkyCoord(ra=ra * u.deg, dec=dec * u.deg),
        radius=18.0 * u.arcsec,
        catalog=["B/vsx/vsx", "VII/294"],
    )
    if vres is not None and len(vres) > 0:
      return "KNOWN", "VSX_OR_TOI"
  except Exception:
    pass
  return ("NO_SIMBAD" if not sim_hit else "SIMBAD_MATCH"), (
      "100%_NEW" if not sim_hit else sim_txt
  )


def run_triceratops_vetting(tic_id, sector, time_arr, flux_arr, period, t0, depth):
  try:
    target = tr.target(ID=int(tic_id), sectors=np.array([int(sector)]))
    phase = ((time_arr - t0 + 0.5 * period) % period) - 0.5 * period
    mask = np.abs(phase) < 0.15 * period
    if np.sum(mask) < 30:
      return "FPP=N/A"
    target.calc_probs(
        time=phase[mask],
        flux_0=flux_arr[mask],
        flux_err_0=float(np.nanstd(flux_arr)),
        P_orb=float(period),
        parallel=False,
    )
    return f"FPP={float(target.FPP):.4f}|NFP={float(target.NFPP):.4f}"
  except Exception:
    return "FPP=SKIP"


def save_tess(row):
  with LOCK:
    df = pd.DataFrame([row])
    grp, kat = row["match_group"], row["category"]
    df.to_csv(
        OUT / f"TESS_{grp}_ALL.csv",
        mode="a",
        header=not (OUT / f"TESS_{grp}_ALL.csv").exists(),
        index=False,
    )
    df.to_csv(
        OUT / grp / f"TESS_{grp}_{kat}.csv",
        mode="a",
        header=not (OUT / grp / f"TESS_{grp}_{kat}.csv").exists(),
        index=False,
    )
    if grp == "NO_SIMBAD":
      STATS["no_simbad"] += 1
      print(
          f"  [TESS NO_SIMBAD | {kat:<18}] {row['obj_id']:<18} |"
          f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
          flush=True,
      )
    else:
      STATS["simbad_match"] += 1


def process_row(row):
  try:
    uri = str(row["dataURI"])
    tname = str(row["target_name"]).strip()
    with LOCK:
      if tname in visited:
        return
      visited.add(tname)
      STATS["curves"] += 1
      with open(V_TICS, "a", encoding="utf-8") as f:
        f.write(tname + "\n")

    lc = (
        lk.read(f"https://stsci.edu{uri}")
        .remove_nans()
        .normalize()
    )
    if len(lc) < 500:
      return
    t, y = np.asarray(lc.time.value, dtype=float), np.asarray(
        lc.flux.value, dtype=float
    )
    med, std = np.nanmedian(y), np.nanstd(y)
    if std < 0.0006 or std > 0.45:
      return

    ls = lc.to_periodogram(
        method="lombscargle", minimum_period=0.005, maximum_period=10.0
    )
    lper, lpow = float(ls.period_at_max_power.value), float(np.max(ls.power))
    lfap = float(ls.false_alarm_probability(lpow))

    flat_flux, _ = flatten(
        t, y, window_length=0.5, method="biweight", return_trend=True
    )
    mask = np.isfinite(t) & np.isfinite(flat_flux)
    model = transitleastsquares(t[mask], flat_flux[mask])
    res = model.power(
        period_min=0.6,
        period_max=12.0,
        oversampling_factor=2,
        show_progress_bar=False,
    )

    sde = float(res.SDE)
    per = float(res.period)
    depth = float(1.0 - res.depth)
    odd_even = float(res.odd_even_mismatch)

    kat, met = None, ""
    if sde > 8.5 and 0.0003 <= depth <= 0.035 and odd_even < 3.0:
      sek = getattr(lc, "sector", 1)
      fpp_txt = (
          run_triceratops_vetting(
              tname, sek, t[mask], flat_flux[mask], per, float(res.T0), depth
          )
          if tname.isdigit()
          else "FPP=N/A"
      )
      kat, met = (
          "CTOI_CANDIDATE",
          f"TLS_P={per:.4f}d|SDE={sde:.1f}|Depth={depth*100:.2f}%|{fpp_txt}",
      )
    elif sde > 10.0 and depth > 0.035:
      kat, met = (
          "EB_CANDIDATE",
          f"TLS_P={per:.4f}d|SDE={sde:.1f}|Depth={depth*100:.1f}%",
      )
    elif 0.005 <= lper <= 0.08 and lfap < 1e-12 and lpow > 0.15:
      kat, met = "NEUTRON_STAR", f"P={lper*24:.2f}h|Pow={lpow:.2f}"
    elif lfap < 1e-15 and lpow > 0.25:
      kat, met = "VARIABLE_CANDIDATE", f"P={lper:.4f}d|Pow={lpow:.2f}"
    elif np.max(y) - med > 6.5 * std and np.sum(y > med + 4.5 * std) >= 4:
      kat, met = "SUPERNOVA", f"Flare={(np.max(y)-med)/std:.1f}sigma"

    if kat:
      grp, det = check_simbad_vsx(float(lc.ra), float(lc.dec))
      if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
        save_tess({
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "GITHUB_TESS_TLS",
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


print("=== MOTOR 1: TESS WOTAN + TLS + TRICERATOPS (16 VLAKIEN) ===", flush=True)
t0 = time.time()
t_end = t0 + 5.2 * 3600.0
for step in range(5000):
  if time.time() >= t_end:
    break
  rng = random.Random(step * 4099 + int(time.time()))
  ra0, dec0 = rng.uniform(0, 360), rng.uniform(-78, 78)
  try:
    obs = Observations.query_criteria(
        coordinates=SkyCoord(ra=ra0 * u.deg, dec=dec0 * u.deg),
        radius=0.6 * u.deg,
        obs_collection="TESS",
        dataproduct_type="timeseries",
        calib_level=3,
    )
    if obs is not None and len(obs) > 0:
      prods = Observations.get_product_list(obs[:5])
      lc_prods = Observations.filter_products(
          prods, productSubGroupDescription="LC", extension="fits"
      )
      with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(process_row, [r for r in lc_prods[:32]]))
  except Exception:
    pass
  mins = int((time.time() - t0) // 60)
  print(
      f"[TESS {mins:>3}m] Kriviek: {STATS['curves']:,} | NO_SIMBAD:"
      f" {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}",
      flush=True,
  )
