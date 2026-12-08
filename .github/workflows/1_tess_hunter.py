from datetime import datetime, timezone
from pathlib import Path
import random
import time
import warnings
from astropy.coordinates import SkyCoord
from astropy.timeseries import BoxLeastSquares, LombScargle
import astropy.units as u
from astroquery.mast import Observations
from astroquery.vizier import Vizier
import lightkurve as lk
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_TESS = OUT / "visited_tess_tics.txt"

visited = (
    set(V_TESS.read_text(encoding="utf-8").splitlines())
    if V_TESS.exists()
    else set()
)
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-TESS-Verified/11.0"})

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
)
STATS = {"checked": 0, "no_simbad": 0, "simbad_match": 0}


def check_simbad_vsx(ra, dec, rad_arcsec=15.0):
  deg_r = rad_arcsec / 3600.0
  q = (
      "SELECT TOP 3 main_id, otype FROM basic WHERE"
      f" CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
  )
  sim_hit, sim_txt, verified = False, "", False

  for attempt in range(3):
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
        verified = True
        lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
        if len(lines) > 1:
          sim_hit = True
          sim_txt = lines[1].replace('"', "")
          if any(k in sim_txt.upper() for k in KNOWN):
            return "KNOWN", sim_txt
        break
      time.sleep(2.0 * (attempt + 1))
    except Exception:
      time.sleep(2.0 * (attempt + 1))

  if not verified:
    return "SKIP", "UNVERIFIED"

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


def save_tess(row):
  df = pd.DataFrame([row])
  grp, kat = row["match_group"], row["category"]
  all_file = OUT / f"TESS_{grp}_ALL.csv"
  cat_file = OUT / grp / f"TESS_{grp}_{kat}.csv"
  df.to_csv(all_file, mode="a", header=not all_file.exists(), index=False)
  df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)

  if grp == "NO_SIMBAD":
    STATS["no_simbad"] += 1
    print(
        f"  [TESS NO_SIMBAD    | {kat:<18}] {row['obj_id']:<16} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )
  else:
    STATS["simbad_match"] += 1
    print(
        f"  [TESS SIMBAD_MATCH | {kat:<18}] {row['obj_id']:<16} |"
        f" RA={row['ra']} DEC={row['dec']} | {row['metrics']}",
        flush=True,
    )


print("=== OVERENY LOVEC TESS (V11 | 5.5H BLOK) SPUSTENY ===", flush=True)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
  sector = rng.randint(1, 86)
  try:
    obs = Observations.query_criteria(
        obs_collection="TESS",
        dataproduct_type="timeseries",
        sequence_number=sector,
    )
    if len(obs) == 0:
      continue

    idxs = rng.sample(range(len(obs)), min(45, len(obs)))
    for i in idxs:
      if time.time() >= t_end:
        break
      tic = str(obs[i]["target_name"]).strip()
      if not tic.isdigit() or tic in visited:
        continue
      visited.add(tic)
      with open(V_TESS, "a", encoding="utf-8") as f:
        f.write(tic + "\n")

      try:
        sr = lk.search_lightcurve(
            f"TIC {tic}", mission="TESS", author="SPOC", sector=sector
        )
        if len(sr) == 0:
          continue
        lc = sr[0].download().remove_nans().remove_outliers(sigma=5.0).normalize()
        if len(lc.flux) < 350:
          continue

        STATS["checked"] += 1
        t_arr = np.asarray(lc.time.value, dtype=float)
        y_arr = np.asarray(lc.flux.value, dtype=float)
        baseline = float(np.max(t_arr) - np.min(t_arr))
        if baseline < 8.0:
          continue

        ra = float(obs[i]["s_ra"])
        dec = float(obs[i]["s_dec"])

        freq = np.linspace(0.11, 15.0, 2500)
        power = LombScargle(t_arr, y_arr).power(freq)
        max_p = float(np.max(power))
        best_per = float(1.0 / freq[np.argmax(power)])
        amp_pct = float(
            (np.percentile(y_arr, 98) - np.percentile(y_arr, 2)) * 100.0
        )
        is_artifact_per = (6.6 <= best_per <= 7.1) or (13.3 <= best_per <= 14.1)

        bls = BoxLeastSquares(t_arr, y_arr)
        periods = np.linspace(0.4, min(9.5, baseline / 2.2), 450)
        res_bls = bls.power(periods, 0.08)
        bls_p = np.asarray(res_bls.power, dtype=float)
        sde = float((np.max(bls_p) - np.mean(bls_p)) / (np.std(bls_p) + 1e-9))
        bls_per = float(res_bls.period[np.argmax(bls_p)])
        depth_ppm = float(res_bls.depth[np.argmax(bls_p)] * 1e6)
        n_transits = int(baseline / bls_per)

        kat, metrics = None, ""
        if sde >= 6.0 and n_transits >= 2 and 300 <= depth_ppm <= 180000:
          kat = "TRANSIT_OR_EB"
          metrics = (
              f"SDE={sde:.1f}|P={bls_per:.4f}d|Ntr={n_transits}|Depth={depth_ppm:.0f}ppm|Sec={sector}"
          )
        elif max_p >= 0.25 and amp_pct >= 0.20 and not is_artifact_per:
          kat = "PERIODIC_VAR"
          metrics = (
              f"LSpow={max_p:.2f}|P={best_per:.4f}d|Amp={amp_pct:.2f}%|Sec={sector}"
          )

        if kat:
          grp, det = check_simbad_vsx(ra, dec, rad_arcsec=15.0)
          if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
            save_tess({
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": "GITHUB_TESS_SPOC",
                "category": kat,
                "obj_id": f"TIC {tic}",
                "ra": round(ra, 6),
                "dec": round(dec, 6),
                "visible_sk": dec > -15.0,
                "metrics": metrics,
                "match_group": grp,
                "simbad_detail": det,
            })
          time.sleep(0.8)

      except Exception:
        pass

      if STATS["checked"] % 10 == 0 and STATS["checked"] > 0:
        mins = int((time.time() - t0) // 60)
        print(
            f"[TESS {mins:>3}m] Preverenych kriviek: {STATS['checked']} |"
            f" NO_SIMBAD: {STATS['no_simbad']} | SIMBAD_MATCH:"
            f" {STATS['simbad_match']}",
            flush=True,
        )

  except Exception:
    time.sleep(3)

print("=== BLOK TESS DOKONCENY - UKLADAM OBJEVY ===", flush=True)


