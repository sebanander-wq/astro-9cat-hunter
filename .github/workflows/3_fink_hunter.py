import time, random, warnings
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier

warnings.filterwarnings("ignore")

OUT = Path("OBJEVY")
(OUT / "NO_SIMBAD").mkdir(parents=True, exist_ok=True)
(OUT / "SIMBAD_MATCH").mkdir(parents=True, exist_ok=True)
V_FINK = OUT / "visited_fink_ids.txt"

visited = set(V_FINK.read_text(encoding="utf-8").splitlines()) if V_FINK.exists() else set()
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 AstroHunter-ZTF-Fink/9.0"})

ALERCE_URL = "https://" + "api.alerce.online/ztf/v1/objects/"
FINK_LATEST_URL = "https://" + "api.ztf.fink-portal.org/api/v1/latests"
FINK_SSOCAND_URL = "https://" + "api.ztf.fink-portal.org/api/v1/ssocand"
SIMBAD_TAP_URL = "https://" + "simbad.cds.unistra.fr/simbad/sim-tap/sync"

ALERCE_CLASSES = [
    ("SNIa", "SUPERNOVA_IA"),
    ("SNIbc", "SUPERNOVA_IBC"),
    ("SNII", "SUPERNOVA_II"),
    ("SLSN", "SUPERLUMINOUS_SN"),
    ("AGN", "AGN_CANDIDATE"),
    ("QSO", "QUASAR_LIVE"),
    ("Blazar", "BLAZAR_LIVE"),
    ("CV/Nova", "CV_NOVA"),
    ("Asteroid", "ASTEROID_COMET"),
]

KNOWN = ("TOI-", "KOI-", "PLANET", "EB*", "V*", "PULS", "ELLIP", "ROTV", "ECL", "SN", "AGN", "QSO", "BLLAC", "BLAZAR", "PSR", "NS*", "BH", "CV*")
STATS = {"alerts": 0, "no_simbad": 0, "simbad_match": 0}

def check_sn_span_days(oid):
    try:
        r = S.get(ALERCE_URL + oid + "/lightcurve", timeout=10)
        if r.status_code == 200:
            det = r.json().get("detections", [])
            if len(det) >= 4:
                mjds = [float(d["mjd"]) for d in det if "mjd" in d]
                if mjds:
                    return max(mjds) - min(mjds)
    except Exception:
        pass
    return 9999.0

def check_simbad_vsx(ra, dec, is_sso=False, rad_arcsec=12.0):
    if is_sso:
        return "NO_SIMBAD", "SSO_MOVING_OBJECT"

    deg_r = rad_arcsec / 3600.0
    q = f"SELECT TOP 3 main_id, otype FROM basic WHERE CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))=1"
    sim_hit, sim_txt = False, ""
    try:
        r = S.post(SIMBAD_TAP_URL, data={"request": "doQuery", "lang": "adql", "format": "csv", "query": q}, timeout=10)
        if r.status_code == 200 and "main_id" in r.text:
            lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
            if len(lines) > 1:
                sim_hit = True
                sim_txt = lines[1].replace('"', '')
                if any(k in sim_txt.upper() for k in KNOWN):
                    return "KNOWN", sim_txt
        else:
            return "SIMBAD_MATCH", f"SIMBAD_HTTP_{r.status_code}"
    except Exception:
        return "SIMBAD_MATCH", "SIMBAD_RETRY"

    try:
        vz = Vizier(row_limit=3)
        vz.TIMEOUT = 6
        vres = vz.query_region(SkyCoord(ra=ra*u.deg, dec=dec*u.deg), radius=rad_arcsec*u.arcsec, catalog=["B/vsx/vsx", "VII/294"])
        if vres is not None and len(vres) > 0:
            return "KNOWN", "VSX_OR_TOI"
    except Exception:
        pass

    return ("NO_SIMBAD" if not sim_hit else "SIMBAD_MATCH"), ("100%_NEW" if not sim_hit else sim_txt)

def save_hit(row):
    df = pd.DataFrame([row])
    grp, kat = row["match_group"], row["category"]
    all_file = OUT / f"FINK_{grp}_ALL.csv"
    cat_file = OUT / grp / f"FINK_{grp}_{kat}.csv"
    df.to_csv(all_file, mode="a", header=not all_file.exists(), index=False)
    df.to_csv(cat_file, mode="a", header=not cat_file.exists(), index=False)

    if grp == "NO_SIMBAD":
        STATS["no_simbad"] += 1
        print(f"  [ZTF NO_SIMBAD    | {kat:<18}] {row['obj_id']:<18} | RA={row['ra']} DEC={row['dec']} | {row['metrics']}", flush=True)
    else:
        STATS["simbad_match"] += 1
        print(f"  [ZTF SIMBAD_MATCH | {kat:<18}] {row['obj_id']:<18} | RA={row['ra']} DEC={row['dec']} | {row['metrics']}", flush=True)

print("=== LOVEC ZTF / ALERCE + FINK v9.0 (SN SPAN<=150d, BLAZARY, KOMETY & ASTEROIDY) SPUSTENY ===", flush=True)
t0 = time.time()
t_end = t0 + 5.5 * 3600.0
rng = random.Random(int(time.time()))

while time.time() < t_end:
    # 1. Priamy zber novych kandidatov na komety a asteroidy z Fink /api/v1/ssocand
    if rng.random() < 0.35:
        try:
            r_sso = S.post(FINK_SSOCAND_URL, json={"kind": "orbParams", "n": 40}, timeout=15)
            if r_sso.status_code == 200 and isinstance(r_sso.json(), list):
                for item in r_sso.json():
                    oid = str(item.get("d:ssoCandId") or item.get("i:objectId") or "").strip()
                    if not oid or oid in visited:
                        continue
                    visited.add(oid)
                    with open(V_FINK, "a", encoding="utf-8") as f:
                        f.write(oid + "\n")
                    ra = float(item.get("i:ra", np.nan))
                    dec = float(item.get("i:dec", np.nan))
                    if np.isfinite(ra) and np.isfinite(dec):
                        STATS["alerts"] += 1
                        save_hit({
                            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "source": "GITHUB_FINK_SSO",
                            "category": "ASTEROID_COMET",
                            "obj_id": oid,
                            "ra": round(ra, 6),
                            "dec": round(dec, 6),
                            "visible_sk": dec > -15.0,
                            "metrics": "Fink_SSOCand|Nezaradene teleso Slnecnej sustavy",
                            "match_group": "NO_SIMBAD",
                            "simbad_detail": "SSO_MOVING_OBJECT"
                        })
        except Exception:
            pass

    # 2. ALeRCE ZTF lovec (s kontrolou dlzky vybuchu pri supernovach <= 150 dni)
    ztf_cls, kat = rng.choice(ALERCE_CLASSES)
    is_sso = (kat == "ASTEROID_COMET")
    is_sn = kat.startswith("SUPERNOVA") or kat == "SUPERLUMINOUS_SN"
    min_ndet = 2 if is_sso else 5
    min_prob = 0.65 if is_sso else 0.78
    page = rng.randint(1, 25)

    try:
        resp = S.get(
            ALERCE_URL,
            params={
                "classifier": "lc_classifier",
                "class": ztf_cls,
                "probability": min_prob,
                "ndet": min_ndet,
                "page_size": 50,
                "page": page,
                "order_by": "lastmjd",
                "order_mode": "DESC",
            },
            timeout=18,
        )
        if resp.status_code == 200:
            for item in resp.json().get("items", []):
                if time.time() >= t_end:
                    break
                oid = str(item.get("oid", "")).strip()
                if not oid or oid in visited:
                    continue
                visited.add(oid)
                with open(V_FINK, "a", encoding="utf-8") as f:
                    f.write(oid + "\n")

                STATS["alerts"] += 1
                ra = float(item.get("meanra", np.nan))
                dec = float(item.get("meandec", np.nan))
                prob = float(item.get("probability", 0.0) or 0.0)
                ndet = int(item.get("ndet", 0) or 0)
                if not np.isfinite(ra) or not np.isfinite(dec) or ndet < min_ndet:
                    continue

                actual_kat = kat
                span_txt = ""
                if is_sn:
                    if ndet > 90:
                        actual_kat = "AGN_CANDIDATE"
                    else:
                        span_d = check_sn_span_days(oid)
                        if span_d > 150.0:
                            actual_kat = "AGN_CANDIDATE"
                        else:
                            span_txt = f"|Span={span_d:.1f}d"

                grp, det = check_simbad_vsx(ra, dec, is_sso=is_sso, rad_arcsec=12.0)
                if grp in ("NO_SIMBAD", "SIMBAD_MATCH"):
                    save_hit({
                        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "source": "GITHUB_ZTF_ALERCE",
                        "category": actual_kat,
                        "obj_id": oid,
                        "ra": round(ra, 6),
                        "dec": round(dec, 6),
                        "visible_sk": dec > -15.0,
                        "metrics": f"Class={ztf_cls}|Prob={prob:.2f}|Ndet={ndet}{span_txt}",
                        "match_group": grp,
                        "simbad_detail": det
                    })
                time.sleep(0.15)
    except Exception:
        time.sleep(3)

    mins = int((time.time() - t0) // 60)
    print(f"[ZTF/FINK {mins:>3}m] Alertov: {STATS['alerts']:,} | NO_SIMBAD: {STATS['no_simbad']} | SIMBAD_MATCH: {STATS['simbad_match']}", flush=True)
    time.sleep(2)
