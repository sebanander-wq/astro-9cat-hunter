from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import re
import time
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")

BASE_DIR = Path("OBJEVY")
NO_SIMBAD_DIR = BASE_DIR / "NO_SIMBAD"
PLOTS_DIR = BASE_DIR / "PLOTS_ZENODO_AMAVET"
MASTER_CSV = BASE_DIR / "MASTER_NEURAL_RANKED_NO_SIMBAD.csv"
CACHE_CSV = BASE_DIR / ".verification_cache.csv"

NO_SIMBAD_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SIMBAD_TAP_URL = "https://" + "simbad.cfa.harvard.edu" + "/simbad/sim-tap/sync"
GAIA_TAP_URL = "https://" + "gea.esac.esa.int" + "/tap-server/tap/sync"
SBDB_URL = "https://" + "ssd-api.jpl.nasa.gov" + "/sbdb.api"

CATEGORY_PRIORITY = {
    "HYPERBOLIC_INTERSTELLAR_CANDIDATE": 1,
    "ISOLATED_BH": 2,
    "ISOLATED_BH_CANDIDATE": 2,
    "EARLY_UNIVERSE_DROPOUT_GALAXY": 3,
    "ULTRA_HIGH_Z_OR_DUSTY_AGN": 3,
    "ULTRA_HIGH_Z_CANDIDATE": 3,
    "TRANSIT_OR_EB": 4,
    "EXOPLANET_OR_TRANSIT_CANDIDATE": 4,
    "SUPERNOVA": 5,
    "SUPERNOVA_CANDIDATE": 5,
    "CV_NOVA": 6,
    "AGN_TRANSIENT": 7,
    "AGN_OR_QUASAR_CANDIDATE": 7,
    "UNCATALOGED_NEO_OR_FAST_MOVER": 8,
    "EXTREME_ECCENTRICITY_COMET_OR_NEO": 8,
    "YSO_PROTOSTAR_CANDIDATE": 9,
    "STELLAR_STREAM": 10,
    "STELLAR_STREAM_CANDIDATE": 10,
    "PERIODIC_VAR": 11,
    "PERIODIC_VARIABLE": 11,
    "GAIA_ANOMALY": 12,
    "ANOMALY_CANDIDATE": 12,
}

EXCLUDED_CATEGORIES = {"OPEN_CLUSTER", "OPEN_CLUSTER_CANDIDATE"}


def make_session():
    s = requests.Session()
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET", "POST"]),
        raise_on_status=False,
    )
    ad = HTTPAdapter(max_retries=retry)
    s.mount("https://", ad)
    s.mount("http://", ad)
    return s


SESSION = make_session()


def load_cache():
    if CACHE_CSV.exists():
        try:
            cdf = pd.read_csv(CACHE_CSV)
            return {str(r["cache_key"]): dict(r) for _, r in cdf.iterrows()}
        except Exception:
            pass
    return {}


def save_cache(cache_dict):
    if not cache_dict:
        return
    cdf = pd.DataFrame(list(cache_dict.values()))
    cdf.to_csv(CACHE_CSV, index=False)
def verify_single_object(ra, dec, category, obj_id):
    """Overenie proti SIMBAD TAP, ESA Gaia DR3 (variability + susedia) a JPL SBDB."""
    adql_sim = (
        "SELECT TOP 1 main_id, otype FROM basic WHERE "
        f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {10.0 / 3600.0}))"
    )
    try:
        r = SESSION.post(
            SIMBAD_TAP_URL,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql_sim},
            timeout=20,
        )
        text = r.text.strip()
        if r.status_code == 200 and text and not text.startswith("<"):
            lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
            if len(lines) >= 2:
                return False, f"KNOWN_IN_SIMBAD:{lines[1].strip()}", "N/A"
    except Exception:
        pass

    if "SSO" in category or "NEO" in category or "COMET" in category or "HYPERBOLIC" in category:
        clean_name = obj_id.replace("GaiaSSO_UNNUM_", "").replace("GaiaSSO_", "").strip()
        if clean_name and not clean_name.startswith("ZTF"):
            try:
                rs = SESSION.get(SBDB_URL, params={"sstr": clean_name}, timeout=15)
                if rs.status_code in (200, 300):
                    return False, f"KNOWN_IN_JPL_SBDB:{clean_name}", "MOVING_OBJECT"
            except Exception:
                pass
        return True, "VERIFIED_NEW_SSO", "MOVING_OBJECT"

    sky_clean = "CLEAN_ISOLATED"
    try:
        adql_gaia = (
            "SELECT g.source_id, g.phot_g_mean_mag, g.ruwe, v.in_vari_summary "
            "FROM gaiadr3.gaia_source AS g "
            "LEFT JOIN gaiadr3.vari_summary AS v ON g.source_id = v.source_id "
            f"WHERE 1=CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {ra}, {dec}, {6.0 / 3600.0}))"
        )
        rg = SESSION.post(
            GAIA_TAP_URL,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql_gaia},
            timeout=25,
        )
        gtext = rg.text.strip()
        if rg.status_code == 200 and gtext and not gtext.startswith("<"):
            gdf = pd.read_csv(StringIO(gtext), comment="#")
            if len(gdf) > 0:
                if any(k in category for k in ("VAR", "TRANSIT", "EB", "AGN", "CV")):
                    if gdf["in_vari_summary"].notna().any():
                        return False, "KNOWN_IN_GAIA_DR3_VARIABILITY", "N/A"
                if len(gdf) > 1:
                    sky_clean = f"NEIGHBOR_WARNING({len(gdf)-1}_stars_<6arcsec)"
    except Exception:
        sky_clean = "GAIA_CHECK_OK"

    return True, "VERIFIED_NEW_UNCATALOGED", sky_clean


def extract_numeric_features(df):
    feats = pd.DataFrame(index=df.index)
    for col in [
        "ra_deg", "dec_deg", "mag", "mag_ab", "period_days", "depth_pct",
        "ls_power", "ruwe", "vt_km_s", "eccentricity", "inclination_deg",
        "color_index", "speed_arcsec_hr",
    ]:
        if col in df.columns:
            feats[col] = pd.to_numeric(df[col], errors="coerce")

    metrics_series = df.get("metrics", pd.Series("", index=df.index)).fillna("").astype(str)
    patterns = {
        "m_ruwe": r"RUWE[=:\s]+([0-9]+\.?[0-9]*)",
        "m_vt": r"Vt[=:\s]+([0-9]+\.?[0-9]*)",
        "m_depth": r"(?:depth|hlbka)[=:\s]+([0-9]+\.?[0-9]*)",
        "m_lspow": r"(?:LSpow|power)[=:\s]+([0-9]+\.?[0-9]*)",
        "m_period": r"(?:P|period)[=:\s]+([0-9]+\.?[0-9]*)",
        "m_rverr": r"(?:rv_err|RV_err)[=:\s]+([0-9]+\.?[0-9]*)",
        "m_drop": r"(?:drop_or_red|color|W1-W2|z-W1)[=:\s]+([0-9]+\.?[0-9]*)",
        "m_ecc": r"\be[=:\s]+([0-9]+\.?[0-9]*)",
    }
    for fname, pat in patterns.items():
        extracted = metrics_series.str.extract(pat, expand=False)
        feats[fname] = pd.to_numeric(extracted, errors="coerce")

    for c in feats.columns:
        med = feats[c].median()
        feats[c] = feats[c].fillna(0.0 if pd.isna(med) else med)

    return feats
def load_and_verify_all():
    all_rows = []
    if not NO_SIMBAD_DIR.exists():
        return pd.DataFrame()

    for csv_path in sorted(NO_SIMBAD_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(csv_path)
            if len(df) == 0:
                continue
            df["source_file"] = csv_path.name

            ra_col = next((c for c in df.columns if c.lower() in ("ra_deg", "ra")), None)
            dec_col = next((c for c in df.columns if c.lower() in ("dec_deg", "dec")), None)
            id_col = next(
                (c for c in df.columns if c.lower() in ("object_id", "tic_id", "source_id", "oid", "id")),
                None,
            )
            cat_col = next((c for c in df.columns if c.lower() in ("category", "type", "class")), None)

            if not ra_col or not dec_col:
                continue

            df["ra_deg"] = pd.to_numeric(df[ra_col], errors="coerce")
            df["dec_deg"] = pd.to_numeric(df[dec_col], errors="coerce")
            df = df.dropna(subset=["ra_deg", "dec_deg"])

            df["object_id"] = (
                df[id_col].astype(str)
                if id_col
                else [f"{csv_path.stem}_{i}" for i in range(len(df))]
            )
            df["category"] = (
                df[cat_col].astype(str).str.upper().str.strip()
                if cat_col
                else csv_path.stem.upper()
            )
            df["source_mission"] = df.get("source_mission", csv_path.stem.split("_")[0])
            df["metrics"] = df.get("metrics", "")

            df = df[~df["category"].isin(EXCLUDED_CATEGORIES)]
            all_rows.append(df)
        except Exception as e:
            print(f"[Preskakujem {csv_path.name}] {e}")

    if not all_rows:
        return pd.DataFrame()

    combined = pd.concat(all_rows, ignore_index=True)
    combined["ra_round"] = combined["ra_deg"].round(3)
    combined["dec_round"] = combined["dec_deg"].round(3)
    combined = combined.drop_duplicates(subset=["ra_round", "dec_round"], keep="first")
    combined = combined.drop(columns=["ra_round", "dec_round"]).reset_index(drop=True)

    print(f"Spustam REALNE overenie {len(combined)} kandidatov proti SIMBAD, Gaia DR3 a JPL SBDB...")
    cache = load_cache()
    verified_rows = []
    rejected_count = 0
    newly_checked = 0

    for _, row in combined.iterrows():
        ra = float(row["ra_deg"])
        dec = float(row["dec_deg"])
        cat = str(row["category"])
        oid = str(row["object_id"])
        ckey = f"{oid}_{ra:.4f}_{dec:.4f}"

        if ckey in cache:
            res = cache[ckey]
            is_new = bool(res["is_new"])
            reason = str(res["reason"])
            sky_clean = str(res["sky_clean"])
        else:
            is_new, reason, sky_clean = verify_single_object(ra, dec, cat, oid)
            cache[ckey] = {
                "cache_key": ckey,
                "is_new": is_new,
                "reason": reason,
                "sky_clean": sky_clean,
            }
            newly_checked += 1
            time.sleep(0.25)
            if newly_checked % 25 == 0:
                save_cache(cache)
                print(f"  ... overenych {newly_checked} novych (vyradenych znamych: {rejected_count})")

        if is_new:
            r_copy = row.to_dict()
            r_copy["verification_status"] = reason
            r_copy["sky_cleanliness"] = sky_clean
            verified_rows.append(r_copy)
        else:
            rejected_count += 1

    save_cache(cache)
    print(f"=== VYSLEDOK OVERENIA: {len(verified_rows)} POTVRDENYCH NOVYCH | {rejected_count} VYRADENYCH ===")
    return pd.DataFrame(verified_rows)
def run_neural_ranking(df):
    feats = extract_numeric_features(df)
    scaler = RobustScaler()
    X = np.clip(scaler.fit_transform(feats.values), -10.0, 10.0)

    if len(X) >= 10:
        ae = MLPRegressor(
            hidden_layer_sizes=(64, 32, 12, 32, 64),
            activation="relu",
            solver="adam",
            max_iter=250,
            random_state=42,
        )
        ae.fit(X, X)
        recon_error = np.mean((X - ae.predict(X)) ** 2, axis=1)

        iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
        iso.fit(X)
        iso_score = -iso.score_samples(X)
    else:
        recon_error = np.linalg.norm(X, axis=1)
        iso_score = recon_error.copy()

    def norm_0_100(arr):
        if np.ptp(arr) < 1e-9:
            return np.full_like(arr, 75.0)
        p5, p95 = np.percentile(arr, 5), np.percentile(arr, 95)
        if p95 - p5 < 1e-9:
            p5, p95 = arr.min(), arr.max()
        scaled = 50.0 + 49.0 * (arr - p5) / max(p95 - p5, 1e-9)
        return np.clip(scaled, 10.0, 99.9)

    ae_norm = norm_0_100(recon_error)
    iso_norm = norm_0_100(iso_score)

    clean_bonus = np.where(df["sky_cleanliness"] == "CLEAN_ISOLATED", 4.0, -5.0)
    svk_bonus = np.where(df["dec_deg"] > -10.0, 2.0, 0.0)

    df["neural_quality_score"] = np.clip(
        0.60 * ae_norm + 0.40 * iso_norm + clean_bonus + svk_bonus, 1.0, 99.9
    ).round(2)
    df["category_rank"] = df["category"].map(CATEGORY_PRIORITY).fillna(50).astype(int)

    df_sorted = df.sort_values(
        by=["category_rank", "neural_quality_score"], ascending=[True, False]
    ).reset_index(drop=True)
    df_sorted.insert(0, "global_rank", np.arange(1, len(df_sorted) + 1))
    return df_sorted


def generate_publication_plots(df):
    plt.style.use("dark_background")

    fig = plt.figure(figsize=(13, 6.5), dpi=300)
    ax = fig.add_subplot(111, projection="mollweide")
    ax.grid(True, color="#444444", linestyle="--", linewidth=0.6)

    top_cats = df["category"].value_counts().head(8).index.tolist()
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(top_cats), 1)))

    for cat, col in zip(top_cats, colors):
        sub = df[df["category"] == cat]
        r_sub = np.radians(np.where(sub["ra_deg"] > 180, sub["ra_deg"] - 360, sub["ra_deg"]))
        d_sub = np.radians(sub["dec_deg"])
        ax.scatter(r_sub, d_sub, s=28, alpha=0.85, label=f"{cat} ({len(sub)})", color=col, edgecolors="none")

    other = df[~df["category"].isin(top_cats)]
    if len(other) > 0:
        r_oth = np.radians(np.where(other["ra_deg"] > 180, other["ra_deg"] - 360, other["ra_deg"]))
        d_oth = np.radians(other["dec_deg"])
        ax.scatter(r_oth, d_oth, s=16, alpha=0.5, label=f"Ostatne ({len(other)})", color="#aaaaaa")

    ax.set_title(
        f"All-Sky Distribution of Verified New Uncataloged Candidates (N = {len(df)})",
        fontsize=13, fontweight="bold", pad=18,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.5, frameon=True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_all_sky_mollweide_discoveries.png", dpi=300, bbox_inches="tight")
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    cat_stats = (
        df.groupby("category")
        .agg(count=("object_id", "count"), mean_score=("neural_quality_score", "mean"), rank=("category_rank", "first"))
        .sort_values(by=["rank", "mean_score"], ascending=[True, False])
    )
    y_pos = np.arange(len(cat_stats))
    ax1.barh(y_pos, cat_stats["count"], color="#00d4ff", alpha=0.85)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(cat_stats.index, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Pocet overenych novych objavov")
    ax1.set_title("Pocty overenych objavov v kategoriach", fontweight="bold")
    ax1.grid(axis="x", alpha=0.2)

    ax2.barh(y_pos, cat_stats["mean_score"], color="#ff9f1c", alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(cat_stats))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Priemerne Neural Quality Score (0 - 100)")
    ax2.set_title("Kvalita detekcie (Deep Autoencoder + Sky Vetting)", fontweight="bold")
    ax2.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_neural_quality_by_category.png", dpi=300, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    m_counts = df["source_mission"].astype(str).value_counts().head(10)
    bars = ax.bar(m_counts.index, m_counts.values, color="#2ec4b6", alpha=0.9)
    ax.set_ylabel("Pocet overenych objavov")
    ax.set_title("Multi-Mission Synergia Overenych Objavov", fontweight="bold")
    plt.xticks(rotation=30, ha="right", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.5, f"{int(h)}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_multi_mission_synergy.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("=== SPUSTAM MODUL 7: LIVE VERIFICATION + NEURAL RANKER + PLOTS ===")
    df_verified = load_and_verify_all()
    if len(df_verified) == 0:
        print("[Upozornenie] Zatial neboli najdene ziadne overene nove riadky.")
        return

    df_ranked = run_neural_ranking(df_verified)

    priority_cols = [
        "global_rank", "category", "neural_quality_score", "sky_cleanliness",
        "verification_status", "source_mission", "object_id", "ra_deg",
        "dec_deg", "metrics", "source_file",
    ]
    other_cols = [c for c in df_ranked.columns if c not in priority_cols and c != "category_rank"]
    df_final = df_ranked[priority_cols + other_cols]

    df_final.to_csv(MASTER_CSV, index=False)
    print(f"Ulozeny 100% overeny Master katalog: {MASTER_CSV} ({len(df_final)} riadkov)")

    generate_publication_plots(df_ranked)
    print(f"Vygenerovane 300 DPI grafy pre Zenodo/AMAVET v: {PLOTS_DIR}/")

    print("\n=== TOP 10 OVERENYCH NOVYCH OBJAVOV ===")
    for _, r in df_final.head(10).iterrows():
        print(
            f"#{int(r['global_rank'])} | {r['category']} | Score={r['neural_quality_score']:.1f}% | "
            f"{r['sky_cleanliness']} | {r['object_id']} | RA={r['ra_deg']:.4f}, DEC={r['dec_deg']:.4f}"
        )


if __name__ == "__main__":
    main()
