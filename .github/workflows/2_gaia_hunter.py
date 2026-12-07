from datetime import datetime, timezone
from pathlib import Path
from astroquery.gaia import Gaia
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

print("=== 1. TEST GAIA DR3 (OFICIALNA KNIZNICA ASTROQUERY.GAIA) ===", flush=True)
Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
job = Gaia.launch_job(
    "SELECT TOP 500 source_id, ra, dec, bp_rp, parallax, phot_g_mean_mag, ruwe, pmra, pmdec "
    "FROM gaiadr3.gaia_source "
    "WHERE parallax > 0.5 AND phot_g_mean_mag < 14.5 AND ruwe > 2.8"
)
df = job.get_results().to_pandas().dropna()
print(f"Stiahnutych {len(df)} anomalnych Gaia DR3 hviezd!", flush=True)

df["vt"] = 4.74 * np.hypot(df["pmra"], df["pmdec"]) / df["parallax"]
df["mg"] = df["phot_g_mean_mag"] + 5.0 * np.log10(df["parallax"] / 100.0)
preds = IsolationForest(n_estimators=80, contamination=0.05, random_state=42).fit_predict(
    df[["mg", "bp_rp", "ruwe", "vt"]].values
)
anom = df[preds == -1].head(5)
print("=== 2. TOP 5 AI ANOMALII (ISOLATION FOREST) ===", flush=True)
print(anom[["source_id", "ra", "dec", "phot_g_mean_mag", "ruwe", "vt"]].to_string(index=False), flush=True)

Path("OBJEVY").mkdir(exist_ok=True)
anom.to_csv("OBJEVY/TEST_GAIA_AI_OK.csv", index=False)
print("=== 3. ZAPIS DO OBJEVY/TEST_GAIA_AI_OK.csv HOTOVY ===", flush=True)
