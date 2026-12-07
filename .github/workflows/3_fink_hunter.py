from pathlib import Path
from astroquery.gaia import Gaia
import pandas as pd

print("=== 1. TEST GAIA DR3 ASTEROIDY A KOMETY (SSO) ===", flush=True)
job_sso = Gaia.launch_job(
    "SELECT TOP 15 source_id, number_mp, denomination, epoch_utc, ra, dec, g_mag "
    "FROM gaiadr3.sso_observation WHERE g_mag < 16.0"
)
df_sso = job_sso.get_results().to_pandas()
print(df_sso[["number_mp", "denomination", "ra", "dec", "g_mag"]].head(5).to_string(index=False), flush=True)

print("=== 2. TEST GAIA DR3 KVAZARY A AKTIVNE GALAXIE (QSO / AGN) ===", flush=True)
job_qso = Gaia.launch_job(
    "SELECT TOP 15 g.source_id, g.ra, g.dec, g.phot_g_mean_mag, q.redshift_qsoc "
    "FROM gaiadr3.qso_candidates AS q "
    "JOIN gaiadr3.gaia_source AS g ON q.source_id = g.source_id "
    "WHERE q.redshift_qsoc > 2.5 AND g.phot_g_mean_mag < 18.5"
)
df_qso = job_qso.get_results().to_pandas()
print(df_qso.head(5).to_string(index=False), flush=True)

Path("OBJEVY").mkdir(exist_ok=True)
df_sso.to_csv("OBJEVY/TEST_SSO_OK.csv", index=False)
df_qso.to_csv("OBJEVY/TEST_QSO_OK.csv", index=False)
print("=== 3. ZAPIS DO OBJEVY/TEST_SSO_OK.csv A TEST_QSO_OK.csv HOTOVY ===", flush=True)
