from pathlib import Path
from astroquery.gaia import Gaia
import requests

print("=== 1. TEST FINK API (api.fink-portal.org) ===", flush=True)
r = requests.post(
    "https://fink-portal.org",
    json={"class": "Unknown", "n": 10},
    timeout=15,
)
print(
    f"Fink status: {r.status_code} | Najdenych alertov:"
    f" {len(r.json()) if r.status_code == 200 else 0}",
    flush=True,
)

print("=== 2. TEST GAIA DR3 ASTEROIDY A KOMETY (SSO) ===", flush=True)
job = Gaia.launch_job(
    "SELECT TOP 10 source_id, number_mp, denomination, epoch_utc, ra, dec,"
    " g_mag FROM gaiadr3.sso_observation WHERE g_mag < 16.0"
)
df_sso = job.get_results().to_pandas()
print(
    df_sso[["number_mp", "denomination", "ra", "dec", "g_mag"]].to_string(
        index=False
    ),
    flush=True,
)

Path("OBJEVY").mkdir(exist_ok=True)
df_sso.to_csv("OBJEVY/TEST_FINK_SSO_OK.csv", index=False)
print("=== 3. ZAPIS DO OBJEVY/TEST_FINK_SSO_OK.csv HOTOVY ===", flush=True)
