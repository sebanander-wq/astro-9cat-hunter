from datetime import datetime, timezone
from pathlib import Path
import lightkurve as lk
import numpy as np
import pandas as pd
from transitleastsquares import transitleastsquares
from wotan import flatten

print("=== 1. STAHUJEM OVEROVACIU TESS KRIVKU (TIC 307210830) ===", flush=True)
sr = lk.search_lightcurve("TIC 307210830", mission="TESS", sector=2)
lc = sr[0].download().remove_nans().normalize()
t = np.asarray(lc.time.value, dtype=float)
y = np.asarray(lc.flux.value, dtype=float)
print(f"Stiahnutych {len(t)} bodov svetelnej krivky.", flush=True)

print("=== 2. CISTIM CEZ WOTAN A HLADAM TRANZIT CEZ TLS ===", flush=True)
flat_flux, _ = flatten(
    t, y, window_length=0.5, method="biweight", return_trend=True
)
mask = np.isfinite(t) & np.isfinite(flat_flux)
model = transitleastsquares(t[mask], flat_flux[mask])
res = model.power(
    period_min=1.0, period_max=8.0, oversampling_factor=2, show_progress_bar=False
)

print(
    f"NAJDENY TRANZIT -> Perioda: {res.period:.4f} d | SDE: {res.SDE:.2f} |"
    f" Hlbka: {(1-res.depth)*100:.3f}%",
    flush=True,
)

Path("OBJEVY").mkdir(exist_ok=True)
df = pd.DataFrame([{
    "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "obj_id": "TIC 307210830 (TEST)",
    "period_d": round(float(res.period), 5),
    "SDE": round(float(res.SDE), 2),
    "depth_pct": round(float((1 - res.depth) * 100), 3),
}])
df.to_csv("OBJEVY/TEST_TLS_OK.csv", index=False)
print("=== 3. ZAPIS DO OBJEVY/TEST_TLS_OK.csv HOTOVY ===", flush=True)
