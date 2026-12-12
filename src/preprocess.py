# 03_preprocess  (also saved as src/preprocess.py)
# Plan steps 3-7: fill short gaps, add time/wind features, fit ONE scaler on Pakistani training data,
# keep an untouched, unfilled target so no loss/metric is ever computed on a filled value.
import glob, json, hashlib
import numpy as np, pandas as pd

import os
from pathlib import Path
if os.path.exists("/kaggle/input"):                       # running on Kaggle
    CSV = glob.glob("/kaggle/input/**/pm25_model_input.csv", recursive=True)[0]
    SPL = glob.glob("/kaggle/input/**/splits_frozen.json", recursive=True)[0]
    OUT = SCALER_DIR = "/kaggle/working"
else:                                                      # running on your computer
    ROOT = Path(__file__).resolve().parents[1]
    CSV, SPL = str(ROOT / "data" / "pm25_model_input.csv"), str(ROOT / "splits" / "splits_frozen.json")
    OUT, SCALER_DIR = str(ROOT / "data"), str(ROOT / "splits")

FILL_LIMIT = 3                    # forward-fill at most 3 missing hours in a row
WEATHER = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation", "surface_pressure"]

spl = json.load(open(SPL))
d = pd.read_csv(CSV)
assert hashlib.sha256(open(CSV, "rb").read()).hexdigest() == spl["dataset_sha256"], "data is not the frozen file"
d["t"] = pd.to_datetime(d["time_utc"], utc=True)
d = d.sort_values(["city", "t"]).reset_index(drop=True)

# ---- step: ONE scaler, fitted on Pakistani training rows only (use == "train") ----
fit = d[d["use"] == "train"]
sc = {"pm25": {"mean": float(fit["pm25"].mean()), "std": float(fit["pm25"].std())}}
for c in WEATHER:
    sc[c] = {"mean": float(fit[c].mean()), "std": float(fit[c].std())}
sc["_info"] = {"fitted_on": "use == train (Lahore, Karachi, Peshawar, up to 2025-09-30)",
               "n_rows": int(len(fit)), "n_pm25_observed": int(fit["pm25"].notna().sum()),
               "fill_limit_hours": FILL_LIMIT, "data_sha256": spl["dataset_sha256"]}

# ---- target (never filled) and model input ----
d["y"] = (d["pm25"] - sc["pm25"]["mean"]) / sc["pm25"]["std"]          # NaN where not observed
d["obs"] = d["pm25"].notna().astype(int)                                  # missingness indicator
grp = d.groupby(["city", "use"], sort=False)["y"]                        # gaps never filled across a block
d["x_pm25"] = grp.ffill(limit=FILL_LIMIT)
d["filled"] = (d["obs"] == 0) & d["x_pm25"].notna()
d["x_pm25"] = d["x_pm25"].fillna(0.0)                                     # 0.0 = the training mean after scaling

# hours since the last real reading (for checking the fill rule)
blk = d["city"] + "|" + d["use"]
d["_grp"] = (d["obs"] == 1).groupby(blk).cumsum()
d["since_obs"] = d.groupby([blk, d["_grp"]]).cumcount()

for c in WEATHER:
    d["w_" + c] = (d[c] - sc[c]["mean"]) / sc[c]["std"]
wd = np.deg2rad(d["wind_direction_10m"])
d["w_wd_sin"], d["w_wd_cos"] = np.sin(wd), np.cos(wd)
d["hour_sin"], d["hour_cos"] = np.sin(2 * np.pi * d["t"].dt.hour / 24), np.cos(2 * np.pi * d["t"].dt.hour / 24)
d["month_sin"], d["month_cos"] = np.sin(2 * np.pi * (d["t"].dt.month - 1) / 12), np.cos(2 * np.pi * (d["t"].dt.month - 1) / 12)

W_COLS = ["w_" + c for c in WEATHER] + ["w_wd_sin", "w_wd_cos"]
T_COLS = ["hour_sin", "hour_cos", "month_sin", "month_cos"]
X_COLS = ["x_pm25", "obs"] + W_COLS + T_COLS                              # 13 input features per hour
keep = ["city", "role", "use", "time_utc", "pm25", "y"] + X_COLS + ["filled"]
d[keep].to_csv(f"{OUT}/pm25_features.csv.gz", index=False, compression="gzip")
json.dump({"scaler": sc, "x_cols": X_COLS, "weather_cols": W_COLS, "time_cols": T_COLS}, open(f"{SCALER_DIR}/scaler.json", "w"), indent=2)

# ================= CHECKS =================
print("1. input features:", len(X_COLS), X_COLS)
print("2. NaN in any model input:", int(d[X_COLS].isna().sum().sum()), "(must be 0)")
tr = d[(d["use"] == "train") & d["y"].notna()]["y"]
print("3. scaled train PM2.5 mean/std:", round(tr.mean(), 4), round(tr.std(), 4), "(must be about 0 and 1)")
print("   scaler fitted on", sc["_info"]["n_rows"], "rows,", sc["_info"]["n_pm25_observed"], "observed PM2.5 values")
print("   PM2.5 mean/std used:", round(sc["pm25"]["mean"], 2), round(sc["pm25"]["std"], 2))
print("4. target is never filled: y missing exactly where obs == 0:", bool((d["y"].isna() == (d["obs"] == 0)).all()))
f = d[d["filled"]]
print("5. filled hours:", len(f), "| max hours since last real reading among filled:", int(f["since_obs"].max()), "(must be <= 3)")
first = d.groupby(["city", "use"], sort=False).head(1)
print("6. a block's first hour is never filled from another block:", bool((first["filled"] == False).all()))
status = np.where(d["obs"] == 1, "observed", np.where(d["filled"], "filled_<=3h", "zero_imputed_>3h"))
print("7. input PM2.5 by status within each use block:")
print(pd.crosstab(d["use"], status).to_string())
print("8. weather scaled mean/std on training rows:")
print(d[d["use"] == "train"][W_COLS].agg(["mean", "std"]).round(3).to_string())
print("9. files written:", sorted(__import__("os").listdir(OUT)))