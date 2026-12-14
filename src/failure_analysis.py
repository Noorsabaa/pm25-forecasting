# src/failure_analysis.py -- where do the final models fail? Reads the saved TEST predictions (results/predictions/*-final.csv.gz,
# written by train.py --final) and breaks the error down by extreme events, share of observed input hours, sensor regime, month, city.
# Descriptive only: nothing here changes a model or a setting. Runs on your computer (needs pandas; matplotlib optional).
#   python src/failure_analysis.py
import argparse, glob, os, re
import numpy as np
import pandas as pd
from common import ROOT, HORIZONS, EXTREME, load_features

ap = argparse.ArgumentParser()
ap.add_argument("--pred-dir", default=str(ROOT / "results" / "predictions"))
ap.add_argument("--out-dir", default=str(ROOT / "results" / "failure_analysis"))
ap.add_argument("--model-input", default=str(ROOT / "data" / "pm25_model_input.csv"))
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

d = load_features()
cs = np.concatenate([[0], np.cumsum(d["obs"].to_numpy())])

frames = []
for f in sorted(glob.glob(os.path.join(a.pred_dir, "*-final.csv.gz"))):
    m = re.match(r"(gru|lstm|transformer)-([AB])-full-s(\d+)-final", os.path.basename(f))
    if not m:
        continue
    p = pd.read_csv(f)
    p["arch"], p["scenario"], p["seed"] = m.group(1), m.group(2), int(m.group(3))
    frames.append(p)
assert frames, f"no prediction files in {a.pred_dir}"
allp = pd.concat(frames, ignore_index=True)
print(f"{len(frames)} prediction files, {allp['seed'].nunique()} seeds")

# average the seeds: one forecast per (architecture, training set, window)
keys = ["arch", "scenario", "city", "use", "row", "time_utc"]
num = [c for c in allp.columns if c.startswith("y_")]
agg = allp.groupby(keys, as_index=False)[num].mean()
agg["time"] = pd.to_datetime(agg["time_utc"])
agg["month"] = agg["time"].dt.month
r = agg["row"].to_numpy()
agg["obs_share"] = (cs[r + 1] - cs[r + 1 - 72]) / 72
try:
    mi = pd.read_csv(a.model_input, usecols=["city", "time_utc", "n_sensors"])
    mi["time_utc"] = pd.to_datetime(mi["time_utc"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    agg["_k"] = agg["time"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    agg = agg.merge(mi.rename(columns={"time_utc": "_k"}), on=["city", "_k"], how="left").drop(columns="_k")
    ok = agg["n_sensors"].notna().mean()
    print(f"sensor counts matched for {ok:.0%} of windows")
    agg["sensors"] = pd.cut(agg["n_sensors"], [-1, 1.5, 9.5, 1e9], labels=["1 sensor", "2-9 sensors", "10+ sensors"])
except Exception as e:
    print("sensor regime skipped:", e)
    agg["sensors"] = np.nan

# long format: one row per window and horizon
long = []
for h in HORIZONS:
    t = agg[keys + ["month", "obs_share", "sensors", f"y_true_{h}", f"y_pred_{h}"]].rename(columns={f"y_true_{h}": "y_true", f"y_pred_{h}": "y_pred"})
    t["h"] = h
    long.append(t)
L = pd.concat(long, ignore_index=True)
L["err"] = L["y_pred"] - L["y_true"]
L["abs"] = L["err"].abs()
L["extreme"] = L["y_true"] > EXTREME
g = ["arch", "scenario", "use", "h"]

# 1. extreme events
def ext(x):
    e = x[x.extreme]
    return pd.Series(dict(n=len(x), extreme_n=len(e), recall=(e.y_pred > EXTREME).mean() if len(e) else np.nan,
                          mae_extreme=e["abs"].mean() if len(e) else np.nan, bias_extreme=e["err"].mean() if len(e) else np.nan,
                          mae_other=x.loc[~x.extreme, "abs"].mean(), bias_other=x.loc[~x.extreme, "err"].mean()))
t1 = L.groupby(g).apply(ext).reset_index()
t1.to_csv(os.path.join(a.out_dir, "extreme_events.csv"), index=False)
L.groupby(["arch", "scenario", "city", "h"]).apply(ext).reset_index().to_csv(os.path.join(a.out_dir, "extreme_by_city.csv"), index=False)

# 2. share of observed input hours
L["obs_bin"] = pd.cut(L["obs_share"], [0.7499, 0.85, 0.95, 1.0001], labels=["75-85%", "85-95%", "95-100%"])
t2 = L.groupby(g + ["obs_bin"], observed=True)["abs"].agg(["count", "mean"]).reset_index().rename(columns={"mean": "mae"})
t2.to_csv(os.path.join(a.out_dir, "by_observed_share.csv"), index=False)

# 3. sensor regime
t3 = L.dropna(subset=["sensors"]).groupby(g + ["sensors"], observed=True)["abs"].agg(["count", "mean"]).reset_index().rename(columns={"mean": "mae"})
t3.to_csv(os.path.join(a.out_dir, "by_sensor_regime.csv"), index=False)

# 4. month and city
t4 = L.groupby(g + ["month"])["abs"].agg(["count", "mean"]).reset_index().rename(columns={"mean": "mae"})
t4.to_csv(os.path.join(a.out_dir, "by_month.csv"), index=False)
t5 = L.groupby(["arch", "scenario", "city", "h"])["abs"].agg(["count", "mean"]).reset_index().rename(columns={"mean": "mae"})
t5.to_csv(os.path.join(a.out_dir, "by_city.csv"), index=False)

# 5. worst forecasts (set B, +6 h)
w = L[(L.scenario == "B") & (L.h == 6)].sort_values("abs", ascending=False).head(30)
w[["arch", "city", "time_utc", "y_true", "y_pred", "err"]].round(1).to_csv(os.path.join(a.out_dir, "worst_cases_B_6h.csv"), index=False)

# 6. calibration: does the model under-predict high PM2.5? (bias by true-value bin)
L["true_bin"] = pd.cut(L["y_true"], [0, 25, 50, 100, 150, 250, 1e9], labels=["0-25", "25-50", "50-100", "100-150", "150-250", "250+"])
t6 = L.groupby(["arch", "scenario", "h", "true_bin"], observed=True).agg(n=("err", "size"), mean_true=("y_true", "mean"),
                                                                         mean_pred=("y_pred", "mean"), bias=("err", "mean")).reset_index()
t6.to_csv(os.path.join(a.out_dir, "bias_by_true_level.csv"), index=False)

pd.set_option("display.width", 220)
print("\n== EXTREME EVENTS (true > 150 ug/m3), set B ==")
print(t1[t1.scenario == "B"].round(2).to_string(index=False))
print("\n== MAE by share of observed input hours, set B, +6 h ==")
print(t2[(t2.scenario == "B") & (t2.h == 6)].pivot_table(index=["arch", "use"], columns="obs_bin", values="mae", observed=True).round(2).to_string())
print("\n== MAE by sensor regime, set B, +6 h ==")
print(t3[(t3.scenario == "B") & (t3.h == 6)].pivot_table(index=["arch", "use"], columns="sensors", values="mae", observed=True).round(2).to_string())
print("\n== MAE by month, GRU B, +6 h ==")
print(t4[(t4.arch == "gru") & (t4.scenario == "B") & (t4.h == 6)].pivot_table(index="use", columns="month", values="mae").round(1).to_string())
print("\n== bias by true level, GRU B, +6 h (negative = under-prediction) ==")
print(t6[(t6.arch == "gru") & (t6.scenario == "B") & (t6.h == 6)].round(1).to_string(index=False))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), dpi=150)
    for arch in ["gru", "lstm", "transformer"]:
        s = t6[(t6.arch == arch) & (t6.scenario == "B") & (t6.h == 6)]
        ax[0].plot(s["true_bin"].astype(str), s["bias"], marker="o", label=arch)
        s = t6[(t6.arch == arch) & (t6.scenario == "B") & (t6.h == 24)]
        ax[1].plot(s["true_bin"].astype(str), s["bias"], marker="o", label=arch)
    for x, ttl in zip(ax, ["+6 h", "+24 h"]):
        x.axhline(0, c="grey", lw=0.8); x.set_title(f"Bias by true PM2.5 level ({ttl}, set B)"); x.set_xlabel("true PM2.5 (ug/m3)")
    ax[0].set_ylabel("mean (forecast - true)"); ax[0].legend()
    plt.tight_layout(); plt.savefig(os.path.join(a.out_dir, "bias_by_true_level.png"))
    print("\nsaved figure bias_by_true_level.png")
except Exception as e:
    print("figure skipped:", e)
print(f"\nsaved tables to {a.out_dir}")