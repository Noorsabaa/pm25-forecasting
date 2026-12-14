# src/baseline_test.py -- FINAL test evaluation of the two baselines (persistence, ridge). Run once, after the configs are frozen.
# Ridge uses the full feature set, with the alpha that was chosen on VALIDATION (results/ridge_validation.csv); it is trained on
# the same training windows (A or B) as before. Writes results/baselines_test.csv.
import numpy as np
import pandas as pd
import json
from common import ROOT, HORIZONS, load_features, make_windows, metrics

LAGS = (0, 1, 2, 3, 6, 12, 24, 36, 48, 71)
SCEN = {"A": ["train"], "B": ["train", "train_model_B"]}
W_COLS = ["w_temperature_2m", "w_relative_humidity_2m", "w_wind_speed_10m", "w_precipitation",
          "w_surface_pressure", "w_wd_sin", "w_wd_cos"]
d = load_features()
sc = json.load(open(ROOT / "splits" / "scaler.json"))["scaler"]["pm25"]
hour = pd.to_datetime(d["time_utc"]).dt.hour.to_numpy()
cs_obs = np.concatenate([[0], np.cumsum(d["obs"].to_numpy())])
cs_x = np.concatenate([[0], np.cumsum(d["x_pm25"].to_numpy())])
d["last_obs"] = d.groupby(["city", "use"], sort=False)["pm25"].ffill()


def features(rows, h):                       # identical to baseline_ridge.py, config "full"
    cols = [d["x_pm25"].to_numpy()[rows - L] for L in LAGS]
    cols.append((cs_x[rows + 1] - cs_x[rows - 23]) / 24)
    cols += [d["obs"].to_numpy()[rows - L] for L in (0, 1, 2, 3, 6, 12, 24)]
    cols.append((cs_obs[rows + 1] - cs_obs[rows - 71]) / 72)
    cols += [d[c].to_numpy()[rows] for c in W_COLS]
    th = (hour[rows] + h) % 24
    cols += [np.sin(2 * np.pi * th / 24), np.cos(2 * np.pi * th / 24), d["month_sin"].to_numpy()[rows], d["month_cos"].to_numpy()[rows]]
    return np.column_stack(cols)


def fit_ridge(X, y, alpha):
    mx, my = X.mean(0), y.mean()
    Xc = X - mx
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - my))
    return lambda Z: (Z - mx) @ w + my


val = pd.read_csv(ROOT / "results" / "ridge_validation.csv")
wte = make_windows(d, ["test_seen", "test_unseen"])
rte = wte["row"].to_numpy()
y_true = {h: d["pm25"].to_numpy()[rte + h] for h in HORIZONS}
preds = {("persistence", "-"): {h: d["last_obs"].to_numpy()[rte] for h in HORIZONS}}
for scen, uses in SCEN.items():
    alpha = float(val[(val.scenario == scen) & (val.config == "full")]["alpha"].iloc[0])
    wt = make_windows(d, uses)
    rt = wt["row"].to_numpy()
    preds[("ridge", scen)] = {h: np.clip(fit_ridge(features(rt, h), d["y"].to_numpy()[rt + h], alpha)(features(rte, h)) * sc["std"] + sc["mean"], 0, None)
                              for h in HORIZONS}
    print(f"ridge {scen}: alpha {alpha} (chosen on validation), {len(wt)} training windows")
out = []
for (model, scen), p in preds.items():
    for h in HORIZONS:
        for use in ["test_seen", "test_unseen"]:
            mu = (wte["use"] == use).to_numpy()
            for city in sorted(wte.loc[mu, "city"].unique()) + ["ALL"]:
                m = mu if city == "ALL" else mu & (wte["city"] == city).to_numpy()
                out.append(dict(model=model, scenario=scen, split=use, city=city, horizon_h=h, **metrics(y_true[h][m], p[h][m])))
r = pd.DataFrame(out)
r.to_csv(ROOT / "results" / "baselines_test.csv", index=False)
pd.set_option("display.width", 200)
print(r[r.city == "ALL"].pivot_table(index=["model", "scenario", "split"], columns="horizon_h", values="mae").round(2).to_string())
print("saved results/baselines_test.csv")