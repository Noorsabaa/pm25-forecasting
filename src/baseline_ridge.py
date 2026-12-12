# src/baseline_ridge.py -- a simple LEARNED baseline: one ridge regression per horizon on hand-made features.
# Trained on Model A data (Pakistan only) and Model B data (Pakistan + international), scored on VALIDATION ONLY.
# Also a first look at the ablations: full / no_weather / no_indicator.
import json
import numpy as np
import pandas as pd
from common import ROOT, HORIZONS, load_features, make_windows, metrics

LAGS = (0, 1, 2, 3, 6, 12, 24, 36, 48, 71)          # hours back from the issue hour
ALPHAS = (1.0, 10.0, 100.0, 1000.0)                  # ridge strength, chosen on validation
SCEN = {"A": ["train"], "B": ["train", "train_model_B"]}
W_COLS = ["w_temperature_2m", "w_relative_humidity_2m", "w_wind_speed_10m", "w_precipitation",
          "w_surface_pressure", "w_wd_sin", "w_wd_cos"]

d = load_features()
sc = json.load(open(ROOT / "splits" / "scaler.json"))["scaler"]["pm25"]
hour = pd.to_datetime(d["time_utc"]).dt.hour.to_numpy()
cs_obs = np.concatenate([[0], np.cumsum(d["obs"].to_numpy())])
cs_x = np.concatenate([[0], np.cumsum(d["x_pm25"].to_numpy())])


def features(rows, h, config):
    cols = [d["x_pm25"].to_numpy()[rows - L] for L in LAGS]
    cols.append((cs_x[rows + 1] - cs_x[rows - 23]) / 24)                       # mean input PM2.5, last 24 h
    if config != "no_indicator":
        cols += [d["obs"].to_numpy()[rows - L] for L in (0, 1, 2, 3, 6, 12, 24)]
        cols.append((cs_obs[rows + 1] - cs_obs[rows - 71]) / 72)               # share of observed hours
    if config != "no_weather":
        cols += [d[c].to_numpy()[rows] for c in W_COLS]
    th = (hour[rows] + h) % 24                                                 # hour of day at the target time
    cols += [np.sin(2 * np.pi * th / 24), np.cos(2 * np.pi * th / 24),
             d["month_sin"].to_numpy()[rows], d["month_cos"].to_numpy()[rows]]
    return np.column_stack(cols)


def fit_ridge(X, y, alpha):
    mx, my = X.mean(0), y.mean()
    Xc = X - mx
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - my))
    return lambda Z: (Z - mx) @ w + my


wv = make_windows(d, ["validation"])
y_true = {h: d["pm25"].to_numpy()[wv["row"].to_numpy() + h] for h in HORIZONS}
out = []
for scen, uses in SCEN.items():
    wt = make_windows(d, uses)
    print(f"Model {scen}: {len(wt)} training windows, {len(wv)} validation windows")
    for config in ("full", "no_weather", "no_indicator"):
        best = None
        for alpha in ALPHAS:
            preds = {}
            for h in HORIZONS:
                f = fit_ridge(features(wt["row"].to_numpy(), h, config), d["y"].to_numpy()[wt["row"].to_numpy() + h], alpha)
                preds[h] = np.clip(f(features(wv["row"].to_numpy(), h, config)) * sc["std"] + sc["mean"], 0, None)
            mae = np.mean([np.abs(preds[h] - y_true[h]).mean() for h in HORIZONS])
            if best is None or mae < best[0]:
                best = (mae, alpha, preds)
        _, alpha, preds = best
        for h in HORIZONS:
            for city in sorted(wv["city"].unique()) + ["ALL"]:
                m = np.ones(len(wv), bool) if city == "ALL" else (wv["city"] == city).to_numpy()
                out.append(dict(model="ridge", scenario=scen, config=config, alpha=alpha, split="validation",
                                city=city, horizon_h=h, **metrics(y_true[h][m], preds[h][m])))
r = pd.DataFrame(out)
r.to_csv(ROOT / "results" / "ridge_validation.csv", index=False)

pd.set_option("display.width", 200)
print("\nValidation MAE (ug/m3), all three cities together:")
t = r[r.city == "ALL"].pivot_table(index=["scenario", "config", "alpha"], columns="horizon_h", values="mae").round(2)
try:
    p = pd.read_csv(ROOT / "results" / "persistence_validation.csv")
    pp = p[p.city == "ALL"].set_index("horizon_h")["mae"].round(2)
    t.loc[("-", "persistence", "-"), :] = pp
except FileNotFoundError:
    print("(run baseline_persistence.py first to see persistence in this table)")
print(t.to_string())
print("\nValidation MAE at +24 h by city:")
print(r[(r.horizon_h == 24) & (r.city != "ALL")].pivot_table(index=["scenario", "config"], columns="city", values="mae").round(2).to_string())
print("\nsaved results/ridge_validation.csv")