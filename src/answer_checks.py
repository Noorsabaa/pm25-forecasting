"""Evidence for three review questions, from the saved set-B GRU test forecasts (no dataset needed).
    python src/answer_checks.py
Uses test-period results, so treat it as explanation only, never for choosing a model."""
from pathlib import Path
import numpy as np, pandas as pd

P = Path(__file__).resolve().parents[1] / "results" / "predictions"
H = (6, 12, 24)
runs = [pd.read_csv(P / f"gru-B-full-s{s}-final.csv.gz") for s in range(3)]
d = runs[0]
pred = {h: sum(r[f"y_pred_{h}"] for r in runs).to_numpy() / 3 for h in H}
t = pd.to_datetime(d.time_utc, utc=True)
obs = pd.concat([pd.DataFrame({"city": d.city, "t": t + pd.Timedelta(hours=h), "y": d[f"y_true_{h}"]})
                 for h in H]).drop_duplicates(["city", "t"]).set_index(["city", "t"]).y

print("1. Daily cycle: mean absolute change in PM2.5 between hours k apart")
for k in (6, 12, 18, 24, 48):
    before = obs.reindex(pd.MultiIndex.from_arrays(
        [obs.index.get_level_values(0), obs.index.get_level_values(1) - pd.Timedelta(hours=k)])).to_numpy()
    print(f"   k={k:2d} h: {np.nanmean(np.abs(obs.to_numpy() - before)):.1f}")

y, p = d.y_true_6.to_numpy(), pred[6]
ext = y > 150
err = np.abs(p - y)
low, high = err[~ext].mean(), err[ext].mean()
print("\n2. +6 h error depends on how many hours are extreme")
print(f"   test: {ext.mean():.1%} extreme; MAE ordinary {low:.1f}, extreme {high:.1f}")
print(f"   same errors with a 45% extreme mix (about validation): {0.55 * low + 0.45 * high:.1f}")

print("\n3. +6 h bias (forecast minus truth), grouped two ways")
bins = [0, 50, 100, 150, 250, np.inf]
for name, key in (("grouped by TRUE value", y), ("grouped by FORECAST value", p)):
    g = pd.DataFrame({"bin": pd.cut(key, bins, right=False), "bias": p - y}).groupby("bin", observed=True).bias
    print("  ", name); print(g.agg(["count", "mean"]).round(1).to_string())
