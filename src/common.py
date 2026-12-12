# src/common.py  -- shared by every model. Changing this file changes everybody's results: agree first.
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_HOURS, HORIZONS, MIN_OBS, EXTREME = 72, (6, 12, 24), 0.75, 150.0


def load_features(path=None):
    """The preprocessed hourly table (written by src/preprocess.py), sorted by city then time."""
    path = path or ROOT / "data" / "pm25_features.csv.gz"
    d = pd.read_csv(path)
    return d.sort_values(["city", "time_utc"], kind="stable").reset_index(drop=True)


def load_splits():
    return json.load(open(ROOT / "splits" / "splits_frozen.json"))


def make_windows(d, uses):
    """Every usable issue time. Returns a DataFrame: city, use, row (row number of the issue hour in d).
    Rule: 72 input hours, targets at +6/+12/+24 h, all inside ONE (city, use) block,
    at least 75% of the input hours really observed, and all three targets really observed."""
    out = []
    for (city, use), g in d[d["use"].isin(uses)].groupby(["city", "use"], sort=False):
        n = len(g)
        if n < IN_HOURS + max(HORIZONS):
            continue
        o = g["pm25"].notna().to_numpy().astype(int)
        cs = np.concatenate([[0], np.cumsum(o)])
        i = np.arange(IN_HOURS - 1, n - max(HORIZONS))
        ok = (cs[i + 1] - cs[i + 1 - IN_HOURS]) / IN_HOURS >= MIN_OBS
        for h in HORIZONS:
            ok &= o[i + h] == 1
        i = i[ok]
        out.append(pd.DataFrame({"city": city, "use": use, "row": g.index.to_numpy()[i]}))
    return pd.concat(out, ignore_index=True)


def metrics(y_true, y_pred):
    """MAE, RMSE, R2 in ug/m3, plus recall for extreme events (true value > 150)."""
    e = y_pred - y_true
    ext = y_true > EXTREME
    sst = ((y_true - y_true.mean()) ** 2).sum()
    return dict(n=int(len(y_true)), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                r2=float(1 - (e ** 2).sum() / sst) if sst > 0 else float("nan"),
                extreme_n=int(ext.sum()),
                extreme_recall=float((y_pred[ext] > EXTREME).mean()) if ext.any() else float("nan"))