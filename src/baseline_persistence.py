# src/baseline_persistence.py -- "tomorrow looks like now": predict the last real PM2.5 reading for every horizon.
# No training. Evaluated on VALIDATION ONLY (test data is not touched until the models are frozen).
import numpy as np
import pandas as pd
from common import ROOT, HORIZONS, load_features, load_splits, make_windows, metrics

USES = ["validation"]                       # do NOT add test_seen / test_unseen here
d = load_features()
spl = load_splits()

# last really observed PM2.5 up to each hour, never carried across a (city, use) block
d["last_obs"] = d.groupby(["city", "use"], sort=False)["pm25"].ffill()
w = make_windows(d, USES)

# check: our windows must equal the frozen counts
mine = w.groupby(["city", "use"]).size().to_dict()
frozen = {tuple(k.split("|")): v for k, v in spl["usable_windows"].items() if k.split("|")[1] in USES}
print("1. window counts equal splits_frozen.json:", mine == frozen, "| total windows:", len(w))
assert mine == frozen

rows = []
for h in HORIZONS:
    y_true = d["pm25"].to_numpy()[w["row"].to_numpy() + h]
    y_pred = d["last_obs"].to_numpy()[w["row"].to_numpy()]
    assert not np.isnan(y_true).any() and not np.isnan(y_pred).any()
    for city in sorted(w["city"].unique()):
        m = (w["city"] == city).to_numpy()
        rows.append(dict(model="persistence", split="validation", city=city, horizon_h=h, **metrics(y_true[m], y_pred[m])))
    rows.append(dict(model="persistence", split="validation", city="ALL", horizon_h=h, **metrics(y_true, y_pred)))

r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("2. persistence on validation (ug/m3):")
print(r[["city", "horizon_h", "n", "mae", "rmse", "r2", "extreme_n", "extreme_recall"]].round(3).to_string(index=False))
(ROOT / "results").mkdir(exist_ok=True)
r.to_csv(ROOT / "results" / "persistence_validation.csv", index=False)
print("3. saved results/persistence_validation.csv")