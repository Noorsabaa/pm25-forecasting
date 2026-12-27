"""src/build_dashboard.py -- builds dashboard/index.html (one self-contained file) from saved predictions + the model-input data.

    python src/build_dashboard.py                      # default: transformer, set B, quantile models, mean of seeds 0-2
    python src/build_dashboard.py --model gru

Reads  results/predictions/<model>-<set>-quantile-s{0,1,2}-final.csv.gz   (written by train.py --final)
       data/pm25_model_input.csv                                          (observed PM2.5 + weather)
Writes dashboard/index.html  (open it in any browser; no server, no internet needed)

Forecast shown = mean of the 3 seeds' q10 / q50 / q90 (a seed ensemble).
Safety check: the saved targets y_true_h at origin t must equal the dataset's PM2.5 at t+h, otherwise the script stops.
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

H = [6, 12, 24]
THR = 150.0
HIST = 24 * 8                      # hours of history kept before the first forecast (for the trend line)
WX = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", "precipitation", "surface_pressure"]
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="transformer", choices=["gru", "lstm", "transformer"])
ap.add_argument("--scenario", default="B", choices=["A", "B"])
ap.add_argument("--pred-dir", default="results/predictions")
ap.add_argument("--input", default="data/pm25_model_input.csv")
ap.add_argument("--template", default="dashboard/template.html")
ap.add_argument("--out", default="dashboard/index.html")
a = ap.parse_args()


def to_hr(s):
    return ((pd.to_datetime(s, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1)).astype(int)


files = sorted(glob.glob(f"{a.pred_dir}/{a.model}-{a.scenario}-quantile-s*-final.csv.gz"))
if not files:
    sys.exit(f"No prediction files found for {a.model}-{a.scenario}-quantile in {a.pred_dir}")
print(f"{len(files)} seed files:", *[Path(f).name for f in files], sep="\n  ")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
num = [c for c in df.columns if c.startswith("y_")]
df = df.groupby(["city", "use", "time_utc"], as_index=False)[num].mean()           # seed ensemble (mean of quantiles)
for h in H:
    df[f"y_lo_{h}"] = np.clip(df[f"y_lo_{h}"], 0, None)
    df[f"y_pred_{h}"] = np.maximum(df[f"y_pred_{h}"], df[f"y_lo_{h}"])
    df[f"y_hi_{h}"] = np.maximum(df[f"y_hi_{h}"], df[f"y_pred_{h}"])
df["hr"] = to_hr(df.time_utc)
first, last = int(df.hr.min()), int(df.hr.max())
start = first - HIST
n = last + max(H) + 1 - start

inp = pd.read_csv(a.input, usecols=["city", "time_utc", "pm25", "n_sensors"] + WX)
inp["hr"] = to_hr(inp.time_utc)
inp = inp[(inp.hr >= start) & (inp.hr < start + n) & inp.city.isin(df.city.unique())]


def col(g, name, dec):
    v = np.full(n, np.nan)
    v[(g.hr - start).to_numpy()] = g[name].to_numpy()
    return [None if not np.isfinite(x) else round(float(x), dec) for x in v]


cities, bad, checked = [], 0, 0
for city, g in df.groupby("city", sort=True):
    gi = inp[inp.city == city]
    pm = np.full(n, np.nan); pm[(gi.hr - start).to_numpy()] = gi.pm25.to_numpy()
    idx = (g.hr - start).to_numpy()
    p = {}
    for h in H:
        y = g[f"y_true_{h}"].to_numpy(); ref = pm[idx + h]
        ok = np.isfinite(ref) & (np.abs(ref - y) < 1e-3)
        checked += len(y); bad += int((~ok).sum())
        d = {}
        for k, c in (("md", "pred"), ("lo", "lo"), ("hi", "hi")):
            v = np.full(n, np.nan); v[idx] = g[f"y_{c}_{h}"].to_numpy()
            d[k] = [None if not np.isfinite(x) else int(round(float(x))) for x in v]
        p[str(h)] = d
    cities.append(dict(name=city, use=g.use.iloc[0],
                       pm=col(gi, "pm25", 0), ns=col(gi, "n_sensors", 0),
                       tp=col(gi, "temperature_2m", 1), rh=col(gi, "relative_humidity_2m", 0),
                       ws=col(gi, "wind_speed_10m", 1), wd=col(gi, "wind_direction_10m", 0),
                       pc=col(gi, "precipitation", 1), pr=col(gi, "surface_pressure", 1), p=p))
print(f"timing check: {checked} saved targets compared with the dataset, {bad} disagree")
if bad:
    sys.exit("ERROR: the saved targets do not match the dataset's PM2.5 at origin + horizon, so time_utc is probably not the "
             "forecast origin (or the input file differs). Do not use this dashboard; check the input file and the time_utc convention.")

rows = []
for use in ["test_seen", "test_unseen", "all"]:
    d = df if use == "all" else df[df.use == use]
    for h in H:
        y, md, lo, hi = (d[f"y_{k}_{h}"].to_numpy() for k in ("true", "pred", "lo", "hi"))
        ext = y > THR
        def rp(al):
            tp = (al & ext).sum()
            return (round(float(tp / ext.sum()), 3) if ext.sum() else None, round(float(tp / al.sum()), 3) if al.sum() else None)
        r1, p1 = rp(md >= THR); r2, p2 = rp(hi >= THR)
        rows.append(dict(use=use, h=h, n=int(len(d)), mae=round(float(np.abs(md - y).mean()), 2),
                         cov=round(float(((y >= lo) & (y <= hi)).mean()), 3), ext=round(float(ext.mean()), 3),
                         rec_md=r1, prec_md=p1, rec_q90=r2, prec_q90=p2))
meta = dict(model=a.model, scenario=a.scenario, seeds=len(files), thr=THR, metrics=rows,
            first=str(df.time_utc.min()), last=str(df.time_utc.max()))
data = dict(meta=meta, t0=start, n=n, cities=cities)

tpl = Path(a.template).read_text(encoding="utf-8")
if "/*__DATA__*/null" not in tpl:
    sys.exit("template has no data placeholder")
out = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(out, encoding="utf-8")
print(f"wrote {a.out}  ({len(out)/1e6:.1f} MB, {len(cities)} cities, {n} hours)")