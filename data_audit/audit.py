"""Audit of pm25_dataset.csv against the project plan. Reads the data only; changes nothing.

    python data_audit/audit.py --data path/to/pm25_dataset.csv

Writes CSVs + AUDIT_REPORT.md to data_audit/outputs/ and a PROPOSED splits file to splits/.
NOTE: it counts PM2.5 label values above 150 in every split, test included, only to check
that extreme-event recall can be measured. Do not tune the threshold or any city choice from it.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_HOURS, HORIZONS = 72, (6, 12, 24)
MIN_INPUT_OBSERVED = 0.75                       # share of the 72 input hours that must have PM2.5 (proposed)
MIN_WINDOWS = {"train": 5000, "validation": 1000, "test": 2000}   # proposed sufficiency thresholds per city
EXTREME = 150.0                                 # ug/m3, from the plan (fixed before testing)
SENSOR_MAX = 1000.0                             # proposed: readings above this are invalid
WEATHER = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
           "wind_direction_10m", "precipitation", "surface_pressure"]
UTC_OFFSET = {"Lahore": 5, "Karachi": 5, "Delhi": 5.5, "Dhaka": 6, "Kathmandu": 5.75}
GROUP = {"train": "train", "train_model_B": "train", "validation": "validation",
         "test_seen": "test", "test_unseen": "test"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def windows(g, thr=MIN_INPUT_OBSERVED):
    """Issue times whose 72 h input and +6/+12/+24 h targets all lie inside this block."""
    o = g["pm25"].notna().to_numpy().astype(int)
    y = g["pm25"].to_numpy()
    n = len(o)
    if n < IN_HOURS + max(HORIZONS):
        return 0, [0, 0, 0]
    cs = np.concatenate([[0], np.cumsum(o)])
    i = np.arange(IN_HOURS - 1, n - max(HORIZONS))
    ok = (cs[i + 1] - cs[i + 1 - IN_HOURS]) / IN_HOURS >= thr
    for h in HORIZONS:
        ok &= o[i + h] == 1
    i = i[ok]
    return len(i), [int((y[i + h] > EXTREME).sum()) for h in HORIZONS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "pm25_dataset.csv"))
    ap.add_argument("--out", default=str(ROOT / "data_audit" / "outputs"))
    ap.add_argument("--freeze", action="store_true", help="write splits/splits_frozen.json instead of splits_proposed.json")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.data)
    d["t"] = pd.to_datetime(d["time_utc"], utc=True)
    d["year"] = d["t"].dt.year
    real = d[d["pm25_missing"] == 0]
    rep = []                                    # (level, text)
    def note(level, text): rep.append((level, text))

    # 1. integrity -----------------------------------------------------------
    dup = int(d.duplicated(["city", "t"]).sum())
    breaks = sum(int((g["t"].diff().dropna() != pd.Timedelta(hours=1)).sum()) for _, g in d.groupby("city"))
    spike_col = d["spike_removed"] if "spike_removed" in d else pd.Series(0, index=d.index)
    consistent = bool(((d["pm25"].isna()) == (d["pm25_missing"] == 1)).all() and
                      (((d["n_sensors"] == 0) | (spike_col == 1)) == (d["pm25_missing"] == 1)).all())
    note("PASS" if dup == 0 else "FAIL", f"duplicate (city, time) rows: {dup}")
    note("PASS" if breaks == 0 else "FAIL", f"breaks in the hourly grid: {breaks}")
    note("PASS" if consistent else "FAIL", "pm25 empty <=> pm25_missing=1 <=> (n_sensors=0 or spike_removed=1)")

    city = d.groupby("city", sort=False).agg(role=("role", "first"), start=("t", "min"), end=("t", "max"),
                                             rows=("t", "size"), real_hours=("pm25_missing", lambda s: int((s == 0).sum())),
                                             missing_pct=("pm25_missing", lambda s: round(100 * s.mean(), 1)))
    city.to_csv(out / "city_summary.csv")
    real.groupby(["city", "year"]).size().unstack(fill_value=0).to_csv(out / "real_hours_by_city_year.csv")
    sy = real.groupby(["city", "year"])["n_sensors"].mean().unstack().round(1)
    sy.to_csv(out / "mean_sensors_by_city_year.csv")
    real.groupby("city")["pm25"].describe(percentiles=[.5, .95, .99]).round(1).to_csv(out / "pm25_stats_by_city.csv")

    # 2. values ---------------------------------------------------------------
    hi = real[real["pm25"] > SENSOR_MAX]
    note("WARN" if len(hi) else "PASS",
         f"{len(hi)} hours above {SENSOR_MAX:.0f} ug/m3 (max {real['pm25'].max():.0f}; by city {hi.groupby('city').size().to_dict()}). "
         f"These are sensor spikes or saturation. Proposed rule: set them to missing in your own preprocessing.")
    note("PASS", f"negative values: {int((real['pm25'] < 0).sum())}; exact zeros: {int((real['pm25'] == 0).sum())} (kept)")

    # 3. weather -------------------------------------------------------------
    wn = int(d[WEATHER].isna().sum().sum())
    note("PASS" if wn == 0 else "WARN", f"missing weather values: {wn}")
    if "weather_missing" in d and d["weather_missing"].nunique() == 1:   # only in the raw notebook file
        note("WARN", f"weather_missing is constant ({d['weather_missing'].iloc[0]}) in every row: it carries no information, "
                     "so do not use it as a model input.")
    for c, off in UTC_OFFSET.items():
        g = d[d["city"] == c]
        peak = (g.groupby(g["t"].dt.hour)["temperature_2m"].mean().idxmax() + off) % 24
        note("PASS" if 12 <= peak <= 16 else "WARN", f"{c}: temperature peaks at {peak:.1f} local time (expected 12-16), so weather and PM2.5 timestamps line up")

    # 4. sensor-type shift -------------------------------------------------
    shift = []
    for c in sy.index:
        early = sy.loc[c, [y for y in sy.columns if y <= 2024]].mean()
        late = sy.loc[c, [y for y in sy.columns if y >= 2025]].mean()
        shift.append((c, round(early, 1), round(late, 1)))
    big = [f"{c} ({e if not np.isnan(e) else 'none'}->{l})" for c, e, l in shift if np.isnan(e) or (l / max(e, 1)) >= 4]
    note("WARN", "Mean sensors behind each city-hour jumps from about 1 (up to 2024) to many in 2025-26: " + ", ".join(big) +
         ". Training years are mostly single-site data; validation and test are multi-sensor averages. Report this as a threat to validity.")

    # 5. windows, sufficiency, extremes ------------------------------------
    rows = []
    for (c, u), g in d.groupby(["city", "use"], sort=False):
        if u in ("unused", "history_only"):
            continue
        n75, ext = windows(g, 0.75); n50, _ = windows(g, 0.50)
        need = MIN_WINDOWS[GROUP[u]]
        rows.append(dict(city=c, role=g["role"].iloc[0], use=u, hours=len(g), real_hours=int(g["pm25"].notna().sum()),
                         windows_75pct=n75, windows_50pct=n50, needed=need, verdict="PASS" if n75 >= need else "FAIL",
                         extreme_targets_6h=ext[0], extreme_targets_12h=ext[1], extreme_targets_24h=ext[2],
                         extreme_share_24h_pct=round(100 * ext[2] / max(n75, 1), 1)))
    W = pd.DataFrame(rows); W.to_csv(out / "windows_by_city_split.csv", index=False)
    tot = W.groupby("use")["windows_75pct"].sum().to_dict()
    A = tot.get("train", 0); B = A + tot.get("train_model_B", 0)
    note("PASS" if (W["verdict"] == "PASS").all() else "FAIL",
         f"sufficiency thresholds (>= {MIN_WINDOWS}) met by every city/split: {bool((W['verdict'] == 'PASS').all())}")
    note("INFO", f"usable windows: Model A train {A:,}; Model B train {B:,}; validation {tot.get('validation', 0):,}; "
                 f"test seen {tot.get('test_seen', 0):,}; test unseen {tot.get('test_unseen', 0):,}")
    few = W[(W["use"].str.startswith("test")) & (W["extreme_targets_24h"] < 100)][["city", "extreme_targets_24h"]]
    if len(few):
        note("WARN", "Too few extreme events in the test period to measure recall for: " +
             ", ".join(f"{r.city} ({r.extreme_targets_24h})" for r in few.itertuples()) +
             ". Report counts next to recall; do not change the 150 threshold because of this.")
    v = W[W["use"] == "validation"]; te = W[W["use"] == "test_seen"]   # same three cities in both
    note("WARN", f"Validation (Oct-Jan) is smog season: {v['extreme_targets_24h'].sum() / v['windows_75pct'].sum():.0%} of its targets exceed 150, "
                 f"against {te['extreme_targets_24h'].sum() / te['windows_75pct'].sum():.0%} for the same three cities in the Feb-Nov test period. "
                 "Choosing checkpoints on validation favours smog-season skill; report metrics by season.")

    # 6. proposed splits file ------------------------------------------------
    status = (f"FROZEN on {pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d')} before any model test result. Changing anything here needs a CHANGELOG entry and both of you."
              if a.freeze else "PROPOSED - change to FROZEN only after both of you agree")
    splits = dict(status=status, dataset_file=Path(a.data).name,
                  dataset_sha256=sha256(a.data), rows=len(d),
                  roles={r: sorted(d[d["role"] == r]["city"].unique().tolist()) for r in d["role"].unique()},
                  boundaries_utc={"train": ["earliest", "2025-09-30"], "validation": ["2025-10-01", "2026-01-31"],
                                  "test": ["2026-02-01", "2026-11-30"]},
                  use_values={"train": "train_pk, train period (Model A and B)", "train_model_B": "international, train period (Model B only)",
                              "validation": "train_pk cities, validation period", "test_seen": "train_pk cities, test period",
                              "test_unseen": "test_pk cities, test period", "history_only": "test_pk cities before test period: never used",
                              "unused": "international cities after training period: never used"},
                  window_rules=dict(input_hours=IN_HOURS, horizons=list(HORIZONS), min_input_observed=MIN_INPUT_OBSERVED,
                                    targets_must_be_observed=True, windows_never_cross_a_use_block=True,
                                    extreme_event_threshold=EXTREME, sensor_max=SENSOR_MAX),
                  usable_windows={f"{r.city}|{r.use}": int(r.windows_75pct) for r in W.itertuples()})
    (ROOT / "splits").mkdir(exist_ok=True)
    (ROOT / "splits" / ("splits_frozen.json" if a.freeze else "splits_proposed.json")).write_text(json.dumps(splits, indent=2))

    lines = ["# Data audit report", "", f"Data: `{Path(a.data).name}` | rows {len(d):,} | sha256 `{splits['dataset_sha256'][:16]}...`", ""]
    lines += [f"- **{lv}** - {tx}" for lv, tx in rep]
    (out / "AUDIT_REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()