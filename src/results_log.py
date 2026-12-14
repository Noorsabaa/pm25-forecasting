# src/results_log.py -- every run writes its metrics to results/runs_<WHO>.csv (one file per person, so git never conflicts).
import datetime
import subprocess
import pandas as pd
from common import ROOT

COLS = ["logged_utc", "who", "run_id", "model", "scenario", "config", "seed", "split", "city", "horizon_h",
        "n", "mae", "rmse", "r2", "extreme_n", "extreme_recall", "coverage_80", "width_80", "extreme_recall_q90", "extreme_precision_q50", "extreme_precision_q90",
        "updates", "best_update", "train_minutes", "data_sha256", "code_commit", "notes"]


def code_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def log_metrics(who, meta, rows):
    """meta: run_id, model, scenario, config, seed, updates, best_update, train_minutes, data_sha256, notes.
    rows: list of dicts with split, city, horizon_h and the metrics. Re-logging the same run_id replaces its rows."""
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    new = pd.DataFrame([{**meta, **r, "who": who, "logged_utc": now, "code_commit": code_commit()} for r in rows]).reindex(columns=COLS)
    path = ROOT / "results" / f"runs_{who}.csv"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["run_id"] != meta["run_id"]], new], ignore_index=True)
    new.to_csv(path, index=False)
    return path