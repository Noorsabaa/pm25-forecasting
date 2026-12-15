# src/run_experiments.py -- every experiment of the project in one place, so the runs are reproducible from the repo alone.
#   python src/run_experiments.py --group arch --who noor            (run it)
#   python src/run_experiments.py --group all --dry-run              (only print the commands)
# Groups (3 seeds each, validation only, 3,000 updates, GRU unless stated):
#   ladder      base, huber, weather, full  x  scenarios A, B      -> 24 runs, train_gru.py (the original GRU-only script)
#   arch        transformer and lstm, full  x  A, B                 -> 12 runs, train.py
#   remove_one  no_weather, mse             x  A, B                 -> 12 runs, train.py
#   combo       combo_x25/x50/x75/learn     x  A, B                 -> 24 runs, train.py (L = x*Huber + (1-x)*MSE)
#   quantile    gru, lstm, transformer, quantile (pinball: q10/q50/q90) x A, B -> 18 runs, train.py; q50 = point forecast, [q10,q90] = 80% interval
#   final       gru, lstm, transformer, full x A, B                 -> 18 runs, train.py --final: ALSO scores the test set (run once, see docs/FINAL_MODELS.md)
#   quantile_final  same 18 quantile runs with --final: POST-HOC test scoring, run once (see docs/FINAL_MODELS.md addendum); not part of "all"
# Re-running a run replaces its rows in results/runs_<who>.csv (same run_id), so it never creates duplicates.
# Run preprocessing first (python src/preprocess.py) so data/pm25_features.csv.gz exists.
import argparse, subprocess, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
SEEDS = [0, 1, 2]
SCENARIOS = ["A", "B"]


def jobs(group):
    if group == "ladder":
        return [("train_gru.py", [], sc, cfg, s) for sc in SCENARIOS for cfg in ["base", "huber", "weather", "full"] for s in SEEDS]
    if group == "arch":
        return [("train.py", ["--model", m], sc, "full", s) for m in ["transformer", "lstm"] for sc in SCENARIOS for s in SEEDS]
    if group == "remove_one":
        return [("train.py", ["--model", "gru"], sc, cfg, s) for sc in SCENARIOS for cfg in ["no_weather", "mse"] for s in SEEDS]
    if group == "combo":
        return [("train.py", ["--model", "gru"], sc, cfg, s) for sc in SCENARIOS
                for cfg in ["combo_x25", "combo_x50", "combo_x75", "combo_learn"] for s in SEEDS]
    if group == "quantile":
        return [("train.py", ["--model", m], sc, "quantile", s) for m in ["gru", "lstm", "transformer"] for sc in SCENARIOS for s in SEEDS]
    if group == "final":
        return [("train.py", ["--model", m, "--final"], sc, "full", s) for m in ["gru", "lstm", "transformer"] for sc in SCENARIOS for s in SEEDS]
    if group == "quantile_final":
        return [("train.py", ["--model", m, "--final"], sc, "quantile", s) for m in ["gru", "lstm", "transformer"] for sc in SCENARIOS for s in SEEDS]
    raise SystemExit(f"unknown group {group}")


ap = argparse.ArgumentParser()
ap.add_argument("--group", choices=["ladder", "arch", "remove_one", "combo", "quantile", "quantile_final", "final", "all"], required=True)
ap.add_argument("--who", default="noor")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
groups = ["ladder", "arch", "remove_one", "combo", "quantile"] if a.group == "all" else [a.group]
for g in groups:
    for script, extra, sc, cfg, seed in jobs(g):
        cmd = [sys.executable, "-u", str(SRC / script), *extra, "--scenario", sc, "--config", cfg, "--seed", str(seed), "--who", a.who]
        print(g, " ".join(cmd[2:]), flush=True)
        if not a.dry_run:
            r = subprocess.run(cmd, capture_output=True, text=True)
            tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
            print("   exit", r.returncode, "|", tail, flush=True)