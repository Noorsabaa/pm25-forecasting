# Noor's log
- 2026-12-12 15:18 PKT: Kaggle dataset pm2.5_forecasting uploaded. 01_data_check passed: sha256 776ad065..., shape (644326, 14), 68 spikes removed, role/use counts match the frozen splits.
- 2026-12-12 15:45 PKT: 02_splits_check passed (hash, roles, boundaries, no overlap, 19 window counts match splits_frozen.json). Totals: A train 86261, B train 255418, val 8388, test_seen 21531, test_unseen 28651.
- 2026-12-12 15:50 PKT: splits_frozen.json added to splits/.
- 2026-12-12 16:30 PKT: src/preprocess.py run locally (.venv). Output checked: 13 inputs, 0 NaN, PM2.5 mean 80.34 / std 86.68 (fit on 151,200 Pakistani train rows, 111,850 observed), filled <=3h = 18,319, zero-imputed >3h in Pakistani train = 33,829 (22%), validation 16, test 0. scaler.json saved to splits/.
- 2026-12-12 20:25 PKT: common.py (windows, metrics) and baseline_persistence.py run locally. Output matches reference: 8388 validation windows equal to splits_frozen.json. Persistence MAE (all 3 cities): 56.85 / 59.41 / 36.44 at +6/+12/+24 h.
## Problems and fixes (2026-12-12)
1. **Pilot cell hung for 25+ minutes** (Kaggle, 6000-update pilot, model A). Normal run time is about 25 s.
   Cause: unknown. The session stalled; I stopped it. Not reproducible. Rerun with `python -u` finished in 25 s.
2. **After stopping, `/tmp/repo/src/train_gru.py` was not found.** Stopping restarted the session and /tmp was wiped.
   Fix: always run Cell 1 (clone + preprocess) first in every new session.
3. **No output appeared during the run.** `!python` buffers output until the program ends. Use `python -u` for live output.
4. **Running the Kaggle notebook in VS Code raised IndexError** (no /kaggle/input folder). Expected, not a bug. Reverted with `git restore`; the notebook is Kaggle-only.
5. **scaler.json was written to data/ instead of splits/** because one edit to preprocess.py was not saved. Fixed, stray copy deleted.
6. **.gitignore did not cover data/*.gz**; the 27 MB features file showed as untracked. Added `data/*.gz` and `.venv/` before committing.
7. **A commit contained only the deletion of an old notebook**, because a `git add` failed on a file that did not exist yet; pasted commands had also run together. Fixed by committing again, one command at a time.
8. **Local log timestamp was 11 minutes in the future** (16:30 written at 16:19). Corrected to real times.

## Findings from the Model B ladder (3 seeds, validation only)
See results/runs_noor.csv (Kaggle run, pushed as a76c2c0). Mean MAE at +6/+12/+24: base 33.60/35.29/36.12, +Huber 32.62/34.89/35.94, +weather 30.86/35.34/36.61, +indicator 30.89/34.68/36.38. Persistence 56.85/59.41/36.44. Weather helps at +6 h, not at +24 h; indicator adds nothing measurable; nothing beats persistence at +24 h.
- 2026-12-12 22:5x PKT: Model A ladder (12 runs, 3 seeds) run on Kaggle and pushed (a40a83a). Model A vs B, mean val MAE +6/+12/+24: A full 32.60/35.15/36.43, B full 30.89/34.68/36.38. B better than A in all 12 config x horizon cells (mostly at +6h, 1.3-2.4). "full" is best config in both. Weather helps at +6h, slightly hurts at +12/+24h in both scenarios. Indicator inconclusive. No GRU beats persistence at +24h (36.44).
9. **Logger rewrote old rows with last-digit float changes** (diff a76c2c0..a40a83a: 7 deleted lines, all from gru-B-full-s2). Cause: pandas' default CSV parser is not exact; changes are about 1e-15, no reported value affected. Fix: read_csv(..., float_precision="round_trip") in results_log.py.
## 2026-12-13 to 2026-12-14: models, ablations, reproducibility

**Done**
- Added `src/train.py` (GRU, LSTM, Transformer; extra configs `no_weather`, `mse`, and the combined loss `combo_x25/x50/x75/learn`); `train_gru.py` stays as the script that produced the 24-run GRU ladder.
- Ran and logged (validation only): Transformer and LSTM full config on A and B (12 runs), GRU remove-one ablations (12 runs), combined loss L = x*Huber + (1-x)*MSE with fixed and learned x (24 runs). Total 72 logged runs; see `docs/EXPERIMENTS.md`.
- Reproducibility checks: `gru-B-full-s0` gave identical MAE in the logged ladder run, a re-run of `train_gru.py` and a re-run of `train.py`; `transformer-B-full-s0` re-run was identical; the 24 combo runs re-run in a new session were identical.
- Added `src/run_experiments.py` (every experiment as a command group), `docs/FINAL_MODELS.md` (final models frozen before any test run), `src/baseline_test.py` and the `--final` flag of `train.py` (test evaluation, not yet run), and a reproduction guide in `README.md`.

**Findings**
- Best model on validation: Transformer on set B at +6 and +12 h; GRU best on set A. Best GRU config: full. Weather and Huber help most at +6 h; the missingness indicator is inconclusive. No mix of Huber and MSE beat pure Huber (learned weight about 0.73 on Huber). No model clearly beats persistence at +24 h.

**Problems and fixes**
- Pasted a shell command into a Kaggle Python cell (SyntaxError): shell commands need `!` or `subprocess`.
- Kaggle clone did not contain `train.py` (not yet pushed): committed and pushed, then re-ran Cell 1.
- First `git push` failed with "Could not resolve host" (network): retried.
- `git push` rejected (remote had the Kaggle result commits): `git pull --rebase`, then push.
- Combined-loss results were lost when the Kaggle session restarted (never pushed; `/tmp` is wiped): re-ran the group (identical numbers, as training is deterministic) and pushed immediately after.
- Comparison cell run before the runs had finished showed no combo rows: re-run after completion.
- A plain learnable loss weight would collapse to the smaller loss; used uncertainty weighting for the learned x and a fixed-x sweep as control.

## 2026-12-14 to 2026-12-15: final test, quantile model, failure analysis, dashboards, observation log

**Done**
- 2026-12-14: frozen models scored once on the test set (`--final`); `docs/EXPERIMENTS.md` E6; `src/make_tables.py` writes `results/summary_tables.md`.
- 2026-12-15 (post-hoc, declared in `docs/FINAL_MODELS.md` before running): quantile models (18 `-final` runs, group `quantile_final`): 80% intervals, Alert/Watch rules; E7. Failure analysis (`src/failure_analysis.py`, `docs/FAILURE_ANALYSIS.md`), E8.
- Replay dashboard: `src/build_dashboard.py` builds `dashboard/index.html` from the saved test predictions; it checks the saved targets against the dataset before building (0 disagreements).
- Observation log: `src/collect_observations.py` + `.github/workflows/collect.yml`, hourly on GitHub Actions, branch `observation-log`; first run and files checked (`docs/OBSERVATION_LOG.md`).
- Live dashboard: `src/serve.py` (local server, OpenAQ + Open-Meteo), `src/export_gru.py` (GRU weights to JSON), `dashboard/gru.js` (GRU in JavaScript), `dashboard/live_loader.js`, `src/build_live.py`. The JavaScript GRU was checked against PyTorch (max difference 3e-5 ug/m3, `src/check_gru.py`). Weights from 3 re-trained GRU set-B quantile seeds (validation MAE at +6 h 30.0 to 30.7, interval coverage 0.87 to 0.90, as in the earlier runs).

**Problems and fixes**
- OpenAQ API access was suspended; it was restored. We did not open another account or use a teammate's key to get around it; the collector was made rate-limit safe (10 monitors per city, call cap, stop on first refusal).
- First collector dry run used all 120 calls on Lahore alone (about 100 monitors); limited to the 10 most recently active monitors.
- `collect.yml` was saved in `.github/` instead of `.github/workflows/`; moved.
- An OpenAQ key was shown in a screenshot (regenerated; the new key is only a GitHub secret) and a Git token was printed in a Kaggle notebook by `git remote -v` (to be revoked and replaced by a secret-based one: confirm done). Keys must live only in GitHub and Kaggle secrets.
- `serve.py` printed harmless errors (`favicon.ico` request, a log-format bug); fixed.
- Live mode: Multan and Gujranwala returned no PM2.5 readings in the last 3 hours, so the dashboard shows "no reading" for them (nothing is filled in).
- Training results of the live-mode weights were not logged (`--no-log`), because they are the same configuration and seeds as the logged quantile runs.

**Limits**
- Live weather comes from the Open-Meteo forecast model, not ERA5 as in training; live PM2.5 is a mean of 10 monitors, not of all sensors as in the dataset.
