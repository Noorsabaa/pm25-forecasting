# Experiment log: DL-06 PM2.5 forecasting (interim, validation only)

Every experiment run so far, the script and command that produced it, the code commit, and the results. Per-run metrics (MAE, RMSE, R2, extreme-event recall, per city and horizon) are in `results/runs_noor.csv`; each row records `run_id`, `code_commit`, `logged_utc`, `data_sha256` and notes. **All scores are validation scores (2025-10-01 to 2026-01-31, Lahore, Karachi, Peshawar). The test set has not been used.**

## 1. Common setup
- Data: `pm25_model_input.csv`, SHA-256 `776ad06505efd3aaef2f92b48c007d7f5f32a3f48ef0885c60aab6cc1bb57987`; features built by `src/preprocess.py` (13 features per hour, scaler fitted on Pakistani training rows only).
- Splits: `splits/splits_frozen.json` (train to 2025-09-30; validation 2025-10-01 to 2026-01-31; test from 2026-02-01, untouched).
- Windows: 72 input hours (at least 75% observed), targets at +6, +12, +24 h.
- Training sets: **A** = Lahore, Karachi, Peshawar; **B** = A plus six international cities.
- Protocol for every run: Adam, lr 1e-3, batch 256, 3,000 updates, validation every 250 updates, best-validation checkpoint kept, cities sampled evenly, hidden 64, 2 layers, dropout 0.2, **3 seeds (0, 1, 2)**. Huber delta 1.0 on standardised PM2.5.
- Metric below: validation MAE (ug/m3), mean of 3 seeds, at +6 / +12 / +24 h.

## 2. Which script produced which runs
| Script | Used for |
|---|---|
| `src/baseline_persistence.py`, `src/baseline_ridge.py` | Baselines |
| `src/train_gru.py` | The original GRU-only script: the 24-run GRU ladder (E2) |
| `src/train.py` | Generalised script (`--model gru / lstm / transformer`, extra configs): E3, E4, E5 |
| `src/run_experiments.py` | Holds the exact command of every group below (`--group ladder / arch / remove_one / combo`) |

`train.py` was checked against `train_gru.py` (section 6): same GRU, same numbers.

## 3. Experiments
| ID | What | Script | Runs | Code commit(s) | Date |
|---|---|---|---|---|---|
| E1 | Persistence, ridge regression | baseline scripts | no training | see `results/` | 12 Dec |
| E2 | GRU ladder: base (MSE), + Huber, + weather, + missingness indicator (full); A and B | `train_gru.py` | 24 | `1021b9e`, `c65b26d` | 12 Dec |
| E3 | Remove-one ablations on the full GRU: no weather, MSE instead of Huber; A and B | `train.py` | 12 | `990c584` | 13 Dec |
| E4 | Architectures in the full configuration: Transformer, LSTM; A and B | `train.py` | 12 | `1a09fd6` | 13 Dec |
| E5 | Combined loss L = x*Huber + (1-x)*MSE: x = 0.25, 0.5, 0.75, and learned x; A and B | `train.py` | 24 | see `code_commit` column | 14 Dec |

Total: 72 logged runs. Reproduce any group with `python src/run_experiments.py --group <name> --who noor` after `python src/preprocess.py`.

## 4. Results
**Baselines**

| Model | Set | +6 h | +12 h | +24 h |
|---|---|---|---|---|
| Persistence | none | 56.85 | 59.41 | 36.44 |
| Ridge (full features) | A | 38.10 | 36.60 | 36.57 |
| Ridge (full features) | B | 38.74 | 36.61 | 36.84 |

**E2 and E3: GRU configurations**

| Config (loss, weather, indicator) | A: +6 / +12 / +24 | B: +6 / +12 / +24 |
|---|---|---|
| base (MSE, no, no) | 35.18 / 35.77 / 36.90 | 33.60 / 35.29 / 36.12 |
| + Huber (Huber, no, no) | 33.91 / 35.70 / 36.68 | 32.62 / 34.89 / 35.94 |
| + weather (Huber, yes, no) = full minus indicator | 33.26 / 36.31 / 36.95 | 30.86 / 35.34 / 36.61 |
| **full (Huber, yes, yes)** | **32.60 / 35.15 / 36.43** | **30.89 / 34.68 / 36.38** |
| full minus weather (`no_weather`) | 34.43 / 36.57 / 36.75 | 33.07 / 35.16 / 35.95 |
| full with MSE (`mse`) | 34.06 / 36.27 / 37.14 | 32.53 / 35.36 / 36.23 |

**E4: architectures (full configuration)**

| Model | A: +6 / +12 / +24 | B: +6 / +12 / +24 |
|---|---|---|
| GRU | 32.60 / 35.15 / 36.43 | 30.89 / 34.68 / 36.38 |
| LSTM | 34.93 / 36.96 / 37.01 | 32.14 / 35.02 / 36.47 |
| Transformer | 33.90 / 36.67 / 38.00 | 29.27 / 32.32 / 36.16 |

**E5: combined loss (full inputs)**

| Loss | A: +6 / +12 / +24 | B: +6 / +12 / +24 |
|---|---|---|
| MSE only (x = 0) | 34.06 / 36.27 / 37.14 | 32.53 / 35.36 / 36.23 |
| x = 0.25 | 33.89 / 36.13 / 37.05 | 32.31 / 35.26 / 36.25 |
| x = 0.50 | 33.56 / 35.84 / 36.95 | 31.14 / 35.15 / 36.85 |
| x = 0.75 | 33.21 / 35.52 / 36.79 | 31.87 / 35.02 / 36.33 |
| Learned x | 33.21 / 35.90 / 37.11 | 31.07 / 35.54 / 36.46 |
| Huber only (x = 1) = full | 32.60 / 35.15 / 36.43 | 30.89 / 34.68 / 36.38 |

Learned x (weight on Huber) at the best checkpoint: A 0.717 to 0.725, B 0.743 to 0.753 (from the `notes` column). The learned weight uses uncertainty weighting (a plain learnable x trained on the same loss would collapse to the smaller loss).

## 5. Findings
- All neural models beat both baselines at +6 h. At +24 h no model clearly beats persistence (36.44).
- Best model: Transformer on set B at +6 and +12 h; GRU is best on set A.
- Best configuration for the GRU: full (Huber + weather + indicator), lowest three-horizon mean in both sets. Weather helps most (about 1.8 to 2.2 at +6 h); Huber helps about 1.5 at +6 h and 1 at +12 h; the indicator is inconclusive (changes mostly within seed noise).
- Combined loss: no mix beats pure Huber; the learned weight stays near 0.73.
- Training set B lowers the +6 h error for every model (GRU 1.7, LSTM 2.8, Transformer 4.6). Whether it helps unseen cities needs the test set.
- Caveats: validation is smog season; the best checkpoint is chosen on validation, so scores are somewhat optimistic; seed standard deviation is about 0.1 to 2.2, so differences below about 1 are not reliable. The Transformer and LSTM were run only in the full configuration; learning rate, width and update count were not tuned.

## 6. Reproducibility
- Seeds, data hash, frozen splits, commands (`run_experiments.py`) and per-run `code_commit` are all in the repo. The data file itself is not in the repo (git-ignored); check its SHA-256 against the value above.
- Equivalence check (14 Dec, Kaggle GPU): `gru-B-full-s0` gave **identical** validation MAE (30.528 / 33.976 / 36.199 at +6 / +12 / +24 h) in (a) the logged ladder run, (b) a re-run of `train_gru.py` and (c) a re-run of `train.py`. The Transformer behaves the same: `transformer-B-full-s0` re-run on 14 Dec gave 29.658 / 32.16 / 36.342, identical to the logged run. A fixed seed reproduces the numbers on the same hardware; a different GPU or PyTorch version may change the last digits.
- Re-running a run replaces its rows in the results file (same `run_id`), so it never duplicates.
- Environment: Kaggle GPU session; runs from 14 Dec on also log the PyTorch version and device in `notes`.

## 7. Not done yet
Test-set evaluation (once, after freezing), failure analysis, local observation log, teammate replication, Transformer and LSTM ablations beyond the full configuration, dashboard prototype (6-, 12- and 24-hour forecasts), final report.---

## E6. Final test evaluation of the frozen models (run once, 14 Dec 2026)

Models: persistence, ridge, and GRU / LSTM / Transformer with config `full`, trained on set A (Pakistan) and set B (Pakistan + international), seeds 0-2, as listed in `docs/FINAL_MODELS.md` (frozen before the test set was scored). Command: `python src/run_experiments.py --group final --who noor`. Predictions: `results/predictions/*-final.csv.gz`. Baselines: `src/baseline_test.py` -> `results/baselines_test.csv`. Full tables (mean +- std over seeds): `results/summary_tables.md`, generated by `python src/make_tables.py`.

Findings (test MAE, ug/m3, mean of 3 seeds, +6 / +12 / +24 h):

- Persistence: seen 23.56 / 27.25 / 17.82; unseen 27.50 / 34.82 / 21.38. Ridge (set B): seen 17.22 / 17.34 / 16.86; unseen 19.71 / 19.86 / 19.77.
- Best on seen cities: GRU B at +6 h (13.94) and LSTM B at +12 h (15.34). Best on unseen cities: Transformer B (17.09 / 18.48 / 19.67).
- Set B beats set A on unseen cities for every architecture. The largest gain is the Transformer at +6 h (19.92 -> 17.09), which also has the largest seed spread (std up to 3.8).
- The validation ranking is only partly kept: the Transformer was best on validation set B, but on test the GRU and LSTM are best on seen cities and the Transformer only on unseen cities. Differences between neural models of about 1 ug/m3 are within seed noise.
- Test errors are much lower than validation errors because the test period (Feb-Nov 2026) has far fewer pollution extremes (~7% of targets above 150) than the validation smog season (~45%). Validation and test MAE must not be compared as if they measured the same difficulty.

## E7. Multi-quantile (pinball) models

Outputs q10 / q50 / q90 per horizon. q50 is the point forecast; [q10, q90] is an 80% interval. Three architectures x sets A, B x seeds 0-2 = 18 runs.

Validation (commit 2256db3): median MAE within about 1 ug/m3 of the Huber models; interval coverage 0.87-0.92 against a nominal 0.80 (intervals 130-180 ug/m3 wide); extreme-event recall 0.80-0.86 for the median rule and 0.98-0.99 for the q90 rule.

Post-hoc test (15 Dec 2026, declared in the addendum of `docs/FINAL_MODELS.md` before scoring; `--group quantile_final`; commit cc51e80). Not used to choose anything.

- Median MAE is equal to or slightly below the Huber models (for example GRU B at +6 h: 13.64 seen, 16.62 unseen, against 13.94 and 17.37). The difference is within seed noise, so the result is "no loss of accuracy", not "better".
- Coverage of the 80% interval is 0.81-0.91 on test. Set B is closest to nominal (0.81-0.85) and has narrower intervals than set A.
- Alert rules (extreme = above 150 ug/m3; test base rate ~7%):
  - median above 150: recall 0.60-0.76, precision 0.77-0.84;
  - q90 above 150: recall 0.93-0.98, precision 0.41-0.57.
  The q90 rule finds almost every extreme event but about half of its alerts are false alarms. The median rule misses more events but is more reliable when it alerts. The dashboard shows both.

Full tables: `results/summary_tables.md`.

## E8. Failure analysis (test set, set B, seed-averaged)

Method and numbers: `docs/FAILURE_ANALYSIS.md` (script `src/failure_analysis.py`, outputs `results/failure_analysis/`). Main points: extreme events are under-predicted (recall 0.62-0.74, mean error -18 to -43 ug/m3) because forecasts shrink toward the mean; errors are largest for extremes, for unseen cities, for longer horizons, and in Feb / Oct / Nov; hours with a single sensor are much worse on seen cities, but this is confounded with time and city (see the `count` column in `by_sensor_regime.csv`).

## Limitations

- Test windows are all at least 95% observed, so robustness to missing inputs was only measured on validation, not on test.
- Hyperparameters were not tuned (one setting: hidden 64, 2 layers, dropout 0.2, 3,000 updates). Results are therefore for a fixed, reasonable setting, and architecture differences below about 1 ug/m3 should not be read as real.
- The weather inputs are ERA5 reanalysis values, not forecasts. A deployed system would need a weather forecast source in their place.
- The supplementary local observation log is a separate record (`docs/OBSERVATION_LOG.md`, when started) and is not used for training or scoring.
