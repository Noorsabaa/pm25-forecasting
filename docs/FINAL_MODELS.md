# Frozen final models (written 2026-12-14, BEFORE any test-set evaluation)

These are the models and settings that will be scored once on the test set (Feb to Nov 2026; seen cities Lahore, Karachi, Peshawar and unseen cities Islamabad, Faisalabad, Multan, Gujranwala). Nothing below may be changed after the first test run; if a mistake is found, it is reported, not silently fixed.

| Model | Configuration | Training sets | Seeds |
|---|---|---|---|
| Persistence | none | none | none |
| Ridge regression | full features, alpha chosen on validation | A and B | none |
| GRU | full: Huber loss, weather inputs, missingness indicator | A and B | 0, 1, 2 |
| LSTM | full | A and B | 0, 1, 2 |
| Temporal Transformer | full | A and B | 0, 1, 2 |

- Training protocol unchanged from validation: 3,000 updates, best-validation checkpoint, cities sampled evenly, Adam lr 1e-3, batch 256, hidden 64, 2 layers, dropout 0.2.
- Because training is deterministic, the final runs retrain the same models as the validation runs (checked: identical numbers on re-run) and then score the test windows once with the best-validation checkpoint.
- Why the full configuration: it had the lowest three-horizon validation MAE for the GRU in both sets; the combined-loss and remove-one experiments gave no better option. The LSTM and Transformer were only run in the full configuration.
- Commands: `python src/baseline_test.py` and `python src/run_experiments.py --group final`. Outputs: `results/baselines_test.csv`, `results/runs_<name>.csv` (run ids ending `-final`), predictions in `results/predictions/`.
- Test metrics: MAE, RMSE, R2, extreme-event recall (target above 150 ug/m3) with event counts, by city, horizon and seen/unseen split.---

## Addendum (15 Dec 2026): post-hoc quantile models

Added AFTER the frozen list above was committed and AFTER the main test evaluation (14 Dec, 18 runs plus baselines, commit 6d41091).

**What is added.** The multi-quantile model (config `quantile`): pinball loss, outputs q10/q50/q90 for each horizon (+6, +12, +24 h). q50 is the point forecast and [q10, q90] is an 80% prediction interval. Architectures: GRU, LSTM, Transformer. Training sets: A and B. Seeds 0, 1, 2 (18 runs). Same inputs, windows, splits, scaler and training protocol as the frozen models.

**Why it is added.** The DL-06 brief asks for interval coverage if quantiles are used, and the dashboard needs a forecast interval and an alert level.

**What was decided on validation only.** The quantile models were trained and scored on the validation period first (18 runs, commit 2256db3). Validation median MAE was within about 1 ug/m3 of the Huber models, and interval coverage was 0.87-0.92 against a nominal 0.80. No decision about them was made from test data.

**Test scoring.** Run once with `python src/run_experiments.py --group quantile_final --who noor` (train.py --final, run_ids ending in `-final`). Predictions are saved in `results/predictions/`. These test results are labelled POST-HOC. They are reported next to the frozen results and do not change the frozen model list, the model ranking, or any earlier conclusion. If the quantile test results are unfavourable they are reported as they are.

**Not tuned.** No hyperparameters, thresholds or alert levels are chosen from the test set. Alert thresholds (median above 150, or q90 above 150) are fixed definitions, not fitted values.
