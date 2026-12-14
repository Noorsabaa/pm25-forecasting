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
- Test metrics: MAE, RMSE, R2, extreme-event recall (target above 150 ug/m3) with event counts, by city, horizon and seen/unseen split.