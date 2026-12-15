# pm25-forecasting
CS 419 Deep Learning project DL-06: PM2.5 forecasting at +6/+12/+24 h.

## How to reproduce the results

All scores in `docs/EXPERIMENTS.md` can be regenerated from this repository. Training is deterministic for a fixed seed on the same hardware: re-runs of `gru-B-full-s0` (with `train_gru.py` and `train.py`) and of all 24 combined-loss runs gave identical numbers.

1. **Environment:** Python 3 with `numpy`, `pandas` and `torch` (a GPU is recommended; the runs were made on a Kaggle GPU). Install with `pip install numpy pandas torch`.
2. **Data (not stored in git):** put `pm25_model_input.csv` in `data/`. Check that its SHA-256 is
   `776ad06505efd3aaef2f92b48c007d7f5f32a3f48ef0885c60aab6cc1bb57987` (it was built from the download notebook's `pm25_dataset.csv`, SHA-256 `5b55eb3d...`, by `src/make_model_input.py`; see `docs/DATA_CARD.md`).
3. **Features:** `python src/preprocess.py` writes `data/pm25_features.csv.gz` and checks `splits/scaler.json`. The splits in `splits/splits_frozen.json` are frozen.
4. **Baselines (validation):** `python src/baseline_persistence.py` then `python src/baseline_ridge.py`.
5. **Neural runs (validation):** `python src/run_experiments.py --group ladder|arch|remove_one|combo --who <name>`; use `--dry-run` to print the commands. Each run appends to `results/runs_<name>.csv` with its `code_commit` and the data hash. A single run: `python src/train.py --model gru|lstm|transformer --scenario A|B --config full --seed 0`.
6. **Final test and quantile models:** `python src/run_experiments.py --group quantile_final` (post-hoc; see `docs/FINAL_MODELS.md`); each run with `--final` scores the test set once and saves `results/predictions/*-final.csv.gz`.
7. **Summary tables:** `python src/make_tables.py` writes `results/summary_tables.md`; see `docs/EXPERIMENTS.md` and `docs/FAILURE_ANALYSIS.md` (`python src/failure_analysis.py`).

## Dashboards
- **Replay (no internet needed):** `python src/build_dashboard.py` (default: Transformer, set B, mean of 3 seeds) writes `dashboard/index.html`; open it in a browser. It replays the test period with saved forecasts.
- **Live (needs an OpenAQ key):** train the GRU set-B quantile models and export the weights (`python src/export_gru.py checkpoints/gru-B-quantile-s{0,1,2}.pt --out dashboard/gru_weights.json`), run `python src/build_live.py`, then in PowerShell `$env:OPENAQ_API_KEY = Read-Host "Paste key"` and `python src/serve.py`, and open http://127.0.0.1:8000/dashboard/live.html. Never put the key in a file; run `Remove-Item Env:OPENAQ_API_KEY` afterwards. `python src/check_gru.py` checks the JavaScript GRU against PyTorch.

## Observation log
`src/collect_observations.py` collects real hourly readings (GitHub Actions, secret `OPENAQ_API_KEY`); see `docs/OBSERVATION_LOG.md`. Files are in `observations/`.

Limits: results can differ in the last digits on a different GPU or PyTorch version. The test set is not used by any of the steps above.