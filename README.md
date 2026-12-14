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
6. **Summary tables:** see `docs/EXPERIMENTS.md`.

Limits: results can differ in the last digits on a different GPU or PyTorch version. The test set is not used by any of the steps above.