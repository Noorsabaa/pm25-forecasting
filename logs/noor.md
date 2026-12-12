# Noor's log
- 2026-12-12 15:18 PKT: Kaggle dataset pm2.5_forecasting uploaded. 01_data_check passed: sha256 776ad065..., shape (644326, 14), 68 spikes removed, role/use counts match the frozen splits.
- 2026-12-12 15:45 PKT: 02_splits_check passed (hash, roles, boundaries, no overlap, 19 window counts match splits_frozen.json). Totals: A train 86261, B train 255418, val 8388, test_seen 21531, test_unseen 28651.
- 2026-12-12 15:50 PKT: splits_frozen.json added to splits/.
- 2026-12-12 16:30 PKT: src/preprocess.py run locally (.venv). Output checked: 13 inputs, 0 NaN, PM2.5 mean 80.34 / std 86.68 (fit on 151,200 Pakistani train rows, 111,850 observed), filled <=3h = 18,319, zero-imputed >3h in Pakistani train = 33,829 (22%), validation 16, test 0. scaler.json saved to splits/.