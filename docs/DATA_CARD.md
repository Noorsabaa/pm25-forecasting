# Data card: DL-06 PM2.5 forecasting dataset

**File:** `pm25_model_input.csv` (644,326 rows, 14 columns, one row per city-hour)
**SHA-256:** `776ad06505efd3aaef2f92b48c007d7f5f32a3f48ef0885c60aab6cc1bb57987`
**Built from:** the download notebook's `pm25_dataset.csv` (SHA-256 `5b55eb3d...`) by `src/make_model_input.py`.
**Coverage:** 13 cities, 2020-01-01 to 2026-11-30, hourly, UTC (`time_utc` is hour-ending). 504,218 hours have an observed PM2.5 value.

## Sources
| Variable | Source | Notes |
|---|---|---|
| `pm25`, `n_sensors` | OpenAQ v3 API | Hourly mean over all sensors reporting in the city that hour; `n_sensors` is the count. |
| Weather (6 columns) | Open-Meteo ERA5 archive | Reanalysis, not station data and not a forecast. Cite Copernicus ERA5. |

Check each data provider's licence and attribution terms before redistributing the file.

## Columns
| Column | Meaning |
|---|---|
| `city` | One of 13 cities |
| `role` | `train_pk`, `test_pk` or `international`. Bookkeeping only; never a model input |
| `use` | `train`, `train_model_B`, `validation`, `test_seen`, `test_unseen`, `history_only`, `unused`. Bookkeeping only; never a model input |
| `time_utc` | Hour-ending timestamp, UTC |
| `pm25` | PM2.5 in ug/m3; empty when missing |
| `pm25_missing` | 1 if no valid PM2.5 for that hour |
| `n_sensors` | Number of sensors averaged |
| `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `wind_direction_10m`, `precipitation`, `surface_pressure` | ERA5 weather |
| `spike_removed` | 1 if a PM2.5 reading above 1,000 ug/m3 was set to missing |

## Curation steps (all scripted)
1. Hourly grid made complete for every city; missing hours kept as rows with `pm25_missing = 1`.
2. 68 hours above 1,000 ug/m3 set to missing and flagged (all outside Pakistan).
3. Constant column `weather_missing` dropped.
4. At model time (`src/preprocess.py`): forward-fill up to 3 hours inside a city block, else 0 after scaling; `obs` indicator added; scaler fitted on Pakistani training rows only.

## Known issues
- Sensor network: about 1 sensor per hour until mid-2025, then 10-45 by 2026.
- Validation period (Oct 2025 to Jan 2026) is smog season; test (Feb to Nov 2026) is not.
- Ahmedabad and Amritsar have no observed hours in 2023-24; the four unseen test cities start in 2025.
- Few test events above 150 ug/m3 in Islamabad and Karachi, so per-city extreme-event recall is unreliable there.
- Weather is ERA5, so deployment would need a weather forecast instead.
- A label-only count of test targets above 150 ug/m3 was made before freezing; nothing was tuned from it.

## Reproduce
`python src/make_model_input.py --src data/pm25_dataset.csv` then `python data_audit/audit.py --data data/pm25_model_input.csv` (writes `data_audit/outputs/` and `splits/splits_proposed.json`, never the frozen file unless `--freeze` is given).