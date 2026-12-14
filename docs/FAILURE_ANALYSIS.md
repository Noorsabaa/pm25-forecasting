# Failure analysis of the final models (test set, written 2026-12-14)

Source: `results/predictions/*-final.csv.gz` (18 runs: GRU, LSTM, Transformer; full configuration; seeds 0 to 2), analysed with `src/failure_analysis.py` (tables in `results/failure_analysis/`). Forecasts are averaged over the 3 seeds for each architecture and training set, so these are small ensembles and slightly better than single runs. The tables below are for training set B. Extreme event = true PM2.5 above 150 ug/m3. Nothing here changed a model or a setting.

## 1. Extreme events are under-predicted
| Cities | Horizon | Events | Recall (GRU / LSTM / Transformer) | Mean error on extremes (GRU / LSTM / Transformer) |
|---|---|---|---|---|
| Seen | +6 h | 1,414 | 0.71 / 0.73 / 0.70 | -18 / -18 / -22 |
| Seen | +24 h | 1,444 | 0.62 / 0.65 / 0.65 | -34 / -30 / -30 |
| Unseen | +6 h | 2,694 | 0.72 / 0.74 / 0.73 | -26 / -25 / -26 |
| Unseen | +24 h | 2,724 | 0.66 / 0.69 / 0.68 | -43 / -40 / -38 |

- Roughly 3 in 10 extreme hours are missed at +6 h and about 3.5 in 10 at +24 h, and forecasts on extreme hours are 18 to 43 ug/m3 too low.
- Errors on extreme hours (MAE 34 to 56) are three to four times the errors on ordinary hours (12 to 16), and they are worse on unseen cities and at longer horizons.
- The LSTM has the best recall at longer horizons; differences between the three architectures are small.

## 2. Forecasts shrink toward the average (bias by true level, GRU, +6 h)
| True PM2.5 | Hours | Mean true | Mean forecast | Bias |
|---|---|---|---|---|
| 0-25 | 8,737 | 18.7 | 28.9 | +10.2 |
| 25-50 | 20,165 | 36.2 | 40.4 | +4.2 |
| 50-100 | 13,190 | 68.7 | 65.0 | -3.8 |
| 100-150 | 3,982 | 121.6 | 109.3 | -12.4 |
| 150-250 | 3,245 | 190.3 | 173.3 | -17.0 |
| 250+ | 863 | 299.5 | 251.8 | -47.7 |

Clean air is over-predicted and pollution peaks are under-predicted, the usual pull toward the mean. A plausible contributor is the Huber loss, which limits the pull of large errors (it improved MAE in the ablations); this is a hypothesis we have not tested. A quantile or tail-weighted loss is the natural next experiment.

## 3. Error follows the season
GRU, set B, +6 h, MAE by month (seen / unseen): February 20.5 / 25.9; March 15.2 / 17.5; June 8.9 / 11.0; August 7.4 / 10.7; October 17.8 / 20.6; November 25.1 / 32.8. Errors are highest in the smog months (February, October, November) and lowest in summer, tracking the pollution level. Unseen cities are worse in every month (by about 2 to 8 ug/m3).

## 4. Sensor regime: unclear
GRU, set B, +6 h, MAE by sensors averaged per hour (1 / 2-9 / 10+): seen cities 42.8 / 11.4 / 14.1; unseen cities 14.0 / 18.7 / 15.4. On the seen cities, hours with a single sensor are about four times worse, and the Transformer is hurt less (33.9). On unseen cities there is no such pattern. Because sensor count is tangled up with city, period and season, we do not draw a causal conclusion; the number of windows per regime is in `by_sensor_regime.csv`.

## 5. Missing inputs: not testable on the test set
Every test window has at least 95% of its 72 input hours observed (only the 95-100% bin is populated), so test performance says nothing about robustness to missing inputs; the missingness indicator mattered only in training. A fair check would mask random input hours in the test windows and re-score; we have not done this.

## 6. Limits and what to do next
- One test period (February to November 2026) and four unseen cities, so conclusions about generalisation are limited.
- Test forecasts use ERA5 weather (reanalysis), which is better than a real forecast would be.
- Next experiments: a quantile or tail-weighted loss for the peaks; masking inputs to test missing-data robustness; per-city extreme recall (see `extreme_by_city.csv`).