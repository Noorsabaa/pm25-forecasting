# Review answers (added 27 Dec 2026, post-hoc)

Numbers 1 to 3 come from `python src/answer_checks.py` (GRU, set B, mean forecast of 3 seeds, test period) unless marked validation. No model or setting was changed.

## 1. Why is persistence much better at 24 h than at 12 h?
PM2.5 has a daily cycle. The mean absolute change is 19.8 ug/m3 between hours 24 h apart, against 25.9 at 6 h and 31.6 at 12 h apart.
Latest-value persistence therefore compares different times of day at +6 and +12 h. A stronger baseline, the same hour on the previous day, should be reported beside it.

## 2. Why are test errors much lower than validation errors?
Errors on extreme hours (above 150) are about three times those on ordinary hours (41.5 against 13.3 at +6 h), and test has far fewer extreme hours (8% here, about 45% in validation).
Giving the test errors a 45% extreme mix raises MAE from about 13.6 to 26.0. Validation is about 31, so the mix explains much of the gap but not all of it. The rest has not been separated.

## 3. Why are peaks under-predicted?
Grouped by true value, the highest hours are under-predicted. This is expected of any uncertain forecast. Grouped by forecast value, the bias is small below 250 (within about 5) and positive above 250.
Huber loss test (validation, existing runs, GRU, recall above 150 at +6/+12/+24 h):

| Set | Huber | MSE |
|---|---|---|
| A | 0.825 / 0.823 / 0.831 | 0.838 / 0.835 / 0.841 |
| B | 0.854 / 0.813 / 0.822 | 0.852 / 0.838 / 0.838 |

MSE changes recall by -0.2 to +2.5 points and has higher MAE in 5 of 6 cases, so Huber is at most a small part of the cause. For catching peaks, the q90 alert rule already finds more of them, with more false alarms.
