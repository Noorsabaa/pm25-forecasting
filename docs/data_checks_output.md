# Data and splits checks (run on Kaggle, 2026-12-12)

Dataset file: pm25_model_input.csv. Splits file: splits_frozen.json.
Code: notebooks/01_data_and_splits_check.ipynb (outputs are not stored in the notebook, they are copied here).

## Check 01: the Kaggle copy is the file the splits were frozen on
```
sha256: 776ad06505efd3aaef2f92b48c007d7f5f32a3f48ef0885c60aab6cc1bb57987
shape: (644326, 14)
cities: 13 | first: 2020-01-01T01:00:00Z | last: 2026-12-01T00:00:00Z
pm25 > 1000: 0 | spike_removed: 68
role           use
international  train_model_B    302397
               unused            61344
test_pk        history_only      69625
               test_unseen       29088
train_pk       test_seen         21816
               train            151200
               validation         8856
```

## Check 02: splits_frozen.json recomputed from the data
```
1. data hash matches splits file: True
2. row count matches: True
3. city roles match: True
4. all blocks inside boundaries: True
5. no overlap between train, validation and test (per city): True
6. usable-window counts differing from the file: none (19 city|use blocks checked)
7. totals: Model A train 86261 | Model B train 255418 | validation 8388 | test_seen 21531 | test_unseen 28651
```