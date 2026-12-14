# Data audit report

Data: `pm25_model_input.csv` | rows 644,326 | sha256 `776ad06505efd3aa...`

- **PASS** - duplicate (city, time) rows: 0
- **PASS** - breaks in the hourly grid: 0
- **PASS** - pm25 empty <=> pm25_missing=1 <=> (n_sensors=0 or spike_removed=1)
- **PASS** - 0 hours above 1000 ug/m3 (max 1000; by city {}). These are sensor spikes or saturation. Proposed rule: set them to missing in your own preprocessing.
- **PASS** - negative values: 0; exact zeros: 364 (kept)
- **PASS** - missing weather values: 0
- **PASS** - Lahore: temperature peaks at 14.0 local time (expected 12-16), so weather and PM2.5 timestamps line up
- **PASS** - Karachi: temperature peaks at 14.0 local time (expected 12-16), so weather and PM2.5 timestamps line up
- **PASS** - Delhi: temperature peaks at 14.5 local time (expected 12-16), so weather and PM2.5 timestamps line up
- **PASS** - Dhaka: temperature peaks at 14.0 local time (expected 12-16), so weather and PM2.5 timestamps line up
- **PASS** - Kathmandu: temperature peaks at 12.8 local time (expected 12-16), so weather and PM2.5 timestamps line up
- **WARN** - Mean sensors behind each city-hour jumps from about 1 (up to 2024) to many in 2025-26: Dhaka (1.0->4.3), Faisalabad (none->17.8), Gujranwala (none->8.7), Islamabad (1.4->8.0), Karachi (1.1->11.4), Kathmandu (1.8->19.0), Lahore (1.2->29.2), Multan (none->6.0), Mumbai (5.1->30.4), Peshawar (1.0->8.6). Training years are mostly single-site data; validation and test are multi-sensor averages. Report this as a threat to validity.
- **PASS** - sufficiency thresholds (>= {'train': 5000, 'validation': 1000, 'test': 2000}) met by every city/split: True
- **INFO** - usable windows: Model A train 86,261; Model B train 255,418; validation 8,388; test seen 21,531; test unseen 28,651
- **WARN** - Too few extreme events in the test period to measure recall for: Karachi (18), Islamabad (6). Report counts next to recall; do not change the 150 threshold because of this.
- **WARN** - Validation (Oct-Jan) is smog season: 45% of its targets exceed 150, against 7% for the same three cities in the Feb-Nov test period. Choosing checkpoints on validation favours smog-season skill; report metrics by season.