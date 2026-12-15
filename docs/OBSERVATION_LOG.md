# Supplementary local observation log (DL-06)

The handout asks for a small log of our own real readings, kept apart from the training data. This log is not used for training, validation or test scoring.

## What is collected
A script, `src/collect_observations.py`, runs every hour on GitHub Actions (`.github/workflows/collect.yml`, cron `7 * * * *`, plus manual runs). For each of seven Pakistani cities (Lahore, Karachi, Peshawar, Islamabad, Faisalabad, Multan, Gujranwala) it records:

- **PM2.5:** OpenAQ v3. It finds PM2.5 monitors within 25 km of the city centre, keeps the 10 most recently active ones (a monitor whose last report is older than 3 hours is skipped), reads each sensor's latest value, and logs only readings at most 3 hours old.
- **Weather:** Open-Meteo current conditions at the city centre (temperature, humidity, wind speed and direction, precipitation, surface pressure).

## Files
They are written to the separate branch `observation-log` (so the hourly commits do not touch `main`) and copied into `main` under `observations/` at submission:

| File | Content |
|---|---|
| `readings_raw.csv` | one row per sensor reading: collected_utc, city, location_id, sensor_id, reading_utc, value_ugm3 (a reading seen again in a later run is not written twice) |
| `weather_log.csv` | collected_utc, city, weather_time_utc and the six weather variables |
| `collector_runs.csv` | one row per city per run: status, number of sensors, number of new readings, weather status, note. Failures and skipped cities are recorded here |

## Rules that keep it honest
- Only values returned by the services are written, with the time we asked. Nothing is estimated, interpolated or filled.
- If a call fails, the failure is logged in `collector_runs.csv` and no reading is written for that city and hour. Gaps in the log are therefore real gaps (a failed run, a late GitHub schedule, or a monitor that did not report).
- The OpenAQ key is stored only as the GitHub secret `OPENAQ_API_KEY` and read from an environment variable. It is never written to a file or a log.
- Rate-limit safety: about 75 OpenAQ calls per run (hard cap 100), 1.5 s between calls, and the run stops at the first 401, 403 or 429 answer without retrying.

## Limits
- It is a sample of each city's network (10 monitors), not the average over all sensors used to build the dataset, so values are not directly comparable hour by hour with the dataset's city mean.
- The log started on 15 December 2026 and covers about two weeks at submission. It is too short for any statistical conclusion; it documents that the pipeline works on real, current data.
- Some cities report few current readings (for example Multan and Gujranwala often returned none in the live dashboard test).

## Use in the project
The live dashboard (`dashboard/live.html`, served by `src/serve.py`) uses the same OpenAQ and Open-Meteo sources, but it fetches its own data on demand and does not read this log.
