"""src/collect_observations.py -- supplementary observation log (real readings only, one snapshot per run).

Each run, for each of 7 Pakistani cities:
  1. OpenAQ v3: find PM2.5 monitors within 25 km of the city centre, read each sensor's latest value
  2. Open-Meteo: current weather at the city centre
and appends what the services returned, with the time we asked. Nothing is ever estimated or filled in:
if a call fails, the failure is written to collector_runs.csv and no reading is written.

Files written to --out-dir (default observations/):
  readings_raw.csv    one row per sensor reading: collected_utc, city, location_id, sensor_id, reading_utc, value_ugm3
                      (a reading seen again in a later run is not written twice)
  weather_log.csv     collected_utc, city, weather_time_utc, temperature_2m, relative_humidity_2m, wind_speed_10m (km/h),
                      wind_direction_10m, precipitation, surface_pressure
  collector_runs.csv  collected_utc, city, openaq_status, n_pm25_sensors, n_readings_new, weather_status, note

The OpenAQ key is read from the environment variable OPENAQ_API_KEY (never written to any file).
    python src/collect_observations.py                 # run once
    python src/collect_observations.py --dry-run       # call the APIs, print a summary, write nothing
"""
import argparse, csv, os, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests

CITIES = {  # name: (latitude, longitude) of the city centre
    "Lahore": (31.5497, 74.3436), "Karachi": (24.8607, 67.0011), "Peshawar": (34.0151, 71.5249),
    "Islamabad": (33.6844, 73.0479), "Faisalabad": (31.4504, 73.1350), "Multan": (30.1575, 71.5249),
    "Gujranwala": (32.1877, 74.1945),
}
OPENAQ = "https://api.openaq.org/v3"
PM25_PARAMETER_ID = 2
RADIUS_M = 25000          # the API maximum
MAX_AGE_H = 3             # a "latest" value older than this is not logged (the sensor is not reporting now)
WX_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", "precipitation", "surface_pressure"]
PAUSE = 1.5               # seconds between OpenAQ calls (stays well under the 60 per minute limit)
N_LOCATIONS = 10          # per city: read only the 10 most recently active monitors (Lahore alone has ~100)
MAX_CALLS = 100           # hard cap on OpenAQ calls per run; normal use is at most 7 x (1 + 10) = 77


class StopRun(Exception):
    """OpenAQ refused or throttled us: stop the whole run at once, do not retry, do not hammer."""


CALLS = {"openaq": 0}


def get(url, params=None, headers=None, tries=3):
    """GET with retries for network errors only; returns parsed JSON or raises. (Tests replace this function.)
    OpenAQ calls are counted and capped. A 401/403/429 from OpenAQ raises StopRun at once (no retry)."""
    is_oaq = url.startswith(OPENAQ)
    if is_oaq:
        if CALLS["openaq"] >= MAX_CALLS:
            raise StopRun(f"call cap of {MAX_CALLS} reached")
        CALLS["openaq"] += 1
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=30)
            if is_oaq and r.status_code in (401, 403, 429):
                raise StopRun(f"OpenAQ answered HTTP {r.status_code}; stopping this run")
            if is_oaq:   # respect the limit headers when OpenAQ sends them
                rem, reset = r.headers.get("x-ratelimit-remaining"), r.headers.get("x-ratelimit-reset")
                if rem is not None and rem.isdigit() and int(rem) <= 3:
                    time.sleep(min(int(reset), 65) + 1 if reset and reset.isdigit() else 30)
            r.raise_for_status()
            return r.json()
        except StopRun:
            raise
        except Exception as e:  # noqa: BLE001
            last = e; time.sleep(3 * (k + 1))
    raise last


def parse_utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)


def last_seen(loc):
    d = (loc.get("datetimeLast") or {}).get("utc")
    try:
        return parse_utc(d) if d else None
    except Exception:  # noqa: BLE001
        return None


def pm25_sensors(locations_json, now=None, n_locations=N_LOCATIONS):
    """-> {sensor_id: location_id}: PM2.5 sensors of the n most recently active locations in an OpenAQ /locations response.
    Locations whose last report is older than MAX_AGE_H are skipped (when OpenAQ tells us the time)."""
    cands = []
    for loc in locations_json.get("results", []):
        ids = [s["id"] for s in (loc.get("sensors") or []) if (s.get("parameter") or {}).get("id") == PM25_PARAMETER_ID]
        if not ids:
            continue
        seen = last_seen(loc)
        if now is not None and seen is not None and now - seen > timedelta(hours=MAX_AGE_H):
            continue
        cands.append((seen or datetime.min.replace(tzinfo=timezone.utc), loc["id"], ids))
    cands.sort(key=lambda c: c[0], reverse=True)
    return {sid: lid for _, lid, ids in cands[:n_locations] for sid in ids}


def read_city(city, lat, lon, key, now):
    """-> (status, n_sensors, readings[list of dict])"""
    hdr = {"X-API-Key": key}
    locs = get(f"{OPENAQ}/locations", {"coordinates": f"{lat},{lon}", "radius": RADIUS_M, "parameters_id": PM25_PARAMETER_ID, "limit": 1000}, hdr)
    time.sleep(PAUSE)
    sensors = pm25_sensors(locs, now)
    if not sensors:
        return "no_pm25_sensors", 0, []
    readings = []
    for loc_id in sorted(set(sensors.values())):
        lat_json = get(f"{OPENAQ}/locations/{loc_id}/latest", {"limit": 1000}, hdr)
        time.sleep(PAUSE)
        for r in lat_json.get("results", []):
            sid = r.get("sensorsId")
            if sid not in sensors or r.get("value") is None:
                continue
            t = parse_utc(r["datetime"]["utc"])
            if now - t > timedelta(hours=MAX_AGE_H) or t > now + timedelta(minutes=5):
                continue
            readings.append(dict(city=city, location_id=loc_id, sensor_id=sid, reading_utc=t.strftime("%Y-%m-%dT%H:%M:%SZ"), value_ugm3=r["value"]))
    return "ok", len(sensors), readings


def read_weather(lat, lon):
    j = get("https://api.open-meteo.com/v1/forecast", {"latitude": lat, "longitude": lon, "current": ",".join(WX_VARS), "timezone": "GMT", "wind_speed_unit": "kmh"})
    c = j["current"]
    return dict(weather_time_utc=c["time"] + ":00Z" if len(c["time"]) == 16 else c["time"], **{v: c.get(v) for v in WX_VARS})


def append(path, fields, rows):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def existing_keys(path):
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["sensor_id"], r["reading_utc"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="observations")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        sys.exit("OPENAQ_API_KEY is not set (set it in the environment; never put it in a file).")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc); stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    seen = existing_keys(out / "readings_raw.csv")
    all_new, wx_rows, run_rows = [], [], []
    stopped = ""
    for city, (lat, lon) in CITIES.items():
        status, n_s, new, note, wstat = "error", 0, [], "", "error"
        if stopped:
            status, note = "skipped", stopped
        try:
            if stopped:
                raise RuntimeError("skipped")
            status, n_s, rd = read_city(city, lat, lon, key, now)
            for r in rd:
                if (str(r["sensor_id"]), r["reading_utc"]) in seen:
                    continue
                seen.add((str(r["sensor_id"]), r["reading_utc"]))
                new.append(dict(collected_utc=stamp, **r))
        except StopRun as e:
            stopped = "run stopped: " + str(e); status, note = "stopped", stopped
        except Exception as e:  # noqa: BLE001
            if str(e) != "skipped":
                note = ("openaq: " + str(e))[:200].replace(os.environ["OPENAQ_API_KEY"], "***")
        try:
            wx = read_weather(lat, lon); wx_rows.append(dict(collected_utc=stamp, city=city, **wx)); wstat = "ok"
        except Exception as e:  # noqa: BLE001
            note += (" | weather: " + str(e))[:200]
        all_new += new
        run_rows.append(dict(collected_utc=stamp, city=city, openaq_status=status, n_pm25_sensors=n_s, n_readings_new=len(new), weather_status=wstat, note=note.strip()))
        print(f"{city:11s} openaq={status:15s} sensors={n_s:3d} new_readings={len(new):3d} weather={wstat}" + (f"  {note}" if note else ""))
    if a.dry_run:
        print(f"dry run: nothing written ({CALLS['openaq']} OpenAQ calls)"); return
    append(out / "readings_raw.csv", ["collected_utc", "city", "location_id", "sensor_id", "reading_utc", "value_ugm3"], all_new)
    append(out / "weather_log.csv", ["collected_utc", "city", "weather_time_utc"] + WX_VARS, wx_rows)
    append(out / "collector_runs.csv", ["collected_utc", "city", "openaq_status", "n_pm25_sensors", "n_readings_new", "weather_status", "note"], run_rows)
    print(f"wrote {len(all_new)} new readings, {len(wx_rows)} weather rows to {out}/ ({CALLS['openaq']} OpenAQ calls this run)")
    if stopped:
        print("WARNING:", stopped); sys.exit(1)


if __name__ == "__main__":
    main()