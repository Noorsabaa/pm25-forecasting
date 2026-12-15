"""src/serve.py -- local server for the LIVE dashboard (dashboard/live.html).

    $env:OPENAQ_API_KEY = Read-Host "Paste key"      # PowerShell; the key stays in this window only
    python src/serve.py                              # then open http://127.0.0.1:8000/dashboard/live.html
    Remove-Item Env:OPENAQ_API_KEY                   # when finished

What it does: serves the dashboard files, and answers /api/live with the last 8 days of REAL hourly PM2.5 (OpenAQ v3,
mean over the 10 most recently active monitors per city, spikes above 1000 removed as in the dataset) plus Open-Meteo
weather for the same hours. It never invents or fills a value; hours with no reading are null. The browser runs the
saved GRU model on that data. The API key never leaves this process and is never written to a file.

Rate-limit safety: a full refresh is about 7 x (1 + 10) = 77 OpenAQ calls, 1.5 s apart; the result is cached for 30 minutes
(also on disk, live_cache.json, which holds only readings and weather); the run stops at the first 401/403/429.
"""
import json, os, sys, threading, time
from datetime import datetime, timedelta, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import collect_observations as co          # reuses the collector's request helper (call cap, stop on 401/403/429), city list

HOURS = 24 * 8 + 1                          # grid length: 8 days of hours ending at the current hour
CACHE = ROOT / "live_cache.json"
TTL = 30 * 60
WX = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", "precipitation", "surface_pressure"]
SEEN = {"Lahore", "Karachi", "Peshawar"}
LOCK = threading.Lock()
STATE = {"data": None, "at": 0.0, "error": ""}


def hr(dt):  # hours since epoch (int)
    return int(dt.timestamp() // 3600)


def city_pm25(city, lat, lon, key, now, t0):
    """-> (pm list[HOURS], n_sensors list[HOURS]) hour-ending UTC; None where no reading."""
    hdr = {"X-API-Key": key}
    locs = co.get(f"{co.OPENAQ}/locations", {"coordinates": f"{lat},{lon}", "radius": co.RADIUS_M, "parameters_id": co.PM25_PARAMETER_ID, "limit": 1000}, hdr)
    time.sleep(co.PAUSE)
    sensors = co.pm25_sensors(locs, now)
    sums, cnt = [0.0] * HOURS, [0] * HOURS
    frm = (now - timedelta(hours=HOURS + 2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for sid in sensors:
        j = co.get(f"{co.OPENAQ}/sensors/{sid}/hours", {"datetime_from": frm, "datetime_to": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 1000}, hdr)
        time.sleep(co.PAUSE)
        for r in j.get("results", []):
            v = r.get("value")
            per = r.get("period") or {}
            end = (per.get("datetimeTo") or {}).get("utc")
            if v is None or not end or v < 0 or v > 1000:       # spikes above 1000 are removed in the dataset too
                continue
            k = hr(co.parse_utc(end)) - t0
            if 0 <= k < HOURS:
                sums[k] += v; cnt[k] += 1
    return [round(s / c, 2) if c else None for s, c in zip(sums, cnt)], [c or None for c in cnt]


def city_weather(lat, lon, t0):
    j = co.get("https://api.open-meteo.com/v1/forecast", {"latitude": lat, "longitude": lon, "hourly": ",".join(WX), "past_days": 9,
               "forecast_days": 1, "timezone": "GMT", "wind_speed_unit": "kmh"})
    h = j["hourly"]
    out = {v: [None] * HOURS for v in WX}
    for i, tstr in enumerate(h["time"]):
        k = hr(datetime.fromisoformat(tstr).replace(tzinfo=timezone.utc)) - t0
        if 0 <= k < HOURS:
            for v in WX:
                out[v][k] = None if h[v][i] is None else round(h[v][i], 1)
    return out


def refresh(key):
    now = datetime.now(timezone.utc)
    cur = now.replace(minute=0, second=0, microsecond=0)
    t0 = hr(cur) - (HOURS - 1)
    co.CALLS["openaq"] = 0
    cities, notes = [], []
    stopped = ""
    for name, (lat, lon) in co.CITIES.items():
        c = dict(name=name, use="test_seen" if name in SEEN else "test_unseen", pm=[None] * HOURS, ns=[None] * HOURS,
                 tp=[None] * HOURS, rh=[None] * HOURS, ws=[None] * HOURS, wd=[None] * HOURS, pr=[None] * HOURS, pc=[None] * HOURS)
        if not stopped:
            try:
                c["pm"], c["ns"] = city_pm25(name, lat, lon, key, now, t0)
            except co.StopRun as e:
                stopped = str(e); notes.append(f"{name}: {e}")
            except Exception as e:  # noqa: BLE001
                notes.append(f"{name} PM2.5: {str(e)[:120]}".replace(key, "***"))
        try:
            w = city_weather(lat, lon, t0)
            c.update(tp=w["temperature_2m"], rh=w["relative_humidity_2m"], ws=w["wind_speed_10m"], wd=w["wind_direction_10m"],
                     pr=w["surface_pressure"], pc=w["precipitation"])
        except Exception as e:  # noqa: BLE001
            notes.append(f"{name} weather: {str(e)[:120]}")
        cities.append(c)
        print(f"  {name:11s} PM2.5 hours with data: {sum(v is not None for v in c['pm']):3d}/{HOURS}")
    return dict(fetched_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"), t0=t0, n=HOURS, cities=cities, notes=notes, stopped=stopped,
                openaq_calls=co.CALLS["openaq"])


def get_live(key, force=False):
    with LOCK:
        if STATE["data"] is None and CACHE.exists():
            try:
                d = json.loads(CACHE.read_text()); STATE.update(data=d, at=CACHE.stat().st_mtime)
            except Exception:  # noqa: BLE001
                pass
        if STATE["data"] is not None and time.time() - STATE["at"] < TTL and not force:
            return STATE["data"]
        d = refresh(key)
        if d["stopped"] and STATE["data"] is not None:      # throttled: keep serving the older data, say so
            STATE["data"]["notes"] = d["notes"]; return STATE["data"]
        STATE.update(data=d, at=time.time()); CACHE.write_text(json.dumps(d))
        return d


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def do_GET(self):
        if self.path.startswith("/api/live"):
            try:
                body = json.dumps(get_live(os.environ["OPENAQ_API_KEY"])).encode()
                self.send_response(200)
            except Exception as e:  # noqa: BLE001
                body = json.dumps({"error": str(e)[:200].replace(os.environ["OPENAQ_API_KEY"], "***")}).encode()
                self.send_response(500)
            self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
        elif self.path.startswith("/favicon"):
            self.send_response(204); self.end_headers()
        else:
            super().do_GET()

    def log_message(self, fmt, *args):
        if args and isinstance(args[0], str) and "/api/" in args[0]:
            print("request:", args[0])


if __name__ == "__main__":
    if not os.environ.get("OPENAQ_API_KEY"):
        sys.exit("OPENAQ_API_KEY is not set. In PowerShell:  $env:OPENAQ_API_KEY = Read-Host \"Paste key\"")
    print("Live dashboard: http://127.0.0.1:8000/dashboard/live.html   (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()