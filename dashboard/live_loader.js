// dashboard/live_loader.js -- builds the dashboard data object D from /api/live and runs the saved GRU in the browser.
// Features are built exactly as in src/preprocess.py: scaled PM2.5 forward-filled for at most 3 hours (then 0), missingness
// indicator, 5 scaled weather variables + wind direction sin/cos, hour and month sin/cos (UTC).
window.loadLive = async function (status) {
  status('Fetching live PM2.5 and weather (about 2 minutes the first time, then cached for 30 minutes)...');
  const [liveR, cfgR] = await Promise.all([fetch('/api/live'), fetch('/dashboard/gru_weights.json')]);
  const live = await liveR.json(); if (live.error) throw new Error(live.error);
  if (!cfgR.ok) throw new Error('dashboard/gru_weights.json not found (run src/export_gru.py)');
  const cfg = await cfgR.json(), S = cfg.scaler, N = live.n, H = [6, 12, 24];
  const sc = (v, k) => (v - S[k].mean) / S[k].std;
  status('Running the model...');
  await new Promise(r => setTimeout(r, 30));
  const TRACK = 48;                                         // forecasts computed for the last 48 issue hours
  const cities = live.cities.map(c => {
    const y = c.pm.map(v => v === null ? null : (v - S.pm25.mean) / S.pm25.std);
    const x = new Array(N); let last = null, since = 99;
    for (let i = 0; i < N; i++) {
      if (y[i] !== null) { last = y[i]; since = 0; } else since++;
      x[i] = y[i] !== null ? y[i] : (last !== null && since <= 3 ? last : 0);
    }
    const feat = i => {
      const d = new Date((live.t0 + i) * 3600e3), hh = d.getUTCHours(), mo = d.getUTCMonth(), wd = (c.wd[i] ?? 0) * Math.PI / 180;
      const w = (v, k) => v === null || v === undefined ? 0 : sc(v, k);
      return [x[i], y[i] !== null ? 1 : 0, w(c.tp[i], 'temperature_2m'), w(c.rh[i], 'relative_humidity_2m'), w(c.ws[i], 'wind_speed_10m'),
        w(c.pc[i], 'precipitation'), w(c.pr[i], 'surface_pressure'), Math.sin(wd), Math.cos(wd),
        Math.sin(2 * Math.PI * hh / 24), Math.cos(2 * Math.PI * hh / 24), Math.sin(2 * Math.PI * mo / 12), Math.cos(2 * Math.PI * mo / 12)];
    };
    const p = {}; H.forEach(h => p[h] = { md: new Array(N).fill(null), lo: new Array(N).fill(null), hi: new Array(N).fill(null) });
    for (let i = N - TRACK; i < N; i++) {
      let obs = 0; for (let k = i - 71; k <= i; k++) if (y[k] !== null) obs++;
      if (obs / 72 < 0.75) continue;                        // same rule as training: at least 75% of the 72 input hours observed
      const X = []; for (let k = i - 71; k <= i; k++) X.push(feat(k));
      const out = GRU.predict(cfg, X);
      H.forEach((h, j) => { const o = out[j]; p[h].lo[i] = +o[0].toFixed(0); p[h].md[i] = +Math.max(o[1], o[0]).toFixed(0); p[h].hi[i] = +Math.max(o[2], o[1]).toFixed(0); });
    }
    return { name: c.name, use: c.use, pm: c.pm.map(v => v === null ? null : Math.round(v)), ns: c.ns, tp: c.tp, rh: c.rh, ws: c.ws, wd: c.wd, pr: c.pr, pc: c.pc, p };
  });
  return { t0: live.t0, n: N, cities, meta: { thr: 150, live: true, fetched: live.fetched_utc, notes: live.notes, stopped: live.stopped,
    calls: live.openaq_calls, models: cfg.models.map(m => m.name) } };
};
