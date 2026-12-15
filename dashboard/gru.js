// dashboard/gru.js -- GRU forward pass in plain JavaScript (matches torch.nn.GRU, eval mode, gate order r,z,n).
// predict(models, X) : X = array of T rows, each F features (already scaled, as in src/preprocess.py)
// returns [horizon][quantile] in ug/m3 (ensemble mean over models, clipped >= 0, quantiles sorted low to high).
(function (root) {
  const sig = (x) => 1 / (1 + Math.exp(-x));
  function matvec(W, shape, x, b, out) {           // W: flat (rows x cols), x: length cols
    const [R, C] = shape;
    for (let i = 0; i < R; i++) { let s = b ? b[i] : 0; const o = i * C; for (let j = 0; j < C; j++) s += W[o + j] * x[j]; out[i] = s; }
  }
  function runOne(m, X, H) {
    let seq = X;
    for (const L of m.layers) {
      const wi = L.weight_ih, wh = L.weight_hh, bi = L.bias_ih.data, bh = L.bias_hh.data;
      let h = new Float64Array(H); const out = [];
      const gi = new Float64Array(3 * H), gh = new Float64Array(3 * H);
      for (const x of seq) {
        matvec(wi.data, wi.shape, x, bi, gi); matvec(wh.data, wh.shape, h, bh, gh);
        const nh = new Float64Array(H);
        for (let k = 0; k < H; k++) {
          const r = sig(gi[k] + gh[k]), z = sig(gi[H + k] + gh[H + k]);
          const n = Math.tanh(gi[2 * H + k] + r * gh[2 * H + k]);
          nh[k] = (1 - z) * n + z * h[k];
        }
        h = nh; out.push(h);
      }
      seq = out;
    }
    const last = seq[seq.length - 1], y = new Float64Array(m.head.bias.shape[0]);
    matvec(m.head.weight.data, m.head.weight.shape, last, m.head.bias.data, y);
    return y;
  }
  function predict(cfg, X) {
    const nq = cfg.quantiles.length, nh = cfg.horizons.length, acc = Array.from({ length: nh }, () => new Float64Array(nq));
    for (const m of cfg.models) {
      const y = runOne(m, X, cfg.hidden);
      for (let j = 0; j < nh; j++) {
        const q = Array.from(y.slice(j * nq, (j + 1) * nq)).sort((a, b) => a - b);   // sort quantiles, as train.py does
        for (let k = 0; k < nq; k++) acc[j][k] += q[k] / cfg.models.length;
      }
    }
    const s = cfg.scaler.pm25;
    return acc.map((a) => Array.from(a).map((v) => Math.max(0, v * s.std + s.mean)));
  }
  const api = { predict };
  if (typeof module !== "undefined") module.exports = api; else root.GRU = api;
})(this);
