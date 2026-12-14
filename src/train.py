# src/train.py -- one run of either model: python src/train.py --model transformer --scenario B --config full --seed 0 --who noor
# (train_gru.py is the original GRU-only script that produced the GRU ladder; this file gives the same GRU plus the LSTM and the Transformer.)
# scenario A = Pakistan-only training data, B = Pakistan + international. config = one rung of the ladder (see CONFIGS).
# Scored on VALIDATION ONLY. Test data is not touched until the models are frozen.
import argparse, time, json
import numpy as np
import pandas as pd
from common import ROOT, HORIZONS, IN_HOURS, EXTREME, load_features, load_splits, make_windows, metrics
from results_log import log_metrics

CONFIGS = {                      # name: (loss, uses weather, uses missingness indicator)
    "base": ("mse", 0, 0),       # ladder step 1
    "huber": ("huber", 0, 0),    # ladder step 2: + Huber loss
    "weather": ("huber", 1, 0),  # ladder step 3: + weather
    "full": ("huber", 1, 1),     # ladder step 4: + missingness indicator
    "mse": ("mse", 1, 1),        # extra: full but MSE (remove-one check)
    "quantile": ("quantile", 1, 1),   # multi-quantile (pinball) loss: outputs q10, q50, q90 per horizon; q50 is the point forecast
    "no_weather": ("huber", 0, 1),
    # combined loss  L = x * Huber + (1 - x) * MSE  (full inputs). x fixed, or learned (combo_learn)
    "combo_x25": ("combo", 1, 1),
    "combo_x50": ("combo", 1, 1),
    "combo_x75": ("combo", 1, 1),
    "combo_learn": ("combo", 1, 1),
}
COMBO_X = {"combo_x25": 0.25, "combo_x50": 0.5, "combo_x75": 0.75, "combo_learn": None}   # None = learned
SCEN = {"A": ["train"], "B": ["train", "train_model_B"]}
W_COLS = ["w_temperature_2m", "w_relative_humidity_2m", "w_wind_speed_10m", "w_precipitation",
          "w_surface_pressure", "w_wd_sin", "w_wd_cos"]
T_COLS = ["hour_sin", "hour_cos", "month_sin", "month_cos"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["gru", "lstm", "transformer"], default="gru")
ap.add_argument("--scenario", choices=SCEN, required=True)
ap.add_argument("--config", choices=CONFIGS, required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--who", default="noor")
ap.add_argument("--updates", type=int, default=3000)
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--heads", type=int, default=4, help="transformer only")
ap.add_argument("--dropout", type=float, default=0.2)
ap.add_argument("--no-log", action="store_true", help="do not write to results/ (smoke tests)")
ap.add_argument("--dry-run", action="store_true", help="build data and batches, check them, do not train")
ap.add_argument("--final", action="store_true", help="FINAL evaluation: also score the test windows (seen + unseen cities) once; use only with frozen configs")
ap.add_argument("--notes", default="")
a = ap.parse_args()

loss_name, use_w, use_i = CONFIGS[a.config]
QS = (0.1, 0.5, 0.9)                              # quantile levels; [q10, q90] is an 80% interval
NQ = len(QS) if loss_name == "quantile" else 1    # outputs per horizon
d = load_features()
spl = load_splits()
sc = json.load(open(ROOT / "splits" / "scaler.json"))["scaler"]["pm25"]
cols = ["x_pm25"] + (["obs"] if use_i else []) + (W_COLS if use_w else []) + T_COLS
X = d[cols].to_numpy(np.float32)                 # (hours, features)
Y = d["y"].to_numpy(np.float32)                  # scaled PM2.5, NaN where not observed (never filled)
wt, wv = make_windows(d, SCEN[a.scenario]), make_windows(d, ["validation"])
cities = sorted(wt["city"].unique())
by_city = [wt.loc[wt["city"] == c, "row"].to_numpy() for c in cities]
OFF = np.arange(-(IN_HOURS - 1), 1)
run_id = f"{a.model}-{a.scenario}-{a.config}-s{a.seed}"
rng = np.random.default_rng(a.seed)


def batch(rows):
    return X[rows[:, None] + OFF], np.stack([Y[rows + h] for h in HORIZONS], 1)


def sample(n):
    """Every city equally likely, then a random window inside that city."""
    cid = rng.integers(0, len(cities), n)
    rows = np.empty(n, dtype=np.int64)
    for k in range(len(cities)):
        m = cid == k
        rows[m] = rng.choice(by_city[k], int(m.sum()))
    return rows


print(f"{run_id}: loss={loss_name} features={len(cols)} {cols}")
print(f"training windows {len(wt)} in {len(cities)} cities {cities}; validation windows {len(wv)}")
if a.dry_run:
    xb, yb = batch(sample(5000))
    print("batch x", xb.shape, "y", yb.shape, "| NaN in x:", int(np.isnan(xb).sum()), "| NaN in y:", int(np.isnan(yb).sum()))
    r0 = int(wt["row"].iloc[0])
    xs, ys = batch(np.array([r0]))
    print("first window: x equals the 72 hours ending at the issue hour:", bool(np.allclose(xs[0], X[r0 - 71:r0 + 1])),
          "| targets equal y at +6/+12/+24:", bool(np.allclose(ys[0], [Y[r0 + 6], Y[r0 + 12], Y[r0 + 24]])))
    rows = sample(30000)
    share = pd.Series(d["city"].to_numpy()[rows]).value_counts(normalize=True).round(3)
    print("share of samples per city (should be about equal):", share.to_dict())
    print("dry run ok")
    raise SystemExit

# ---------------- training (needs torch; runs on Kaggle GPU) ----------------
import torch
import torch.nn as nn

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(a.seed)


class GRUNet(nn.Module):
    """Recurrent encoder: GRU (default) or LSTM (--model lstm); same size and settings, only the gating differs."""
    def __init__(self, f):
        super().__init__()
        cell = nn.LSTM if a.model == "lstm" else nn.GRU
        self.gru = cell(f, a.hidden, a.layers, batch_first=True, dropout=a.dropout)
        self.head = nn.Linear(a.hidden, len(HORIZONS) * NQ)

    def forward(self, x):
        o, _ = self.gru(x)
        return self.head(o[:, -1])


class TransformerNet(nn.Module):
    """Temporal Transformer encoder over the 72 hourly steps; the last step's output feeds the 3 forecast heads."""
    def __init__(self, f):
        super().__init__()
        self.inp = nn.Linear(f, a.hidden)
        self.pos = nn.Parameter(torch.randn(1, IN_HOURS, a.hidden) * 0.02)     # learned position of each hour
        layer = nn.TransformerEncoderLayer(a.hidden, a.heads, dim_feedforward=2 * a.hidden, dropout=a.dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, a.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(a.hidden)
        self.head = nn.Linear(a.hidden, len(HORIZONS) * NQ)

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos)
        return self.head(self.norm(h[:, -1]))


net = (TransformerNet(len(cols)) if a.model == "transformer" else GRUNet(len(cols))).to(dev)
print("parameters:", sum(p.numel() for p in net.parameters()))
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
huber, mse = nn.HuberLoss(delta=1.0), nn.MSELoss()
s_par = None                                   # learned only: log-variances [huber, mse]
if loss_name == "combo" and COMBO_X[a.config] is None:
    s_par = torch.zeros(2, device=dev, requires_grad=True)
    opt.add_param_group({"params": [s_par], "lr": 1e-2})


def x_now():
    """Weight on the Huber term. Fixed for combo_xNN; for combo_learn it is exp(-s0) / (exp(-s0) + exp(-s1))."""
    if s_par is None:
        return COMBO_X.get(a.config)
    w = torch.exp(-s_par.detach())
    return float(w[0] / w.sum())


def train_loss(out, y):
    if loss_name == "quantile":                    # pinball loss, averaged over horizons and quantile levels
        e = y.unsqueeze(-1) - out.view(-1, len(HORIZONS), NQ)
        q = torch.tensor(QS, device=out.device)
        return torch.maximum(q * e, (q - 1) * e).mean()
    if loss_name == "huber":
        return huber(out, y)
    if loss_name == "mse":
        return mse(out, y)
    lh, lm = huber(out, y), mse(out, y)
    if s_par is None:
        x = COMBO_X[a.config]
        return x * lh + (1 - x) * lm
    # learned weight (uncertainty weighting): exp(-s) * L + s for each loss. A plain learnable x on the training
    # loss would just collapse to the numerically smaller loss (Huber <= MSE/2 for small errors), so s is regularised.
    return torch.exp(-s_par[0]) * lh + s_par[0] + torch.exp(-s_par[1]) * lm + s_par[1]
Xt = torch.from_numpy(X).to(dev)
Yt = torch.from_numpy(Y).to(dev)
off_t = torch.from_numpy(OFF).to(dev)


def predict_all(rows_np):
    """Forecasts (ug/m3, clipped at 0), shape (windows, 3 horizons, NQ quantiles sorted low to high; NQ = 1 if not quantile)."""
    net.eval()
    rows = torch.from_numpy(rows_np).to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 4096):
            r = rows[i:i + 4096]
            out.append(net(Xt[r[:, None] + off_t]).view(-1, len(HORIZONS), NQ).sort(-1).values.cpu().numpy())
    net.train()
    p = np.concatenate(out) * sc["std"] + sc["mean"]
    return np.clip(p, 0, None)


def predict(rows_np):
    """Point forecast (windows, 3): the model output, or the median for the quantile model."""
    return predict_all(rows_np)[:, :, NQ // 2]


def qextra(y, pq):
    """Interval and alert metrics for one horizon; pq = (n, NQ) quantile forecasts. Only for the quantile model.
    Alerts: 'forecast above 150'. Recall = share of extreme hours caught; precision = share of alerts that were extreme."""
    if NQ < 3:
        return {}
    lo, hi, med, ext = pq[:, 0], pq[:, -1], pq[:, NQ // 2], y > EXTREME
    prec = lambda f: float(ext[f > EXTREME].mean()) if (f > EXTREME).any() else float("nan")
    return dict(coverage_80=float(((y >= lo) & (y <= hi)).mean()), width_80=float((hi - lo).mean()),
                extreme_recall_q90=float((hi[ext] > EXTREME).mean()) if ext.any() else float("nan"),
                extreme_precision_q50=prec(med), extreme_precision_q90=prec(hi))


def evaluate():
    return predict(wv["row"].to_numpy())


y_val = {h: d["pm25"].to_numpy()[wv["row"].to_numpy() + h] for h in HORIZONS}


def val_mae(p):
    return [float(np.abs(p[:, j] - y_val[h]).mean()) for j, h in enumerate(HORIZONS)]


best, best_state, best_upd, t0, run_loss, best_x = 1e9, None, 0, time.time(), [], None
print(f"device={dev}; {a.updates} updates, batch {a.batch}, eval every {a.eval_every}")
for upd in range(1, a.updates + 1):
    rows = torch.from_numpy(sample(a.batch)).to(dev)
    xb, yb = Xt[rows[:, None] + off_t], torch.stack([Yt[rows + int(h)] for h in HORIZONS], 1)
    loss = train_loss(net(xb), yb)
    opt.zero_grad()
    loss.backward()
    opt.step()
    run_loss.append(loss.item())
    if upd % a.eval_every == 0 or upd == a.updates:
        m = val_mae(evaluate())
        score = float(np.mean(m))
        if score < best:
            best, best_upd, best_state, best_x = score, upd, {k: v.detach().clone() for k, v in net.state_dict().items()}, x_now()
        print(f"update {upd:5d} | train loss {np.mean(run_loss):.4f} | val MAE +6/+12/+24: "
              f"{m[0]:.2f} {m[1]:.2f} {m[2]:.2f} | mean {score:.2f} | best {best:.2f} @ {best_upd} | "
              + (f"x(huber)={x_now():.3f} | " if loss_name == "combo" else "") + f"{time.time() - t0:.0f}s")
        run_loss = []
minutes = (time.time() - t0) / 60

net.load_state_dict(best_state)
p = evaluate()
pq = predict_all(wv["row"].to_numpy())
rows_out = []
for j, h in enumerate(HORIZONS):
    for city in sorted(wv["city"].unique()) + ["ALL"]:
        m = np.ones(len(wv), bool) if city == "ALL" else (wv["city"] == city).to_numpy()
        rows_out.append(dict(split="validation", city=city, horizon_h=h, **metrics(y_val[h][m], p[m, j]), **qextra(y_val[h][m], pq[m, j])))
res = pd.DataFrame(rows_out)
print(f"\nbest checkpoint: update {best_upd}, {minutes:.1f} min")
print(res[res.city == "ALL"][["horizon_h", "n", "mae", "rmse", "r2", "extreme_recall"]].round(3).to_string(index=False))
if NQ >= 3:
    print("80% interval, validation, ALL cities (coverage should be near 0.80):")
    print(res[res.city == "ALL"][["horizon_h", "coverage_80", "width_80", "extreme_recall_q90"]].round(3).to_string(index=False))
print("by city, MAE:")
print(res[res.city != "ALL"].pivot_table(index="city", columns="horizon_h", values="mae").round(2).to_string())

for f, name in (("persistence_validation.csv", "persistence"), ("ridge_validation.csv", "ridge")):
    try:
        ref = pd.read_csv(ROOT / "results" / f)
        ref = ref[(ref.city == "ALL") & ((ref.get("scenario", a.scenario) == a.scenario) & (ref.get("config", "full") == "full"))]
        print(f"reference {name}: MAE +6/+12/+24 =", ref.sort_values("horizon_h")["mae"].round(2).tolist())
    except FileNotFoundError:
        pass

ck = (ROOT / "checkpoints"); ck.mkdir(exist_ok=True)
torch.save(best_state, ck / f"{run_id}.pt")
if not a.no_log:
    meta = dict(run_id=run_id, model=a.model, scenario=a.scenario, config=a.config, seed=a.seed, updates=a.updates,
                best_update=best_upd, train_minutes=round(minutes, 2), data_sha256=spl["dataset_sha256"],
                notes=(a.notes + (f" x_huber_at_best={best_x:.3f}" if best_x is not None else "") + f" torch={torch.__version__} device={dev}").strip())
    print("logged to", log_metrics(a.who, meta, rows_out))

if a.final:
    # ---- FINAL TEST EVALUATION: run once per frozen model. The checkpoint is the best-VALIDATION one loaded above. ----
    wte = make_windows(d, ["test_seen", "test_unseen"])
    rte = wte["row"].to_numpy()
    pq_te = predict_all(rte)
    p_te = pq_te[:, :, NQ // 2]
    y_te = {h: d["pm25"].to_numpy()[rte + h] for h in HORIZONS}
    rows_f = []
    for j, h in enumerate(HORIZONS):
        for use in ["test_seen", "test_unseen"]:
            mu = (wte["use"] == use).to_numpy()
            for city in sorted(wte.loc[mu, "city"].unique()) + ["ALL"]:
                m = mu if city == "ALL" else mu & (wte["city"] == city).to_numpy()
                rows_f.append(dict(split=use, city=city, horizon_h=h, **metrics(y_te[h][m], p_te[m, j]), **qextra(y_te[h][m], pq_te[m, j])))
    fin = pd.DataFrame(rows_f)
    print("\nFINAL TEST (ug/m3):")
    print(fin[fin.city == "ALL"][["split", "horizon_h", "n", "mae", "rmse", "r2", "extreme_n", "extreme_recall"]].round(3).to_string(index=False))
    if not a.no_log:
        pr = pd.DataFrame({"city": wte["city"].to_numpy(), "use": wte["use"].to_numpy(), "row": rte,
                           "time_utc": d["time_utc"].to_numpy()[rte]})
        for j, h in enumerate(HORIZONS):
            pr[f"y_true_{h}"] = y_te[h]
            pr[f"y_pred_{h}"] = p_te[:, j]
            if NQ >= 3:
                pr[f"y_lo_{h}"], pr[f"y_hi_{h}"] = pq_te[:, j, 0], pq_te[:, j, -1]
        (ROOT / "results" / "predictions").mkdir(parents=True, exist_ok=True)
        pr.to_csv(ROOT / "results" / "predictions" / f"{run_id}-final.csv.gz", index=False)
        fmeta = {**meta, "run_id": run_id + "-final", "notes": (meta["notes"] + " FINAL test evaluation").strip()}
        print("logged to", log_metrics(a.who, fmeta, rows_f))
