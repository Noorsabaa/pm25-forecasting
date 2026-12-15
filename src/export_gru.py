# src/export_gru.py -- export trained GRU quantile checkpoints to JSON for the in-browser dashboard.
# Run on Kaggle (or anywhere with torch):  python src/export_gru.py checkpoints/gru-B-quantile-s0.pt ... --out dashboard/gru_weights.json
# Only the weights, scaler and feature order are written. No data, no keys.
import argparse, json
from pathlib import Path
import torch

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="+")
ap.add_argument("--out", default="dashboard/gru_weights.json")
ap.add_argument("--scaler", default="splits/scaler.json")
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--layers", type=int, default=2)
a = ap.parse_args()

r = lambda t: [round(float(v), 7) for v in t.flatten().tolist()]
sj = json.load(open(a.scaler))
models = []
for p in a.ckpt:
    sd = torch.load(p, map_location="cpu")
    m = {"name": Path(p).stem, "layers": []}
    for k in range(a.layers):
        m["layers"].append({n: {"shape": list(sd[f"gru.{n}_l{k}"].shape), "data": r(sd[f"gru.{n}_l{k}"])}
                            for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")})
    m["head"] = {"weight": {"shape": list(sd["head.weight"].shape), "data": r(sd["head.weight"])},
                 "bias": {"shape": list(sd["head.bias"].shape), "data": r(sd["head.bias"])}}
    models.append(m)
out = {"hidden": a.hidden, "horizons": [6, 12, 24], "quantiles": [0.1, 0.5, 0.9],
       "x_cols": sj["x_cols"], "scaler": sj["scaler"], "models": models,
       "note": "GRU, set B, quantile loss; output order is [horizon][quantile] flattened (3 x 3)."}
Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
print("wrote", a.out, f"{Path(a.out).stat().st_size/1024:.0f} KB,", len(models), "models")
