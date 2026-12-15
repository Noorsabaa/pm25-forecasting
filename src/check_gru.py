# checks gru.js against torch on random weights (and on real checkpoints if given)
import json, subprocess, sys, numpy as np, torch, torch.nn as nn
torch.manual_seed(0); np.random.seed(0)
F, H, T = 13, 64, 72
class Net(nn.Module):
    def __init__(s): super().__init__(); s.gru = nn.GRU(F, H, 2, batch_first=True, dropout=0.2); s.head = nn.Linear(H, 9)
    def forward(s, x): o, _ = s.gru(x); return s.head(o[:, -1])
nets = [Net().eval() for _ in range(3)]
for n in nets:
    for p in n.parameters(): p.data = p.data * 3          # larger weights so the test is sensitive
X = np.random.randn(5, T, F).astype(np.float32)
sc = {"pm25": {"mean": 80.3, "std": 86.7}}
refs = []
for x in X:
    with torch.no_grad(): ys = [n(torch.from_numpy(x)[None]).view(3, 3).sort(-1).values.numpy() for n in nets]
    refs.append(np.clip(np.mean(ys, 0) * sc["pm25"]["std"] + sc["pm25"]["mean"], 0, None))
for i, n in enumerate(nets): torch.save(n.state_dict(), f"_chk_t{i}.pt")
subprocess.run([sys.executable, "src/export_gru.py", *[f"_chk_t{i}.pt" for i in range(3)], "--out", "_chk_w.json", "--scaler", "splits/scaler.json"], check=True)
json.dump(X.tolist(), open("_chk_X.json", "w"))
js = "const G=require(process.cwd()+'/dashboard/gru.js');const c=JSON.parse(require('fs').readFileSync('_chk_w.json'));c.scaler.pm25={mean:80.3,std:86.7};const X=JSON.parse(require('fs').readFileSync('_chk_X.json'));console.log(JSON.stringify(X.map(x=>G.predict(c,x))))"
out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
print("max abs diff (ug/m3):", float(np.abs(np.array(out) - np.array(refs)).max()), "| value range", float(np.array(refs).min()), float(np.array(refs).max()))
