"""Turn the notebook's pm25_dataset.csv into the file the models read.   python src/make_model_input.py --src data/pm25_dataset.csv

Two changes, both recorded in CHANGELOG.md (D1, D3):
  1. PM2.5 above 1000 ug/m3 -> set to missing (pm25_missing = 1, spike_removed = 1). The row is kept, so the hourly grid stays complete.
  2. weather_missing is dropped (it was 0 in every row).
Nothing else changes. A manifest with both SHA-256 hashes is written next to the output.
"""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SENSOR_MAX = 1000.0


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "pm25_dataset.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "pm25_model_input.csv"))
    a = ap.parse_args()
    d = pd.read_csv(a.src)
    assert d["weather_missing"].nunique() == 1 and d["weather_missing"].iloc[0] == 0, "weather_missing is not constant: look before dropping"
    spike = d["pm25"] > SENSOR_MAX
    d.loc[spike, "pm25"] = float("nan")
    d["pm25_missing"] = d["pm25"].isna().astype(int)
    d["spike_removed"] = spike.astype(int)
    d = d.drop(columns=["weather_missing"])
    d.to_csv(a.out, index=False)
    man = dict(source=Path(a.src).name, source_sha256=sha256(a.src), output=Path(a.out).name, output_sha256=sha256(a.out),
               rows=len(d), spikes_set_to_missing=int(spike.sum()), rule=f"pm25 > {SENSOR_MAX:.0f} -> missing; weather_missing dropped",
               columns=list(d.columns))
    Path(a.out).with_suffix(".manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: man[k] for k in ("rows", "spikes_set_to_missing", "output_sha256")}, indent=2))


if __name__ == "__main__":
    main()