"""Stream LCBench's ~1 GB JSON into two compact Parquet tables.

configs.parquet: one row per (dataset, config_id) with hyperparameters + final results
curves.parquet:  one row per (dataset, config_id, epoch) with every logged metric

Usage: uv run python scripts/convert_lcbench.py [raw_json] [out_dir]
"""
import sys
from pathlib import Path

import ijson
import numpy as np
import pandas as pd

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/data_2k_lw.json")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "data/lcbench")
OUT.mkdir(parents=True, exist_ok=True)

# "Train/val_accuracy" -> "val_accuracy"; "Train/test_result" is test accuracy
RENAME = {"Train/test_result": "test_accuracy"}


def metric_name(key: str) -> str:
    return RENAME.get(key, key.removeprefix("Train/"))


class InfinityFix:
    """LCBench has a few bare `Infinity` tokens (real divergences), which strict
    JSON parsers reject. Rewrite them to the sentinel 1.7e308 and turn it back into inf afterwards."""

    def __init__(self, raw):
        self.raw, self.tail = raw, b""

    def read(self, n=-1):
        chunk = self.raw.read(n)
        if not chunk:
            out, self.tail = self.tail, b""
            return out.replace(b"Infinity", b"1.7e308")
        buf = self.tail + chunk
        # cut at the last comma so no token is split across reads
        cut = buf.rfind(b",")
        if cut == -1:
            self.tail = buf
            return self.read(n)
        buf, self.tail = buf[:cut], buf[cut:]
        return buf.replace(b"Infinity", b"1.7e308") or self.read(n)


config_rows, curve_frames = [], []
with RAW.open("rb") as raw:
    f = InfinityFix(raw)
    for ds, cfgs in ijson.kvitems(f, "", use_float=True):
        for cid, run in cfgs.items():
            row = {"dataset": ds, "config_id": int(cid)}
            row.update({f"param.{k}": v for k, v in run["config"].items()})
            row.update({f"result.{k}": v for k, v in run["results"].items()})
            config_rows.append(row)

            log = {metric_name(k): v for k, v in run["log"].items()}
            df = pd.DataFrame(log)
            df.insert(0, "config_id", int(cid))
            df.insert(0, "dataset", ds)
            curve_frames.append(df)
        print(f"{ds}: {len(cfgs)} configs", flush=True)

configs = pd.DataFrame(config_rows)
# a few hyperparameter columns mix bools and numbers (e.g. num_layers); make them numeric
for c in configs.select_dtypes("object").columns:
    if not configs[c].map(lambda v: isinstance(v, str)).any():
        configs[c] = pd.to_numeric(configs[c].map(lambda v: int(v) if isinstance(v, bool) else v))
curves = pd.concat(curve_frames, ignore_index=True)
curves["dataset"] = curves["dataset"].astype("category")
curves["epoch"] = curves["epoch"].astype("int16")
for c in curves.columns.difference(["dataset", "config_id", "epoch"]):
    curves[c] = curves[c].mask(curves[c] >= 1.7e308, np.inf).astype("float32")

configs.to_parquet(OUT / "configs.parquet", index=False)
curves.to_parquet(OUT / "curves.parquet", index=False)
print(f"\nconfigs: {configs.shape}  curves: {curves.shape}  -> {OUT}")
