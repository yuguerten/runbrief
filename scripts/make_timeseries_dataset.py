"""Generate the `timeseries` dataset: real forecasting models on M4 Hourly, logged to MLflow.

    uv run --with statsmodels --with lightgbm python scripts/make_timeseries_dataset.py [--small]

Writes <out>/mlflow.db, <out>/ground_truth.parquet (benchmark-only) and caches the M4 csv in <out>/raw/.
Without statsmodels/lightgbm the ETS, ARIMA and LightGBM configs are skipped. See docs/datasets/timeseries.md.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runbrief_dev lives at the repo root
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

DEFAULT_OUT = Path.home() / "fun/mlflow-agent-retrieval/data/datasets/timeseries"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output dir (default {DEFAULT_OUT})")
    ap.add_argument("--small", action="store_true", help="4 series, 2 folds, 7 configs, 6 per-series series")
    ap.add_argument("--source", choices=["m4", "synthetic"], default="m4",
                    help="m4 = real M4 Hourly (downloaded once); synthetic = offline stand-in for tests")
    ap.add_argument("--workers", type=int, default=2, help="processes for model fitting (default 2)")
    ap.add_argument("--reset", action="store_true", help="replace an existing dataset tracking store")
    a = ap.parse_args(argv)
    from runbrief_dev.datasets.timeseries import generate
    try:
        res = generate(a.out, small=a.small, source=a.source, workers=a.workers, reset=a.reset)
    except FileExistsError as e:
        ap.error(str(e))
    print(" ".join(f"{k}={v}" for k, v in res.counts.items()))
    print(f"wrote {a.out.resolve() / 'mlflow.db'} and ground_truth.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
