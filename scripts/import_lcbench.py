"""Replay LCBench learning curves into MLflow as realistic runs (see CONTRACT.md).

    uv run python scripts/import_lcbench.py --reset
    uv run python scripts/import_lcbench.py --datasets adult car --runs-per-dataset 50 --seed 1
    uv run python scripts/import_lcbench.py --datasets 10
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runbrief_dev lives at the repo root
from runbrief import config  # noqa: E402
from runbrief_dev.ingest import import_lcbench  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="dataset names (space or comma separated) or a single count; default: 6 diverse datasets")
    ap.add_argument("--runs-per-dataset", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--failure-rate", type=float, default=0.12)
    ap.add_argument("--reset", action="store_true", help="wipe mlflow.db, artifacts and ground truth first")
    ap.add_argument("--configs", default=str(config.DATA / "lcbench" / "configs.parquet"))
    ap.add_argument("--curves", default=str(config.DATA / "lcbench" / "curves.parquet"))
    a = ap.parse_args(argv)
    uri = config.tracking_uri()
    print(f"tracking uri: {uri}")
    res = import_lcbench(a.configs, a.curves, uri, config.DATA / "ground_truth" / "injections.parquet",
                         datasets=a.datasets, runs_per_dataset=a.runs_per_dataset, seed=a.seed,
                         failure_rate=a.failure_rate, reset=a.reset)
    print(f"imported {res['runs']} runs from {len(res['datasets'])} datasets "
          f"in {res['total_s']:.1f}s (load {res['load_s']:.1f}s, write {res['write_s']:.1f}s)")
    print("status:", res["status"])
    print("ground truth kinds:", res["kinds"])


if __name__ == "__main__":
    main()
