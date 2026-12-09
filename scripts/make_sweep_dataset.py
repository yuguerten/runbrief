"""Generate the sklearn/optuna sweep dataset: real CPU training runs logged to MLflow.

    uv run python scripts/make_sweep_dataset.py --reset                 # full (~400 runs)
    uv run python scripts/make_sweep_dataset.py --small --out /tmp/x    # quick, for tests
    uv run python scripts/make_sweep_dataset.py --reset --only digits_mlp

Writes <out>/mlflow.db, <out>/artifacts/, <out>/ground_truth.parquet (non-FINISHED runs and
what really happened to them), <out>/experiments.parquet (primary metric + direction) and
<out>/manifest.json. The ground-truth files are for the benchmark only.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MPLBACKEND", "Agg")  # autolog draws plots; never open a GUI backend

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runbrief_dev lives at the repo root
from runbrief import config  # noqa: E402
from runbrief_dev.datasets.sweep import generate  # noqa: E402



DEFAULT_OUT = config.DATA / "datasets" / "sklearn_optuna"

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help=f"output directory (default {DEFAULT_OUT}; in a git worktree pass the shared data dir). "
                         "--reset only deletes a directory holding this generator's manifest.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--small", action="store_true", help="a few runs per experiment (tests)")
    ap.add_argument("--jobs", type=int, default=2, help="threads per model (xgboost/lightgbm/RF/BLAS)")
    ap.add_argument("--reset", action="store_true", help="delete an existing dataset in --out first")
    ap.add_argument("--only", nargs="*", help="experiment keys, e.g. xgb_optuna digits_mlp")
    a = ap.parse_args(argv)
    print(f"writing to {a.out} (seed={a.seed}, small={a.small}, jobs={a.jobs})")
    m = generate(a.out, seed=a.seed, small=a.small, jobs=a.jobs, reset=a.reset, only=a.only)
    print(f"{m['runs']} runs in {m['seconds']}s")
    print("status:", m["status"])
    print("failure kinds:", m["failure_kinds"])
    print("runs by experiment:", m["runs_by_experiment"])


if __name__ == "__main__":
    main()
