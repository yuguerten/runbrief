"""Generate the `vlm_sim` dataset: SIMULATED VLM fine-tuning curves, logged to MLflow like a real HPC job.

    uv run python scripts/make_vlm_dataset.py [--small] [--out DIR]

Metric values are simulated; the MLflow logging (runs, params, step/timestamp metrics, statuses,
SLURM tags, resumed runs) is real. Every experiment has the tag dataset.simulated=true.
Writes <out>/mlflow.db and <out>/ground_truth.parquet (benchmark-only). See docs/datasets/vlm_sim.md.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runbrief_dev lives at the repo root
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

DEFAULT_OUT = Path.home() / "fun/mlflow-agent-retrieval/data/datasets/vlm_sim"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output dir (default {DEFAULT_OUT})")
    ap.add_argument("--small", action="store_true", help="~13 runs, at most 6K steps each")
    ap.add_argument("--reset", action="store_true", help="replace an existing dataset tracking store")
    a = ap.parse_args(argv)
    from runbrief_dev.datasets.vlm_sim import generate
    try:
        stats = generate(a.out, small=a.small, reset=a.reset)
    except FileExistsError as e:
        ap.error(str(e))
    print(" ".join(f"{k}={v}" for k, v in stats.items()))
    print(f"wrote {a.out.resolve() / 'mlflow.db'} and ground_truth.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
