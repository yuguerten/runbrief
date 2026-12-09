"""Fetch anonymous OpenML run results and import them into an isolated MLflow store."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runbrief_dev lives at the repo root
from runbrief import config
from runbrief_dev.datasets import openml_logs as O


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "import"))
    parser.add_argument("--tasks", type=int, nargs="+", default=O.TASKS)
    parser.add_argument("--limit", type=int, default=16, help="published descriptions per task")
    datasets = Path(os.environ.get("MAR_DATASETS", config.DATA / "datasets"))
    parser.add_argument("--cache", type=Path, default=datasets / "_downloads" / "openml")
    parser.add_argument("--out", type=Path, default=datasets / "openml_runs")
    args = parser.parse_args()
    if args.command == "fetch":
        O.fetch(args.cache, args.tasks, args.limit)
        return

    import pandas as pd
    from mlflow.tracking import MlflowClient

    args.out.mkdir(parents=True, exist_ok=True)
    db = (args.out / "mlflow.db").resolve()
    if db.exists():
        parser.error(f"store already exists: {db}; choose a fresh --out")
    rows, metrics, sources = O.import_cached(MlflowClient(f"sqlite:///{db}"), args.cache, args.tasks)
    pd.DataFrame(rows).to_parquet(args.out / "ground_truth.parquet", index=False)
    pd.DataFrame(metrics).to_parquet(args.out / "ground_truth_metrics.parquet", index=False)
    lines = ["# OpenML source records", "",
             "Public run-list and result description endpoints. Dataset licenses are metadata from OpenML.",
             "The license of the published run descriptions was not supplied by the API.", "",
             "| Task | Dataset | Dataset license | Runs |", "| --- | --- | --- | ---: |"]
    for task, dataset_id, name, license_name, count in sources:
        lines.append(f"| [Task {task}](https://www.openml.org/t/{task}) "
                     f"| [{name}](https://www.openml.org/d/{dataset_id}) | {license_name} | {count} |")
    (args.out / "SOURCES.md").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} runs, {len(metrics)} (run, metric) series")


if __name__ == "__main__":
    main()
