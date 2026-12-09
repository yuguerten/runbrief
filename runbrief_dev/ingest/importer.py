"""Top-level import routine used by scripts/import_lcbench.py and the tests."""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from .lcbench import list_datasets, load, resolve_datasets
from .plan import plan_dataset
from .writer import ground_truth_rows, reset_store, write_ground_truth, write_runs


def import_lcbench(configs_path: Path, curves_path: Path, tracking_uri: str, ground_truth_path: Path,
                   datasets: list[str] | None = None, runs_per_dataset: int = 150, seed: int = 0,
                   failure_rate: float = 0.12, reset: bool = False, log=print) -> dict:
    t0 = time.perf_counter()
    if reset:
        reset_store(tracking_uri, ground_truth_path)
    names = resolve_datasets(datasets, list_datasets(configs_path))
    data = load(configs_path, curves_path, names)
    t_load = time.perf_counter() - t0
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri)
    rows, status, n_runs = [], Counter(), 0
    t1 = time.perf_counter()
    for k, name in enumerate(names):
        plans = plan_dataset(data[name], runs_per_dataset, seed, failure_rate, exp_index=k)
        run_ids = write_runs(client, tracking_uri, plans)
        rows += ground_truth_rows(plans, run_ids)
        status.update(p.status for p in plans)
        n_runs += len(plans)
        log(f"  {plans[0].experiment_name}: {len(plans)} runs")
    t_write = time.perf_counter() - t1
    gt = write_ground_truth(rows, ground_truth_path, {f"lcbench/{n}" for n in names})
    kinds = Counter(r["kind"] for r in rows)
    return dict(datasets=names, runs=n_runs, status=dict(status), kinds=dict(kinds),
                ground_truth_rows=len(gt), load_s=t_load, write_s=t_write,
                total_s=time.perf_counter() - t0)
