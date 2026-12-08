"""Write planned runs into MLflow and the ground-truth parquet."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

from .plan import RunPlan

MAX_METRICS_PER_CALL = 1000
GT_COLUMNS = ["run_id", "experiment_name", "dataset", "config_id", "kind", "epoch", "details"]


def sqlite_path(uri: str) -> Path | None:
    if not uri.startswith("sqlite:///"):
        return None
    return Path(uri[len("sqlite:///"):])


def artifact_root(uri: str) -> Path | None:
    db = sqlite_path(uri)
    return db.parent / "mlartifacts" if db else None


def reset_store(uri: str, ground_truth: Path) -> None:
    db = sqlite_path(uri)
    if db is None:
        raise SystemExit(f"--reset only supports sqlite tracking URIs, got {uri}")
    for f in [db, Path(str(db) + "-journal"), Path(str(db) + "-wal"), Path(str(db) + "-shm"), ground_truth]:
        f.unlink(missing_ok=True)
    root = artifact_root(uri)
    if root and root.exists():
        shutil.rmtree(root)


def _experiment_id(client: MlflowClient, name: str, uri: str) -> tuple[str, bool]:
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        has_runs = bool(client.search_runs([exp.experiment_id], max_results=1, run_view_type=3))
        return exp.experiment_id, has_runs
    root = artifact_root(uri)
    loc = (root / name.replace("/", "_")).as_uri() if root else None
    return client.create_experiment(name, artifact_location=loc, tags={"source": "lcbench"}), False


def _metrics(p: RunPlan) -> list[Metric]:
    out = []
    for key, vals in p.curve.items():
        for step, (v, ts) in enumerate(zip(vals, p.epoch_ts)):
            out.append(Metric(key, float(v), ts, step))
    return out


def write_runs(client: MlflowClient, uri: str, plans: list[RunPlan]) -> list[str]:
    """Create one MLflow run per plan (in start-time order). Returns run_ids aligned with `plans`."""
    exp_id, has_runs = _experiment_id(client, plans[0].experiment_name, uri)
    if has_runs:
        raise RuntimeError(f"experiment {plans[0].experiment_name} already has runs; use --reset")
    run_ids: list[str | None] = [None] * len(plans)
    for i in sorted(range(len(plans)), key=lambda i: plans[i].start_ms):
        p = plans[i]
        tags = {
            "source.dataset": p.dataset,
            "source.config_id": str(p.config_id),
            "mlflow.user": "mlexp",
            "mlflow.source.name": "train.py",
            "mlflow.source.type": "LOCAL",
            "sweep.batch": str(p.batch),
        }
        if p.parent is not None:
            assert run_ids[p.parent] is not None, "parent must be created first"
            tags["lineage.parent"] = run_ids[p.parent]
        if p.note:
            tags["mlflow.note.content"] = p.note
        if p.error_type:
            tags["error.type"] = p.error_type
            tags["error.message"] = p.error_message
        run = client.create_run(exp_id, start_time=p.start_ms, tags=tags, run_name=p.run_name)
        rid = run.info.run_id
        run_ids[i] = rid
        params = [Param(k, str(v)) for k, v in p.params.items()]
        metrics = _metrics(p)
        client.log_batch(rid, metrics=metrics[:MAX_METRICS_PER_CALL - len(params)], params=params, synchronous=True)
        rest = metrics[MAX_METRICS_PER_CALL - len(params):]
        for j in range(0, len(rest), MAX_METRICS_PER_CALL):
            client.log_batch(rid, metrics=rest[j:j + MAX_METRICS_PER_CALL], synchronous=True)
        if p.status != "RUNNING":
            client.set_terminated(rid, status=p.status, end_time=p.end_ms)
    return run_ids  # type: ignore[return-value]


def ground_truth_rows(plans: list[RunPlan], run_ids: list[str]) -> list[dict]:
    rows = []
    for p, rid in zip(plans, run_ids):
        base = dict(run_id=rid, experiment_name=p.experiment_name, dataset=p.dataset, config_id=p.config_id)
        if p.injection is not None:
            det = dict(p.injection.details, status=p.status)
            rows.append(dict(base, kind=p.injection.kind, epoch=p.injection.epoch, details=json.dumps(det)))
        if p.real_divergence_epoch is not None:
            e = p.real_divergence_epoch
            bad = sorted(k for k, v in p.curve.items() if len(v) > e and not np.isfinite(v[e]))
            rows.append(dict(base, kind="real_divergence", epoch=e,
                             details=json.dumps({"metrics": bad, "status": p.status,
                                                 "note": "LCBench's own +inf, unmodified"})))
    return rows


def write_ground_truth(rows: list[dict], path: Path, replace_experiments: set[str]) -> pd.DataFrame:
    new = pd.DataFrame(rows, columns=GT_COLUMNS)
    if path.exists():
        old = pd.read_parquet(path)
        old = old[~old["experiment_name"].isin(replace_experiments)]
        new = pd.concat([old, new], ignore_index=True)
    new["config_id"] = new["config_id"].astype("int64")
    new["epoch"] = new["epoch"].astype("int64")
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(path, index=False)
    return new
