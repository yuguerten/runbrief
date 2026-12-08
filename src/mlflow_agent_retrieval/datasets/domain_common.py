"""Helpers shared by the domain datasets (``timeseries``, ``vlm_sim``).

Each dataset lives in its own directory with its own ``mlflow.db`` (sqlite tracking store),
``mlartifacts/``, ``ground_truth.parquet`` (benchmark-only) and ``mirror.duckdb``.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pandas as pd  # noqa: E402
from mlflow.entities import Metric  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

MAX_METRICS_PER_CALL = 1000
GT_COLUMNS = ["kind", "experiment_name", "run_id", "run_name", "status", "cause", "details"]


def sqlite_uri(out_dir: Path) -> str:
    return f"sqlite:///{Path(out_dir).resolve() / 'mlflow.db'}"


def db_path_from_uri(uri: str) -> Path:
    if not uri.startswith("sqlite:///"):
        raise SystemExit(f"only sqlite tracking URIs are supported, got {uri}")
    return Path(uri[len("sqlite:///"):])


def reset_store(uri: str) -> None:
    """Delete the sqlite store, its artifacts and the ground truth next to it."""
    db = db_path_from_uri(uri)
    for suffix in ("", "-journal", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    (db.parent / "ground_truth.parquet").unlink(missing_ok=True)
    shutil.rmtree(db.parent / "mlartifacts", ignore_errors=True)


MANIFEST = ".runbrief-dataset.json"


def read_manifest(d: Path) -> dict | None:
    try:
        return json.loads((Path(d) / MANIFEST).read_text())
    except (OSError, ValueError):
        return None


def prepare_store(out_dir: Path, tracking_uri: str | None, *, reset: bool, dataset: str) -> str:
    """Return the tracking URI, refusing to touch a directory this generator did not create.

    ``reset`` only deletes a store whose directory holds our manifest with the same dataset name,
    so a typo in ``--out`` can never wipe another dataset (or LCBench's ``mlflow.db``)."""
    uri = tracking_uri or sqlite_uri(out_dir)
    db = db_path_from_uri(uri)
    owned = (read_manifest(db.parent) or {}).get("dataset") == dataset
    if db.exists() or (db.parent / "ground_truth.parquet").exists():
        if not reset:
            raise FileExistsError(f"Tracking store {db} already exists. Use a fresh --out directory or --reset.")
        if not owned:
            raise PermissionError(f"Refusing to reset {db.parent}: no {MANIFEST} for dataset '{dataset}' there.")
        reset_store(uri)
    db.parent.mkdir(parents=True, exist_ok=True)
    (db.parent / MANIFEST).write_text(json.dumps({"dataset": dataset, "generator": "mlflow_agent_retrieval.datasets"}) + "\n")
    return uri


def create_experiment(client: MlflowClient, uri: str, name: str, tags: dict[str, str]) -> str:
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        raise SystemExit(f"experiment {name} already exists in {uri}; rerun with --reset")
    root = db_path_from_uri(uri).parent / "mlartifacts" / name.replace("/", "_")
    return client.create_experiment(name, artifact_location=root.as_uri(), tags=tags)


def log_metrics(client: MlflowClient, run_id: str, metrics: list[Metric]) -> None:
    """log_batch in chunks of 1000 (MLflow's per-request limit)."""
    for i in range(0, len(metrics), MAX_METRICS_PER_CALL):
        client.log_batch(run_id, metrics=metrics[i:i + MAX_METRICS_PER_CALL], synchronous=True)


def write_ground_truth(out_dir: Path, rows: list[dict]) -> Path:
    """Benchmark-only ground truth. ``kind`` is one of: run (non-finished run, with its cause),
    experiment (intended primary metric + direction), structure (study / fold / resume links)."""
    df = pd.DataFrame(rows)
    for c in GT_COLUMNS:
        if c not in df.columns:
            df[c] = None
    df["details"] = [d if isinstance(d, str) or d is None else json.dumps(d, sort_keys=True)
                     for d in df["details"]]
    path = Path(out_dir) / "ground_truth.parquet"
    df[GT_COLUMNS].to_parquet(path, index=False)
    return path
