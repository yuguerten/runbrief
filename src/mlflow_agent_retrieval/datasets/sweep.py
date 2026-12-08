"""Orchestrates the sklearn/optuna sweep dataset: runs every experiment, then writes and
checks the ground truth against what MLflow actually stored.

Outputs in ``out_dir``: ``mlflow.db`` (sqlite tracking store), ``artifacts/``,
``ground_truth.parquet`` (one row per non-FINISHED run), ``experiments.parquet``
(primary metric and direction per experiment) and ``manifest.json``.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
import warnings
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MPLBACKEND", "Agg")  # autolog draws plots; never open a GUI backend

import mlflow  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.entities import ViewType  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from . import experiments as ex  # noqa: E402
from .common import Recorder  # noqa: E402


def _quiet() -> None:
    warnings.simplefilter("ignore")
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    for name in ("mlflow", "lightgbm", "xgboost", "alembic"):
        logging.getLogger(name).setLevel(logging.ERROR)


DATASET_NAME = "sklearn_optuna"
_OWN_FILES = ("mlflow.db", "artifacts", "ground_truth.parquet", "experiments.parquet", "manifest.json")


def check_resettable(out: Path) -> None:
    """Refuse to delete anything unless ``out`` holds a dataset written by this generator.

    An empty or missing directory is fine. Otherwise ``out/manifest.json`` must exist and name
    this dataset, so a mistyped --out can never wipe another tracking store (e.g. LCBench's)."""
    if not out.exists() or not any(out.iterdir()):
        return
    mf = out / "manifest.json"
    try:
        name = json.loads(mf.read_text()).get("dataset")
    except (OSError, ValueError):
        name = None
    if name != DATASET_NAME:
        raise RuntimeError(f"refusing to reset {out}: no manifest.json with dataset={DATASET_NAME!r} "
                           "(not a directory written by make_sweep_dataset)")


def generate(out_dir: str | Path, seed: int = 0, small: bool = False, jobs: int = 2, reset: bool = False,
             only: list[str] | None = None, log=print) -> dict:
    out = Path(out_dir).resolve()
    if reset:
        check_resettable(out)
        for p in _OWN_FILES:
            q = out / p
            shutil.rmtree(q) if q.is_dir() else q.unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "mlflow.db").exists():
        raise FileExistsError(f"{out / 'mlflow.db'} exists; pass reset=True (--reset) to regenerate")
    uri = f"sqlite:///{out / 'mlflow.db'}"
    _quiet()
    mlflow.set_tracking_uri(uri)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(jobs)
    rec = Recorder()
    ctx = ex.Ctx(seed=seed, small=small, jobs=jobs, tracking_uri=uri, artifact_root=out / "artifacts", rec=rec)
    t_all = time.monotonic()
    with threadpool_limits(jobs):
        for fn in ex.ALL:
            key = fn.__name__.removeprefix("run_")
            if only and key not in only:
                continue
            t0 = time.monotonic()
            fn(ctx)
            while mlflow.active_run() is not None:  # defensive: never leak a run into the next experiment
                mlflow.end_run()
            rec.timings[key] = round(time.monotonic() - t0, 1)
            log(f"  {key}: {rec.timings[key]}s")
    total = round(time.monotonic() - t_all, 1)

    gt = pd.DataFrame(rec.failures, columns=["run_id", "run_name", "experiment", "status", "failure_kind",
                                             "exception_type", "exception_message", "error_convention", "detail"])
    exps = pd.DataFrame(rec.experiments)
    stored = verify(uri, gt, sum(rec.run_counts.values()))
    gt.to_parquet(out / "ground_truth.parquet", index=False)
    exps.to_parquet(out / "experiments.parquet", index=False)
    manifest = {
        "dataset": DATASET_NAME, "seed": seed, "small": small, "jobs": jobs, "seconds": total, "timings": rec.timings,
        "runs": int(len(stored)), "runs_by_experiment": rec.run_counts,
        "status": stored["status"].value_counts().to_dict(),
        "failure_kinds": gt["failure_kind"].value_counts().to_dict(),
        "tracking_uri": uri,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def verify(uri: str, gt: pd.DataFrame, n_expected: int) -> pd.DataFrame:
    """Check the ground truth against MLflow: every non-FINISHED run is listed with its real status."""
    c = MlflowClient(uri)
    rows = []
    for e in c.search_experiments(view_type=ViewType.ACTIVE_ONLY):
        for r in c.search_runs([e.experiment_id], max_results=50000):
            rows.append((r.info.run_id, r.info.status))
    stored = pd.DataFrame(rows, columns=["run_id", "status"])
    if len(stored) != n_expected:
        raise AssertionError(f"MLflow holds {len(stored)} runs, generator counted {n_expected}")
    bad = stored[stored["status"] != "FINISHED"].set_index("run_id")["status"]
    g = gt.set_index("run_id")["status"]
    if set(bad.index) != set(g.index):
        raise AssertionError(f"ground truth mismatch: missing {set(bad.index) - set(g.index)}, "
                             f"extra {set(g.index) - set(bad.index)}")
    diff = (bad.reindex(g.index) != g)
    if diff.any():
        raise AssertionError(f"status mismatch for {list(g.index[diff])}")
    return stored
