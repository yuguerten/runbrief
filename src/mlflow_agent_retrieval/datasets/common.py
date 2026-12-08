"""Shared plumbing for the real-training sweep datasets.

Everything here is bookkeeping around *real* training: which runs ended badly and why
(the ground truth), how a failure is written to MLflow (teams use different conventions),
and small helpers for deterministic MLflow run names and data splits.
"""
from __future__ import annotations

import random
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import numpy as np

FAILURE_KINDS = ("invalid_params", "divergence", "time_budget", "pruned", "zombie")

# How a failed run reports its exception. Real teams are not consistent, so experiments differ.
CONV_TAGS = "error_tags"          # CONTRACT convention: tags error.type / error.message
CONV_TRACEBACK = "traceback_artifact"  # only a traceback.txt artifact, no tags
CONV_REASON_TAG = "failure_reason_tag"  # a single free-form tag `failure_reason` = "Type: message"
CONV_NONE = "none"                # nothing logged at all (process died)


class TrialTimeBudgetExceeded(TimeoutError):
    """Raised by a training callback when a trial exceeds its wall-clock budget."""


@dataclass
class ExperimentSpec:
    name: str
    task: str                 # regression | binary | multiclass
    dataset: str
    primary_metric: str
    direction: str            # minimize | maximize
    logging_style: str        # autolog-xgboost | autolog-lightgbm | autolog-sklearn | manual
    has_curves: bool
    nested_optuna: bool
    failure_convention: str
    description: str


@dataclass
class Recorder:
    """Collects ground truth while the sweeps run (what really happened, not what was planned)."""

    failures: list[dict] = field(default_factory=list)
    experiments: list[dict] = field(default_factory=list)
    run_counts: dict[str, int] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

    def add_experiment(self, spec: ExperimentSpec, experiment_id: str) -> None:
        d = dict(spec.__dict__)
        d["experiment_id"] = experiment_id
        self.experiments.append(d)

    def count(self, experiment: str) -> None:
        self.run_counts[experiment] = self.run_counts.get(experiment, 0) + 1

    def failure(self, run_id: str, run_name: str, experiment: str, status: str, kind: str,
                exc: BaseException | None = None, convention: str = CONV_TAGS,
                exception_type: str | None = None, exception_message: str | None = None,
                detail: str = "") -> None:
        assert kind in FAILURE_KINDS, kind
        self.failures.append({
            "run_id": run_id, "run_name": run_name, "experiment": experiment, "status": status,
            "failure_kind": kind,
            "exception_type": exception_type or (exc_type_name(exc) if exc is not None else None),
            "exception_message": exception_message or (str(exc) if exc is not None else None),
            "error_convention": convention, "detail": detail,
        })


def exc_type_name(exc: BaseException) -> str:
    t = type(exc)
    mod = t.__module__
    return t.__qualname__ if mod in ("builtins", "__main__") else f"{mod}.{t.__qualname__}"


def log_exception(exc: BaseException, convention: str) -> None:
    """Write the exception to the *active* run using the given team convention."""
    if convention == CONV_TAGS:
        mlflow.set_tags({"error.type": exc_type_name(exc), "error.message": str(exc)[:5000]})
    elif convention == CONV_TRACEBACK:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "traceback.txt"
            p.write_text(tb)
            mlflow.log_artifact(str(p))
    elif convention == CONV_REASON_TAG:
        mlflow.set_tag("failure_reason", f"{type(exc).__name__}: {exc}"[:5000])


def seed_run_name(rng: np.random.Generator) -> None:
    """MLflow draws default run names (``bold-hen-123``) from the stdlib ``random`` module.
    Seeding it from our generator right before ``start_run`` keeps names reproducible."""
    random.seed(int(rng.integers(0, 2**31 - 1)))


def start_run(rng: np.random.Generator, **kw):
    seed_run_name(rng)
    return mlflow.start_run(**kw)


def get_or_create_experiment(name: str, artifact_root: Path) -> str:
    exp = mlflow.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    loc = (artifact_root / name.replace("/", "__")).resolve().as_uri()
    return mlflow.create_experiment(name, artifact_location=loc)


def disable_autolog() -> None:
    for mod in (mlflow.sklearn, mlflow.xgboost, mlflow.lightgbm):
        mod.autolog(disable=True)


def fmt(v: float) -> str:
    return f"{v:.4g}"


class Stopwatch:
    def __init__(self):
        self.t0 = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.t0
