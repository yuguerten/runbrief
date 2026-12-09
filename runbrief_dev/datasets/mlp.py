"""Hand-written epoch loops for sklearn MLPs, logged manually to MLflow (no autolog).

``partial_fit`` runs one real epoch per call and appends to ``loss_curve_``, so every logged
point is a real training measurement. The loops raise real exceptions: sklearn's own
``ValueError`` when the weights become non-finite, a ``FloatingPointError`` from the
practitioner-style loss guard, and ``TrialTimeBudgetExceeded`` when the wall clock runs out.
"""
from __future__ import annotations

from typing import Callable

import mlflow
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPClassifier, MLPRegressor

from .common import Stopwatch, TrialTimeBudgetExceeded
from .data import Split

DIGITS_LOSS_GUARD = 50.0  # cross-entropy on 10 classes starts near 2.3; 50 means it blew up


def build(task: str, cfg: dict):
    kw = dict(hidden_layer_sizes=tuple(cfg["hidden_layer_sizes"]), solver=cfg["solver"],
              learning_rate_init=cfg["learning_rate_init"], alpha=cfg["alpha"],
              batch_size=cfg["batch_size"], random_state=cfg["random_state"])
    if cfg["solver"] == "sgd":
        kw["momentum"] = cfg.get("momentum", 0.9)
    return (MLPRegressor if task == "regression" else MLPClassifier)(**kw)


def log_params(cfg: dict, extra: dict | None = None) -> None:
    p = {k: (str(tuple(v)) if isinstance(v, (list, tuple)) else v) for k, v in cfg.items()}
    p.update(extra or {})
    mlflow.log_params(p)


def train(task: str, cfg: dict, sp: Split, *, max_epochs: int, patience: int, budget_s: float,
          on_epoch: Callable[[int], None] | None = None) -> dict:
    """Train epoch by epoch, logging to the active run. Returns final test metrics."""
    model = build(task, cfg)
    classes = np.unique(sp.ytr) if task != "regression" else None
    sw = Stopwatch()
    best, best_ep, bad = -np.inf, 0, 0
    for ep in range(max_epochs):
        if classes is not None:
            model.partial_fit(sp.Xtr, sp.ytr, classes=classes)
        else:
            model.partial_fit(sp.Xtr, sp.ytr)  # sklearn raises ValueError on non-finite weights
        loss = float(model.loss_curve_[-1])
        if task == "regression":
            pred = model.predict(sp.Xva)
            rmse = root_mean_squared_error(sp.yva, pred)
            m = {"loss": loss, "val_rmse": rmse, "val_r2": r2_score(sp.yva, pred)}
            score = -rmse
        else:
            pred = model.predict(sp.Xva)
            m = {"train_loss": loss, "val_accuracy": accuracy_score(sp.yva, pred),
                 "val_macro_f1": f1_score(sp.yva, pred, average="macro")}
            score = m["val_accuracy"]
        mlflow.log_metrics(m, step=ep)
        if not np.isfinite(loss):
            raise FloatingPointError(f"training loss is {loss} at epoch {ep}")
        if task != "regression" and loss > DIGITS_LOSS_GUARD:
            raise FloatingPointError(
                f"training loss {loss:.4g} at epoch {ep} exceeds divergence guard {DIGITS_LOSS_GUARD:g}")
        if on_epoch is not None:
            on_epoch(ep)
        if score > best + 1e-4:
            best, best_ep, bad = score, ep, 0
        else:
            bad += 1
            if bad >= patience:
                break
        if sw.elapsed() > budget_s:
            raise TrialTimeBudgetExceeded(
                f"run exceeded its {budget_s:g}s time budget after {ep + 1} epochs ({sw.elapsed():.1f}s)")
    pred = model.predict(sp.Xte)
    if task == "regression":
        out = {"test_rmse": root_mean_squared_error(sp.yte, pred), "test_mae": mean_absolute_error(sp.yte, pred),
               "test_r2": r2_score(sp.yte, pred)}
    else:
        out = {"test_accuracy": accuracy_score(sp.yte, pred),
               "test_macro_f1": f1_score(sp.yte, pred, average="macro")}
    out["epochs_trained"] = ep + 1
    out["best_epoch"] = best_ep
    mlflow.log_metrics(out)
    return out
