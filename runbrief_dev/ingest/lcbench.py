"""Loading LCBench parquet files (see CONTRACT.md for their layout)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = [
    "time", "loss", "train_accuracy", "val_accuracy", "train_cross_entropy", "val_cross_entropy",
    "train_balanced_accuracy", "val_balanced_accuracy", "test_accuracy", "test_cross_entropy",
    "test_balanced_accuracy", "lr",
]
# Metrics turned into NaN / chance level by a nan_divergence injection.
LOSS_METRICS = ["loss", "train_cross_entropy", "val_cross_entropy", "test_cross_entropy"]
ACC_METRICS = ["train_accuracy", "val_accuracy", "test_accuracy"]          # percent, 0-100
BAL_ACC_METRICS = ["train_balanced_accuracy", "val_balanced_accuracy", "test_balanced_accuracy"]  # 0-1

# Numeric hyperparameters used for lineage distance; log-scaled ones are marked.
NUMERIC_HPS = ["learning_rate", "batch_size", "weight_decay", "momentum", "max_units", "num_layers", "max_dropout"]
LOG_HPS = {"learning_rate", "batch_size", "weight_decay", "max_units"}

# Six diverse defaults: binary/multiclass, tabular/image, small/large, plus `shuttle`,
# the only dataset with real +inf divergences in LCBench.
DEFAULT_DATASETS = ["adult", "Fashion-MNIST", "shuttle", "car", "higgs", "helena"]


@dataclass
class DatasetData:
    name: str
    configs: pd.DataFrame          # index config_id; columns: param names (no prefix) + result.* columns
    curves: dict[int, dict[str, np.ndarray]]  # config_id -> metric -> array over epochs (sorted)
    n_classes: int

    @property
    def param_names(self) -> list[str]:
        return [c for c in self.configs.columns if not c.startswith("result.")]


def list_datasets(configs_path: Path) -> list[str]:
    df = pd.read_parquet(configs_path, columns=["dataset"])
    return sorted(df["dataset"].astype(str).unique().tolist())


def resolve_datasets(spec: list[str] | None, available: list[str]) -> list[str]:
    """`spec` is None (defaults), a single integer count, or dataset names."""
    defaults = [d for d in DEFAULT_DATASETS if d in available]
    rest = [d for d in available if d not in defaults]
    if not spec:
        return defaults if defaults else available[:6]
    if len(spec) == 1 and spec[0].isdigit():
        return (defaults + rest)[: int(spec[0])]
    names = [n for s in spec for n in s.split(",") if n]
    missing = [n for n in names if n not in available]
    if missing:
        raise ValueError(f"unknown datasets: {missing}; available: {available}")
    return names


def load(configs_path: Path, curves_path: Path, datasets: list[str]) -> dict[str, DatasetData]:
    cfg = pd.read_parquet(configs_path, filters=[("dataset", "in", datasets)])
    cur = pd.read_parquet(curves_path, filters=[("dataset", "in", datasets)])
    cfg["dataset"] = cfg["dataset"].astype(str)
    cur["dataset"] = cur["dataset"].astype(str)
    cur = cur.sort_values(["dataset", "config_id", "epoch"])
    out: dict[str, DatasetData] = {}
    for name in datasets:
        c = cfg[cfg["dataset"] == name].set_index("config_id").sort_index()
        c = c.drop(columns=["dataset"]).rename(columns=lambda s: s[len("param."):] if s.startswith("param.") else s)
        cu = cur[cur["dataset"] == name]
        metrics = [m for m in METRICS if m in cu.columns]
        ids = cu["config_id"].to_numpy()
        vals = cu[metrics].to_numpy(dtype=np.float64)
        bounds = np.flatnonzero(np.diff(ids)) + 1
        curves = {}
        for chunk_ids, chunk in zip(np.split(ids, bounds), np.split(vals, bounds)):
            curves[int(chunk_ids[0])] = {m: chunk[:, j].copy() for j, m in enumerate(metrics)}
        n_classes = int(c["result.classes"].iloc[0]) if "result.classes" in c.columns and len(c) else 2
        c = c.loc[[i for i in c.index if i in curves]]
        out[name] = DatasetData(name=name, configs=c, curves=curves, n_classes=n_classes)
    return out


def first_inf_epoch(curve: dict[str, np.ndarray]) -> int | None:
    """First epoch with a non-finite value anywhere (LCBench's own divergences), else None."""
    bad = np.zeros(len(next(iter(curve.values()))), dtype=bool)
    for v in curve.values():
        bad |= ~np.isfinite(v)
    idx = np.flatnonzero(bad)
    return int(idx[0]) if len(idx) else None
