"""Deterministic train/validation/test splits of small sklearn datasets (all < 21k rows)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Split:
    Xtr: np.ndarray
    ytr: np.ndarray
    Xva: np.ndarray
    yva: np.ndarray
    Xte: np.ndarray
    yte: np.ndarray
    feature_names: list[str]


def _split(X, y, seed: int, stratify: bool, names) -> Split:
    s = y if stratify else None
    Xa, Xte, ya, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=s)
    s = ya if stratify else None
    Xtr, Xva, ytr, yva = train_test_split(Xa, ya, test_size=0.25, random_state=seed, stratify=s)
    return Split(Xtr, ytr, Xva, yva, Xte, yte, list(names))


def housing(seed: int, max_train: int | None = None) -> Split:
    """California housing (20,640 rows, 8 features). Downloaded once by sklearn (~400 KB)."""
    d = fetch_california_housing()
    sp = _split(d.data, d.target, seed, False, d.feature_names)
    if max_train is not None and len(sp.ytr) > max_train:
        sp.Xtr, sp.ytr = sp.Xtr[:max_train], sp.ytr[:max_train]
    return sp


def breast_cancer(seed: int) -> Split:
    d = load_breast_cancer()
    return _split(d.data, d.target, seed, True, d.feature_names)


def digits(seed: int) -> Split:
    d = load_digits()
    return _split(d.data / 16.0, d.target, seed, True, d.feature_names)


def scaled(sp: Split) -> Split:
    sc = StandardScaler().fit(sp.Xtr)
    return Split(sc.transform(sp.Xtr), sp.ytr, sc.transform(sp.Xva), sp.yva,
                 sc.transform(sp.Xte), sp.yte, sp.feature_names)
