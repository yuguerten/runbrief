"""Formatting helpers shared by cards and experiment memory."""
from __future__ import annotations

import math
import re
from functools import lru_cache

import tiktoken

# Short names for common hyperparameters (keeps cards inside the token budget).
PARAM_ABBREV = {
    "learning_rate": "lr",
    "batch_size": "bs",
    "weight_decay": "wd",
    "momentum": "mom",
    "max_dropout": "dropout",
    "dropout": "dropout",
    "max_units": "units",
    "num_layers": "layers",
    "warmup_steps": "warmup",
    "cosine_annealing_T_max": "T_max",
    "cosine_annealing_eta_min": "eta_min",
    "learning_rate_scheduler": "sched",
    "normalization_strategy": "norm",
    "imputation_strategy": "impute",
}

METRIC_ABBREV = {
    "val_accuracy": "val_acc",
    "val_balanced_accuracy": "val_bacc",
    "val_cross_entropy": "val_ce",
    "train_accuracy": "train_acc",
    "test_accuracy": "test_acc",
}


@lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding("cl100k_base")


def n_tokens(text: str) -> int:
    return len(_enc().encode(text))


def pname(key: str) -> str:
    return PARAM_ABBREV.get(key, key)


def mname(key: str) -> str:
    return METRIC_ABBREV.get(key, key)


def sig(x, n: int = 3) -> str:
    """Format a number to n significant figures, compactly (3e-4, 0.912, 1.2e+05 -> 1.2e5)."""
    if x is None:
        return "NA"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if x == 0:
        return "0"
    if x == int(x) and abs(x) < 1e5:
        return str(int(x))
    ax = abs(x)
    if 1e-3 <= ax < 1e5:
        s = f"{x:.{n}g}"
        return s
    s = f"{x:.{n - 1}e}"  # e.g. 3.00e-04
    mant, exp = s.split("e")
    if "." in mant:
        mant = mant.rstrip("0").rstrip(".")
    return f"{mant}e{int(exp)}"


def fmt_value(v) -> str:
    """Param values are stored as strings; render numerics at 3 s.f."""
    if v is None:
        return "∅"
    s = str(v)
    try:
        f = float(s)
    except ValueError:
        return s if len(s) <= 16 else s[:15] + "…"
    if math.isfinite(f):
        return sig(f)
    return s


def fmt_duration(seconds) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "?"
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    if s < 86400:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"
    return f"{s // 86400}d{(s % 86400) // 3600:02d}h"


def truncate_words(text: str, n: int) -> str:
    words = re.sub(r"\s+", " ", str(text)).strip().split(" ")
    if len(words) <= n:
        return " ".join(words)
    return " ".join(words[:n]) + "…"
