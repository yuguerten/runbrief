"""Per run x metric curve features (the `run_features` table)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .metrics import name_direction


def direction(metric: str) -> int:
    """Name-only direction: +1 higher is better, -1 lower is better, 0 unknown (e.g. lr).
    The digest uses the per-experiment inference in `metrics.infer_metrics` instead."""
    return name_direction(metric)[0]


def tail_window(n: int) -> int:
    """Number of trailing points used for tail statistics (~last 20%, at least 3)."""
    return max(3, int(math.ceil(0.2 * n)))


def slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    xm = x - x.mean()
    return float((xm * (y - y.mean())).sum() / (xm * xm).sum())


def curve_features(steps: np.ndarray, values: np.ndarray, metric: str, d: int | None = None) -> dict:
    """Features of one curve. `steps` sorted ascending, one value per step.
    `d`: direction (+1/-1/0); defaults to the name-only guess. With d == 0, best is left NULL."""
    finite = np.isfinite(values)
    n = len(steps)
    nonfinite_idx = np.flatnonzero(~finite)
    first_nonfinite = int(steps[nonfinite_idx[0]]) if len(nonfinite_idx) else None
    fs, fv = steps[finite], values[finite]
    d = direction(metric) if d is None else d
    final = float(values[-1]) if n and finite[-1] else None
    best = best_step = None
    if len(fv) and d != 0:
        i = int(np.argmax(fv * d))  # first occurrence of the best value
        best, best_step = float(fv[i]), int(fs[i])
    tail = float("nan")
    if len(fv) >= 3:
        w = tail_window(len(fv))
        tail = slope(fs[-w:].astype(float), fv[-w:])
    return {
        "metric": metric,
        "final": final,
        "best": best,
        "best_step": best_step,
        "n_steps": int(n),
        "tail_slope": tail if math.isfinite(tail) else None,
        "first_nonfinite_step": first_nonfinite,
    }


def split_curves(mh: pd.DataFrame) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(run_id, key) -> (steps, values, timestamps), deduplicated per step (last write wins)."""
    if mh.empty:
        return {}
    mh = mh[["run_id", "key", "step", "value", "timestamp"]].copy()
    # step semantics: a curve logged with a constant step (all 0, timestamps only) is ordered by time
    g = mh.groupby(["run_id", "key"], sort=False)
    flat = (g["step"].transform("nunique") == 1) & (g["timestamp"].transform("nunique") > 1)
    if flat.any():
        sub = mh[flat].sort_values(["run_id", "key", "timestamp"], kind="mergesort")
        mh.loc[sub.index, "step"] = sub.groupby(["run_id", "key"], sort=False).cumcount().to_numpy()
    mh = mh.sort_values(["run_id", "key", "step", "timestamp"], kind="mergesort")
    mh = mh.drop_duplicates(["run_id", "key", "step"], keep="last")
    rid = mh["run_id"].to_numpy()
    key = mh["key"].to_numpy()
    step = mh["step"].to_numpy(dtype=np.int64)
    val = mh["value"].to_numpy(dtype=float, copy=True)
    # +/-inf may arrive as +/-1.8e308 if the sync did not convert it: treat as non-finite
    big = np.isfinite(val) & (np.abs(val) >= 1e300)
    val[big] = np.sign(val[big]) * np.inf
    ts = mh["timestamp"].to_numpy(dtype=float)
    brk = np.flatnonzero((rid[1:] != rid[:-1]) | (key[1:] != key[:-1])) + 1
    starts = np.concatenate([[0], brk])
    ends = np.concatenate([brk, [len(rid)]])
    return {(rid[s], key[s]): (step[s:e], val[s:e], ts[s:e]) for s, e in zip(starts, ends)}


def compute_features(curves: dict, dir_of=None, counts: dict | None = None) -> pd.DataFrame:
    """dir_of(run_id, metric) -> direction; default: name-only.
    counts: (run_id, metric) -> true number of points when the curve was downsampled."""
    rows = []
    for (run_id, key), (s, v, _) in curves.items():
        f = curve_features(s, v, key, dir_of(run_id, key) if dir_of else None)
        if counts and (run_id, key) in counts:
            f["n_steps"] = int(counts[(run_id, key)])
        f["run_id"] = run_id
        rows.append(f)
    cols = ["run_id", "metric", "final", "best", "best_step", "n_steps", "tail_slope", "first_nonfinite_step"]
    return pd.DataFrame(rows, columns=cols)
