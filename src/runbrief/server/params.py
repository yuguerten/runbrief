"""Param tables: typing raw MLflow param strings and picking the params worth showing."""
from __future__ import annotations

import pandas as pd


def typed(col: pd.Series) -> pd.Series:
    """Numeric series if every non-null value parses as a number, else strings."""
    num = pd.to_numeric(col, errors="coerce")
    if col.notna().sum() and num[col.notna()].notna().all():
        return num.astype(float)
    return col.astype("string")


def varying(p: pd.DataFrame) -> list[str]:
    return [c for c in p.columns if p[c].nunique(dropna=False) > 1]


NONE_VALUES = {"none", "nan", "", "null"}


def top_varying(p: pd.DataFrame, n: int) -> tuple[list[str], int]:
    """At most n varying params, those set for the most runs first (mixed model families leave many
    params unset). Returns (columns, number left out)."""
    var = varying(p)
    var.sort(key=lambda c: (-int(p[c].notna().sum()), -p[c].nunique(), c))
    return var[:n], max(0, len(var) - n)


def readable(p: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop params that are None everywhere or hold object reprs / long blobs (autolog logs estimator
    reprs and dozens of None-valued params). Returns (table, number of hidden columns)."""
    keep = []
    for c in p.columns:
        v = p[c].dropna().astype(str)
        if v.str.strip().str.lower().isin(NONE_VALUES).all():
            continue
        if (v.str.len() > 40).any() or v.str.contains(r"\w\(.*=", regex=True).any():
            continue
        keep.append(c)
    return p[keep], len(p.columns) - len(keep)
