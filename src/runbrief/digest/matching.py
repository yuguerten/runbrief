"""Matched comparisons: runs that differ only in one factor (a param or a run-name attribute).

All inputs are a run x factor table of strings (params and name attributes of one experiment) and the
metric values of those runs. Everything is inferred from the data:

* identifiers: text factors with a different value for (nearly) every run (output dirs, run ids, hub
  names) never match and are ignored;
* replicate factors (seeds, folds): a factor that is the only difference between otherwise identical
  configs and whose values do not explain the metric once the config is fixed (F test on the
  within-config residuals, p >= 0.2), or whose name says so (seed / fold ... vocabulary, kept unless the
  data shows a consistent effect). Runs that differ only in replicate factors are replicates; their
  spread is the noise estimate;
* derived factors: a factor that only changes together with the tested one (given everything else, it
  is a function of the tested factor and the other factors, and not of the other factors alone), e.g.
  an `exp_name` that embeds the tested token. They are reported, never silently ignored;
* matched groups: runs equal in every other factor, split by the tested factor's value. When none
  exist, the nearest configs (fewest other differences) are compared and the differences are listed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from .groups import REPEAT_PARAM

MISSING = "∅"


def canon(v) -> str:
    """Canonical string of a param value: numbers compare by value (1 == 1.0), missing is MISSING."""
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return MISSING
    s = str(v).strip()
    if s.lower() in ("", "none", "null", "nan"):
        return MISSING
    try:
        f = float(s)
    except ValueError:
        return s
    if math.isfinite(f):
        return repr(float(f"{f:.10g}"))
    return s.lower()


def factor_table(ptab: pd.DataFrame, attrs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Params (+ name attributes, prefixed `name:`) as canonical strings, varying columns only."""
    t = ptab.copy() if len(ptab.columns) else pd.DataFrame(index=ptab.index)
    t = t.apply(lambda c: c.map(canon)) if len(t.columns) else t
    if attrs is not None and len(attrs.columns):
        a = attrs.reindex(t.index).apply(lambda c: c.map(canon))
        a.columns = [f"name:{c}" for c in a.columns]
        t = pd.concat([t, a], axis=1)
    return t.loc[:, [c for c in t.columns if t[c].nunique() > 1]]


def merge_aliased(X: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Factors that split the runs identically (n_atoms, v_max and a name token of one code variant) are
    one factor: keep the first (params before name attributes) and label it `a = b = c`."""
    seen: dict[tuple, list[str]] = {}
    for c in sorted(X.columns, key=lambda c: (c.startswith("name:"), c)):
        key = tuple(pd.factorize(X[c])[0])
        seen.setdefault(key, []).append(c)
    keep = [cs[0] for cs in seen.values()]
    labels = {cs[0]: " = ".join(x[5:] if x.startswith("name:") else x for x in cs[:3])
              + (f" (+{len(cs) - 3})" if len(cs) > 3 else "") for cs in seen.values()}
    return X[[c for c in X.columns if c in keep]], labels


def as_number(col: pd.Series) -> pd.Series | None:
    vals = col[col != MISSING]
    num = pd.to_numeric(vals, errors="coerce")
    if len(vals) and num.notna().all():
        return pd.to_numeric(col.where(col != MISSING), errors="coerce").astype(float)
    return None


def identifiers(X: pd.DataFrame) -> list[str]:
    """Factors unique to (nearly) every run: names, paths, ids, run counters in names (text params and
    name attributes; numeric params are hyperparameters)."""
    n = len(X)
    if n < 4:
        return []
    out = []
    for c in X.columns:
        v = X[c][X[c] != MISSING]
        counts = v.value_counts()
        singles = int((counts == 1).sum())
        mostly = len(v) >= 10 and singles >= 0.5 * len(v)  # needs enough runs to tell from a real factor
        if not (len(v) >= 0.75 * n and (len(counts) >= 0.9 * len(v) or mostly)):
            continue
        if as_number(X[c]) is not None and not c.startswith("name:"):
            continue  # a numeric param unique per run is a sampled hyperparameter, not an id
        out.append(c)  # (mostly) one value per run: output dirs, hub names, run ids
    return out


_CODES: dict[int, tuple[pd.DataFrame, dict[str, np.ndarray]]] = {}


def _code(X: pd.DataFrame, c: str) -> np.ndarray:
    """Integer codes of one column, cached per table (the matching code groups the same table often)."""
    key = id(X)
    hit = _CODES.get(key)
    if hit is None or hit[0] is not X:
        if len(_CODES) > 8:
            _CODES.clear()
        hit = _CODES[key] = (X, {})
    if c not in hit[1]:
        hit[1][c] = pd.factorize(X[c])[0]
    return hit[1][c]


def _group_ids(X: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if not cols:
        return np.zeros(len(X), dtype=np.int64)
    if len(cols) == 1:
        return _code(X, cols[0])
    A = np.column_stack([_code(X, c) for c in cols])
    return np.unique(A, axis=0, return_inverse=True)[1].ravel()


def _groups(X: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Group label per run from a set of columns (one group when cols is empty)."""
    return pd.Series(_group_ids(X, cols), index=X.index)


def _functional(X: pd.DataFrame, target: str, by: list[str]) -> bool:
    """target is a function of the columns `by` (constant within each group)."""
    g = _group_ids(X, by)
    pairs = np.unique(np.column_stack([g, _code(X, target)]), axis=0)
    return len(pairs) == len(np.unique(g))


def _f_test(y: pd.Series, grp: pd.Series, level: pd.Series) -> float:
    """p-value that `level` explains y once the group (config) mean is removed; nan when untestable."""
    from scipy.stats import f as fdist
    ok = y.notna()
    y, grp, level = y[ok].astype(float), grp[ok], level[ok]
    yc = y - y.groupby(grp).transform("mean")
    n, g, L = len(y), grp.nunique(), level.nunique()
    df1, df2 = L - 1, n - L - (g - 1)
    if df1 < 1 or df2 < 1:
        return float("nan")
    m = yc.groupby(level).transform("mean")
    ss_b = float(((m - 0) ** 2).sum())
    ss_r = float(((yc - m) ** 2).sum())
    if ss_r <= 0:
        return 0.0 if ss_b > 0 else 1.0
    return float(fdist.sf((ss_b / df1) / (ss_r / df2), df1, df2))


def replicates(X: pd.DataFrame, y: pd.Series, skip=()) -> list[str]:
    """Factors that tell replicates of one config apart (seeds, folds), from the data. Factors that split
    the runs identically (a seed param and a seed token in the run name) are tested as one."""
    groups: dict[tuple, list[str]] = {}
    for c in X.columns:
        if c not in skip:
            groups.setdefault(tuple(pd.factorize(X[c])[0]), []).append(c)
    rep = {cs[0]: cs for cs in groups.values()}
    named = {cs[0] for cs in groups.values() if any(REPEAT_PARAM.search(c.split(":", 1)[-1]) for c in cs)}
    fixed = [c for c in X.columns if c in skip]
    found = _replicates(X, y, list(rep), named, fixed)
    return [c for r in found for c in rep[r]]


def _replicates(X: pd.DataFrame, y: pd.Series, cols: list[str], named: set[str], fixed: list[str]) -> list[str]:
    out = []
    for c in cols:
        rest = [o for o in cols if o != c and o not in named] + fixed
        grp = _groups(X, rest)
        multi = pd.Series(_code(X, c), index=X.index).groupby(grp).nunique()
        multi = multi[multi >= 2]
        if not len(multi):
            continue
        sub = grp.isin(multi.index)
        p = _f_test(y[sub], grp[sub], X.loc[sub, c])
        if c in named:
            if not (len(multi) >= 3 and p < 0.01):  # a name says seed/fold: trust it unless data disagrees
                out.append(c)
        elif not named and len(multi) >= 2 and p >= 0.2:
            # from data alone (only when no factor is named like a seed): replicated configs whose
            # replicate labels do not move the metric
            out.append(c)
    for c in named:  # seed-like factor that never is the only difference (every run its own seed)
        if c not in out and X[c].nunique() >= 0.5 * len(X):
            out.append(c)
    return out


_BOOL = {"true", "false", "yes", "no", "on", "off", "1.0", "0.0", "y", "n", "t", "f", "enabled", "disabled"}


def _same_meaning(a: pd.Series, x: pd.Series) -> bool:
    """A one-to-one recoding that is a re-encoding, not a confounder: both sides boolean-like, or the
    same values (a name token `lr0.1` and a param lr=0.1)."""
    va, vx = {str(v).lower() for v in a.unique()}, {str(v).lower() for v in x.unique()}
    return (va <= _BOOL and vx <= _BOOL) or bool((a == x).all())


def derived(X: pd.DataFrame, attr: str, cols: list[str]) -> list[str]:
    """Factors that only re-encode `attr`, so a comparison of `attr` cannot hold them fixed:

    * a one-to-one recoding of attr with boolean-like or equal values (use_x=True <-> name token x);
    * set exactly for one value of attr and unset otherwise (options of one code path);
    * text that contains the attr's name tokens exactly when the attr is present (exp_name `algo_x`);
    * for a numeric attr, a numeric factor computed from it: given a basis of the other factors (built
      greedily, simplest first), a function of the basis plus attr but not of the basis alone
      (num_updates = total / batch_size).

    Anything else that changes with attr is a confounder: it stays in the matching key, so the
    comparison falls back to nearest configs and lists it."""
    if not cols:
        return []
    a = X[attr]
    out = []
    tokens = attr[5:].split("_") if attr.startswith("name:") and set(a.unique()) <= {"yes", "no"} else []
    a_num = as_number(a) is not None
    basis: list[str] = []
    if a_num:
        for c in sorted(cols, key=lambda c: (X[c].nunique(), c.startswith("name:"), c)):
            if not _functional(X, c, basis + [attr]):
                basis.append(c)
    for q in cols:
        x = X[q]
        if _functional(X, q, [attr]) and _functional(X, attr, [q]) and _same_meaning(a, x):
            out.append(q)
            continue
        unset = x == MISSING
        if unset.any() and not unset.all() and a[unset].nunique() == 1 and not (a[~unset] == a[unset].iloc[0]).any():
            out.append(q)
            continue
        if tokens and as_number(x) is None:
            has = x.str.lower().map(lambda v: all(t in v for t in tokens))
            if ((has & (a == "yes")) | (~has & (a == "no")) | unset).all() and has.any():
                out.append(q)
                continue
        if a_num and as_number(x) is not None and q not in basis and not _functional(X, q, basis):
            out.append(q)
    return out


@dataclass
class Contrast:
    lo: str
    hi: str
    deltas: list[float] = field(default_factory=list)  # oriented: > 0 means hi is better
    sigmas: list[float] = field(default_factory=list)  # noise of each delta (nan when unknown)
    pairs: list[tuple] = field(default_factory=list)  # (lo run ids, hi run ids, lo mean, hi mean, diffs)


@dataclass
class Effect:
    attr: str
    values: list[str]
    numeric: bool
    contrasts: list[Contrast]
    exact: bool  # matched groups found (else nearest configs)
    ignored_replicates: list[str]
    ignored_ids: list[str]
    ignored_derived: list[str]
    noise: float | None
    noise_groups: int
    n_runs: int
    near: list = field(default_factory=list)  # with exact groups: other configs' nearest (confounded) pairs

    @property
    def deltas(self) -> list[float]:
        return [d for c in self.contrasts for d in c.deltas]

    @property
    def sigmas(self) -> list[float]:
        return [s for c in self.contrasts for s in c.sigmas]


def pooled_sd(y: pd.Series, grp: pd.Series) -> tuple[float | None, int]:
    """Pooled within-group standard deviation over groups of 2+ runs."""
    ss, df, k = 0.0, 0, 0
    for _, v in y.groupby(grp):
        v = v.dropna().astype(float)
        if len(v) >= 2:
            ss += float(((v - v.mean()) ** 2).sum())
            df += len(v) - 1
            k += 1
    return (math.sqrt(ss / df), k) if df else (None, 0)


def _order(values: list[str], numeric: bool) -> list[str]:
    if numeric:
        return sorted(values, key=lambda v: (v == MISSING, float(v) if v != MISSING else 0.0))
    if set(values) <= {"yes", "no"}:
        return sorted(values, key=lambda v: v == "yes")
    return sorted(values)


def effect(X: pd.DataFrame, y: pd.Series, attr: str, direction: int, max_diffs: int = 3) -> Effect:
    """Matched contrasts of `attr` on y (oriented by direction) among the runs of X."""
    y = y.reindex(X.index).astype(float)
    ok = y.notna() & np.isfinite(y)
    X, y = X[ok], y[ok]
    X = X.loc[:, [c for c in X.columns if X[c].nunique() > 1 or c == attr]]
    others = [c for c in X.columns if c != attr]
    ids = identifiers(X[others]) if others else []
    rest = [c for c in others if c not in ids]
    reps = replicates(X[rest + [attr]], y, skip=[attr]) if rest else []
    rest = [c for c in rest if c not in reps]
    der = derived(X, attr, rest)
    key = [c for c in rest if c not in der]
    numeric = as_number(X[attr]) is not None and X[attr].nunique() > 2
    values = _order(list(X[attr].unique()), numeric)
    # noise: spread of runs identical in every non-replicate factor
    noise, ng = pooled_sd(y, _groups(X, [c for c in X.columns if c not in reps and c not in ids]))
    cfg = _groups(X, key)
    contrasts: dict[tuple, Contrast] = {}

    def add(lo, hi, lo_ids, hi_ids, diffs):
        a, b = y[lo_ids], y[hi_ids]
        c = contrasts.setdefault((lo, hi), Contrast(lo, hi))
        c.deltas.append(direction * (float(b.mean()) - float(a.mean())))
        c.sigmas.append(noise * math.sqrt(1 / len(a) + 1 / len(b)) if noise else float("nan"))
        c.pairs.append((list(lo_ids), list(hi_ids), float(a.mean()), float(b.mean()), diffs))

    def pairs_of(vals):
        vals = _order(vals, numeric)
        if numeric or set(vals) <= {"yes", "no"}:
            return list(zip(vals, vals[1:]))
        return list(combinations(vals, 2))

    for _, idx in X.groupby(cfg).groups.items():
        sub = X.loc[idx, attr]
        if sub.nunique() < 2:
            continue
        for lo, hi in pairs_of(list(sub.unique())):
            add(lo, hi, sub.index[sub == lo], sub.index[sub == hi], [])
    exact = bool(contrasts)
    near: list[tuple] = []  # configs left out of exact groups: their nearest counterparts, for information
    if key:
        cols = key + [attr]
        cid = _group_ids(X, cols)
        first = pd.Series(range(len(X)), index=X.index).groupby(cid).first()  # one row per config
        in_exact = set(_group_ids(X, key)[np.isin(np.arange(len(X)), [X.index.get_loc(r) for c in contrasts.values()
                                                                       for p in c.pairs for r in p[0] + p[1]])])
        K = np.column_stack([_code(X, c) for c in key])[first.to_numpy()]
        kid = _group_ids(X, key)[first.to_numpy()]
        free = ~np.isin(kid, list(in_exact))  # configs not already in an exact matched group
        av = _code(X, attr)[first.to_numpy()]
        cand = []  # (n differing factors, i, j), computed in row chunks to bound memory
        u = len(K)
        for s0 in range(0, u, 128):
            D = (K[s0:s0 + 128, None, :] != K[None, :, :]).sum(axis=2)
            rows_ = np.arange(s0, min(s0 + 128, u))[:, None]
            ok = ((av[s0:s0 + 128, None] != av[None, :]) & (np.arange(u)[None, :] > rows_) & (D <= max_diffs)
                  & (D > 0) & free[s0:s0 + 128, None] & free[None, :])
            for i, j in zip(*np.nonzero(ok)):
                cand.append((int(D[i, j]), s0 + int(i), int(j)))
        if cand:
            best = min(c[0] for c in cand)
            used: set = set()  # disjoint pairs only: a config reused in many pairs is not more evidence
            for i, j in sorted((i, j) for d_, i, j in cand if d_ == best):
                if i in used or j in used:
                    continue
                used |= {i, j}
                ri, rj = X.index[first.iloc[i]], X.index[first.iloc[j]]
                a_, b_ = X.loc[ri], X.loc[rj]
                lo, hi = (a_, b_) if _order([a_[attr], b_[attr]], numeric)[0] == a_[attr] else (b_, a_)
                gi, gj = first.index[i], first.index[j]
                mlo, mhi = (cid == gi, cid == gj) if lo is a_ else (cid == gj, cid == gi)
                diff = [(c, lo[c], hi[c]) for c in key if lo[c] != hi[c]]
                if exact:
                    ya, yb = float(y[X.index[mlo]].mean()), float(y[X.index[mhi]].mean())
                    near.append((list(X.index[mlo]), list(X.index[mhi]), ya, yb, diff))
                else:
                    add(lo[attr], hi[attr], X.index[mlo], X.index[mhi], diff)
    order = {v: i for i, v in enumerate(values)}
    cs = sorted(contrasts.values(), key=lambda c: (-len(c.deltas), order.get(c.lo, 0), order.get(c.hi, 0)))
    return Effect(attr, values, numeric, cs, exact, reps, ids, der, noise, ng, len(X), near)


def verdict(deltas: list[float], sigmas: list[float]) -> tuple[str, str]:
    """(verdict, qualifier): helps / hurts / no clear effect / insufficient evidence.
    deltas are oriented (> 0 = better); sigmas their noise (nan when unknown)."""
    d = np.array(deltas, float)
    n = len(d)
    if n == 0:
        return "insufficient evidence", "no comparable runs"
    s = np.array(sigmas, float)
    known = n == len(s) and bool(np.isfinite(s).all()) and bool((s > 0).all())
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    if pos + neg == 0:
        return "no clear effect", "no difference in any pair"
    if known and not (np.abs(d) > 2 * s).any():
        return "no clear effect", "all differences within 2x noise"
    if pos == neg or max(pos, neg) / n < 0.75:
        return "no clear effect", f"mixed signs ({pos} better, {neg} worse)"
    word = "helps" if pos > neg else "hurts"
    if n == 1:
        return word, "weak evidence: 1 pair" + (", beyond 2x noise" if known else ", noise unknown")
    if known:
        sig = int(((np.sign(d) == (1 if pos > neg else -1)) & (np.abs(d) > 2 * s)).sum())
        if sig >= 2 and sig / n >= 0.75:
            return word, f"{sig}/{n} pairs beyond 2x noise"
    if n < 3:
        return word, f"weak evidence: {n} pairs"
    from scipy.stats import binomtest
    p = binomtest(max(pos, neg), pos + neg, 0.5).pvalue if pos + neg else 1.0
    return word, (f"sign test p={p:.2g}" if p < 0.1 else f"weak evidence: sign test p={p:.2g}")


def find_factor(X: pd.DataFrame, attribute: str) -> tuple[str | None, str | None]:
    """Resolve an attribute argument against a factor table: (column, value for key=value) or (None, None).
    Accepts a param key, a name attribute or one of its merged tokens, a wide-table column name
    (param_x / attr_x), and key=value."""
    a = str(attribute).strip()
    val = None
    if "=" in a:
        a, val = (x.strip() for x in a.split("=", 1))
    cand = [a, re.sub(r"^(param|attr)_", "", a)]
    cols = list(X.columns)
    for c in cand:
        for col in cols:
            base = col.split(":", 1)[1] if col.startswith("name:") else col
            if base == c or base.lower() == c.lower():
                return col, val
    low = cand[-1].lower()
    for col in cols:
        if col.startswith("name:") and low in col[5:].split("_"):
            return col, val
    sane = re.sub(r"[^0-9a-z]+", "_", low).strip("_")
    for col in cols:
        if re.sub(r"[^0-9a-z]+", "_", col.split(":", 1)[-1].lower()).strip("_") == sane:
            return col, val
    return None, None
