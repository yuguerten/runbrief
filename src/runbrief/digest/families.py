"""Metric families and main-metric candidates (the `metric_families` table).

A family is the quantity a metric measures, whatever split or namespace it is logged under:
`eval/loss`, `train/loss` and `train/train_loss` are family `loss`; `val_rmse` and `validation_0-rmse` are
`rmse`. It comes from the name structure: tokens after removing split words (train / val / eval / test ...)
and namespace segments (a leading `prefix/` shared by several metrics, like a logging group).
Two keys of one family and split that no run logs together are aliases of the same quantity
(`eval/wer` vs `eval_wer`).

Direction comes from the experiment's metric semantics (tags, name vocabulary, curve trends) and, when
those say nothing, from co-movement: the final values of a quality-looking metric track a metric of
known direction across runs (|Spearman rho| >= 0.8 over 5+ runs).

Main-metric candidates: one per family (held-out split first), quality metrics with a known direction,
logged by at least half as many runs as the best-covered one. The primary metric comes first.
"""
from __future__ import annotations

import re
import warnings
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import OTHER_TOKENS, SYSTEM_TOKENS, family_rank, name_direction

SPLITS = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val",
          "eval": "val", "evaluation": "val", "dev": "val", "test": "test", "testing": "test", "holdout": "test"}
SPLIT_ORDER = {"val": 0, None: 1, "test": 2, "train": 3}
_TOK = re.compile(r"[-_/.@\s:]+")
MAX_ALTERNATIVES = 3


@dataclass
class Family:
    metric: str
    family: str
    split: str | None


def namespaces(metrics) -> set[str]:
    """Leading `prefix/` segments shared by 3+ metrics (or by all of them): logging groups, not meaning."""
    lead = Counter(m.split("/", 1)[0].lower() for m in metrics if "/" in m)
    n = len(list(metrics))
    return {p for p, c in lead.items() if c >= 3 or (c >= 2 and c == n)}


def family_of(metric: str, ns: set[str] | None = None) -> Family:
    segs = [s for s in metric.split("/") if s]
    split = None
    for s in segs:  # a split word anywhere in the name
        for t in _TOK.split(s.lower()):
            if t in SPLITS:
                split = split or SPLITS[t]
    if len(segs) > 1 and (ns is None or segs[0].lower() in ns or segs[0].lower() in SPLITS):
        segs = segs[1:]
    toks, prev = [], None
    for t in _TOK.split("/".join(segs).lower()):
        if not t:
            continue
        if t in SPLITS or (prev in SPLITS and t.isdigit()) or (len(t) == 1 and t.isalpha()):
            prev = t
            continue
        toks.append(t)
        prev = t
    fam = "_".join(toks) or metric.lower()
    return Family(metric, fam, split)


def _spearman(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    ok = a.notna() & b.notna() & np.isfinite(a.astype(float)) & np.isfinite(b.astype(float))
    n = int(ok.sum())
    if n < 5 or a[ok].nunique() < 3 or b[ok].nunique() < 3:
        return float("nan"), n
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(a[ok].rank().corr(b[ok].rank())), n


def is_quality(metric: str, role: str | None = None) -> bool:
    """Not a system / bookkeeping series (lr, epoch, runtime ...)."""
    if role in ("system",):
        return False
    d, why = name_direction(metric)
    if d:
        return True
    toks = set(_TOK.split(metric.lower()))
    return not (toks & (OTHER_TOKENS | SYSTEM_TOKENS)) and not why.startswith("not a quality")


SURROGATE = {"loss", "nll", "logloss", "crossentropy", "entropy", "perplexity", "ppl", "kl", "kullback"}


def is_surrogate(metric: str) -> bool:
    """An optimisation objective (loss-like) rather than a task metric: ranked after task metrics."""
    return bool(set(_TOK.split(metric.lower())) & SURROGATE) or metric.lower().endswith("loss")


def build_families(sem: pd.DataFrame, finals: pd.DataFrame, primary: str | None = None) -> pd.DataFrame:
    """One row per metric of one experiment.

    sem: metric -> direction (up/down/unknown), role, reason (the experiment's metric semantics).
    finals: run x metric table of final values (runs that compete).
    Returns metric, family, split, direction (+1/-1/0), direction_source, n_runs, aliases, candidate
    (rank among main-metric candidates, 0 = first, NaN = not a candidate)."""
    metrics = sorted(set(sem.index) | set(finals.columns))
    ns = namespaces(metrics)
    cover = {m: int(finals[m].notna().sum()) if m in finals.columns else 0 for m in metrics}
    rows = {}
    for m in metrics:
        f = family_of(m, ns)
        d_word = str(sem.at[m, "direction"]) if m in sem.index else "unknown"
        role = str(sem.at[m, "role"]) if m in sem.index else None
        d = {"up": 1, "down": -1}.get(d_word, 0)
        reason = str(sem.at[m, "reason"]) if m in sem.index and "reason" in sem.columns else ""
        src = ("curves" if "inferred from curves" in reason else "name") if d else ""
        rows[m] = dict(metric=m, family=f.family, split=f.split, direction=d, direction_source=src,
                       n_runs=cover[m], quality=is_quality(m, role) and role != "system", role=role)
    # co-movement fallback for quality-looking metrics without a direction
    known = [m for m, r in rows.items() if r["direction"] and r["quality"] and m in finals.columns]
    for m, r in rows.items():
        if r["direction"] or not r["quality"] or m not in finals.columns:
            continue
        best = None
        for k in known:
            rho, n = _spearman(finals[m], finals[k])
            if np.isfinite(rho) and abs(rho) >= 0.8 and (best is None or abs(rho) > abs(best[1])):
                best = (k, rho, n)
        if best:
            k, rho, n = best
            r["direction"] = int(np.sign(rho)) * rows[k]["direction"]
            r["direction_source"] = f"co-moves with {k} (rho {rho:.2f}, {n} runs)"
    # aliases: same family and split, never logged by the same run
    logged = {m: set(finals.index[finals[m].notna()]) if m in finals.columns else set() for m in metrics}
    by_fs: dict[tuple, list[str]] = {}
    for m, r in rows.items():
        by_fs.setdefault((r["family"], r["split"]), []).append(m)
    for grp in by_fs.values():
        for m in grp:
            al = [o for o in grp if o != m and logged[m] and logged[o] and not (logged[m] & logged[o])]
            rows[m]["aliases"] = ",".join(al)
    # main-metric candidates: one per family, held-out first
    cands = [r for r in rows.values() if r["direction"] and r["quality"] and r["n_runs"] > 0]
    # only the most reliable direction source present: names / tags, else curve trends, else co-movement
    for tier in ("name", "curves"):
        if any(r["direction_source"] == tier for r in cands):
            cands = [r for r in cands if r["direction_source"] == tier]
            break
    out = pd.DataFrame(list(rows.values()))
    out["candidate"] = np.nan
    if cands:
        top = max(r["n_runs"] for r in cands)
        cands = [r for r in cands if r["n_runs"] >= 0.5 * top]
        held = any(r["split"] != "train" for r in cands)
        if held:
            cands = [r for r in cands if r["split"] != "train"]

        def key(r):
            return (r["metric"] != primary, SPLIT_ORDER.get(r["split"], 1), is_surrogate(r["metric"]),
                    family_rank(r["metric"]),
                    -r["n_runs"], len(r["metric"]), r["metric"])
        seen, ranked = set(), []
        for r in sorted(cands, key=key):
            if r["family"] in seen and r["metric"] != primary:
                continue
            seen.add(r["family"])
            ranked.append(r["metric"])
        out["candidate"] = out["metric"].map({m: i for i, m in enumerate(ranked)})
    if "aliases" not in out.columns:
        out["aliases"] = ""
    return out[["metric", "family", "split", "direction", "direction_source", "n_runs", "aliases", "candidate"]]


def best_run(values: pd.Series, direction: int):
    v = values.astype(float)
    v = v[np.isfinite(v) & (v.abs() < 1e300)]
    if not len(v) or not direction:
        return None
    return v.idxmax() if direction > 0 else v.idxmin()


def write_families(con) -> int:
    """Recompute the metric_families table (needs experiment_metrics and run_features)."""
    from .. import store
    have = store.tables(con)
    if not {"experiment_metrics", "run_features", "runs"} <= have:
        return 0
    sem = con.execute("select experiment_id, metric, direction, role, reason from experiment_metrics").df()
    skip = set()
    if "run_groups" in have:  # sweep parents, seed/fold children and resumed segments do not compete
        skip = {r for r, in con.execute(
            "select run_id from run_groups where kind in ('sweep', 'repeat', 'segment')").fetchall()}
    f = con.execute("select f.run_id, r.experiment_id, f.metric, f.final from run_features f "
                    "join runs r using (run_id)").df()
    f = f[~f["run_id"].isin(skip)]
    out = []
    for eid, s in sem.groupby("experiment_id"):
        fe = f[f["experiment_id"] == eid].drop_duplicates(["run_id", "metric"])
        fin = fe.pivot(index="run_id", columns="metric", values="final") if len(fe) else pd.DataFrame()
        fin.columns.name = None
        prim = s.loc[s["role"] == "primary", "metric"]
        fam = build_families(s.set_index("metric"), fin.astype(float), str(prim.iloc[0]) if len(prim) else None)
        fam.insert(0, "experiment_id", str(eid))
        out.append(fam)
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["experiment_id", "metric", "family", "split", "direction", "direction_source", "n_runs",
                 "aliases", "candidate"])
    con.execute("DROP TABLE IF EXISTS metric_families")
    con.register("_fam_tmp", df)
    con.execute("CREATE TABLE metric_families AS SELECT experiment_id::VARCHAR AS experiment_id, metric::VARCHAR "
                "AS metric, family::VARCHAR AS family, split::VARCHAR AS split, direction::INTEGER AS direction, "
                "direction_source::VARCHAR AS direction_source, n_runs::INTEGER AS n_runs, aliases::VARCHAR "
                "AS aliases, candidate::INTEGER AS candidate FROM _fam_tmp")
    con.unregister("_fam_tmp")
    return len(df)
