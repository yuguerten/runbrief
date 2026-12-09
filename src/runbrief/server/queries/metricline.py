"""The one line every ranking or judging tool prints about its metric choice:
`metric: <used> (<direction>); alternatives: <a>, <b> (best differs: yes/no)`."""
from __future__ import annotations

import pandas as pd

from runbrief.digest.families import MAX_ALTERNATIVES, best_run, build_families
from runbrief.server.context import DIR_TEXT, Ctx


def finals_table(ctx: Ctx, run_ids) -> pd.DataFrame:
    """run x metric final values (run_features, else metrics_latest)."""
    ids = list(run_ids)
    if not ids:
        return pd.DataFrame()
    if ctx.has("run_features"):
        f = ctx.df("select run_id, metric, final from run_features where run_id in (select unnest(?))", [ids])
    elif ctx.has("metrics_latest"):
        f = ctx.df("select run_id, key as metric, value as final from metrics_latest "
                   "where run_id in (select unnest(?))", [ids])
    else:
        return pd.DataFrame(index=ids)
    f = f.drop_duplicates(["run_id", "metric"])
    t = f.pivot(index="run_id", columns="metric", values="final").reindex(ids)
    t.columns.name = None
    return t.astype(float)


def families(ctx: Ctx, exp: str) -> pd.DataFrame:
    """metric_families rows of one experiment (digest table when present, else computed now)."""
    cache = ctx.__dict__.setdefault("_families", {})
    if exp in cache:
        return cache[exp]
    eid = ctx.runs.loc[ctx.runs["experiment_name"] == exp, "experiment_id"]
    eid = str(eid.iloc[0]) if len(eid) else None
    fam = None
    if ctx.has("metric_families") and eid is not None:
        fam = ctx.df("select * exclude (experiment_id) from metric_families where experiment_id = ?", [eid])
    if fam is None or fam.empty:
        fam = build_families(ctx.semantics(exp), finals_table(ctx, ctx.candidates(exp).index), ctx.primary(exp))
    fam = fam.set_index("metric", drop=False)
    cache[exp] = fam
    return fam


def candidates(ctx: Ctx, exp: str) -> list[str]:
    fam = families(ctx, exp)
    c = fam[fam["candidate"].notna()].sort_values("candidate")
    return c["metric"].tolist()


def direction_of(ctx: Ctx, exp: str, metric: str) -> int:
    d = ctx.direction(exp, metric)
    if d:
        return d
    fam = families(ctx, exp)
    return int(fam.at[metric, "direction"]) if metric in fam.index else 0


def metric_line(ctx: Ctx, exp: str, metric: str, run_ids=None) -> str:
    """One line: the metric used, its direction, the other main-metric candidates and whether the best
    run of run_ids (default: the experiment's competing runs) changes under any of them."""
    ids = list(run_ids) if run_ids is not None else list(ctx.candidates(exp).index)
    d = ctx.direction(exp, metric)
    dtext = DIR_TEXT[d] if d else DIR_TEXT[direction_of(ctx, exp, metric)]
    alts = [m for m in candidates(ctx, exp) if m != metric][:MAX_ALTERNATIVES]
    if not alts:
        return f"metric: {metric} ({dtext}); alternatives: none"
    fin = finals_table(ctx, ids)
    ref = best_run(fin[metric], direction_of(ctx, exp, metric)) if metric in fin.columns else None
    picks: dict[str, list[str]] = {}
    for m in alts:
        b = best_run(fin[m], direction_of(ctx, exp, m)) if m in fin.columns else None
        if b is not None and ref is not None and b != ref:
            picks.setdefault(b, []).append(m)
    differs = [f"{', '.join(ms)} pick{'s' if len(ms) == 1 else ''} {ctx.ident(b)}" for b, ms in picks.items()]
    verdict = "yes: " + "; ".join(differs) if differs else "no"
    return f"metric: {metric} ({dtext}); alternatives: {', '.join(alts)} (best differs: {verdict})"


def ambiguous_best(ctx: Ctx, exp: str) -> str | None:
    """`exp (metric)` when the best finished run under the primary differs from the best under another
    main-metric candidate, else None."""
    p = ctx.primary(exp)
    if not p:
        return None
    ids = ctx.candidates(exp, "FINISHED").index
    alts = [m for m in candidates(ctx, exp) if m != p][:MAX_ALTERNATIVES]
    if not alts or not len(ids):
        return None
    fin = finals_table(ctx, ids)
    ref = best_run(fin[p], direction_of(ctx, exp, p)) if p in fin.columns else None
    for m in alts:
        b = best_run(fin[m], direction_of(ctx, exp, m)) if m in fin.columns else None
        if b is not None and ref is not None and b != ref:
            return f"{exp} ({m})"
    return None
