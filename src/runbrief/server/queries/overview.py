"""list_experiments and overview."""
from __future__ import annotations

import numpy as np
import pandas as pd

from runbrief.server.context import Ctx
from runbrief.server.format import fit_rows, fmt, fmt_param, n_tokens, table
from runbrief.server.limits import BUDGETS, STATUSES
from runbrief.server.params import readable, top_varying, typed, varying
from runbrief.server.queries.metricline import ambiguous_best, metric_line


def list_experiments(ctx: Ctx) -> str:
    exps = ctx.experiments
    if not exps:
        return "No experiments in the mirror yet. Run sync."
    fail = ctx.failures(ctx.runs.index)
    rows = []
    for exp, runs in ctx.runs.groupby("experiment_name", sort=True):
        metric = ctx.primary(exp)
        direction = ctx.direction(exp, metric) if metric else 0
        best = "-"
        if direction:
            f = ctx.features(metric, ctx.candidates(exp, "FINISHED").index)["final"].astype(float)
            f = f[np.isfinite(f) & (f.abs() < 1e300)]
            if len(f):
                rid = f.idxmin() if direction < 0 else f.idxmax()
                best = f"{metric} {fmt(f[rid])} {ctx.ident(rid)}"
        rows.append([exp, str(len(runs)), best, str(int(fail.index.isin(runs.index).sum()))])
    lines = table(["experiment", "runs", "best final primary", "failures"], rows)
    head = [f"{len(exps)} experiments ({len(ctx.runs)} runs). Next: overview(experiment)."]
    if ctx.unreadable:
        head.append(ctx.unreadable)
    amb = [a for a in (ambiguous_best(ctx, e) for e in exps) if a]
    foot = ([f"best run changes with the metric choice in: {', '.join(amb[:6])}"
             + (f" (+{len(amb) - 6})" if len(amb) > 6 else "") + "; leaderboard(experiment) lists alternatives"]
            if amb else [])
    return fit_rows(head + lines[:1], lines[1:], foot, BUDGETS["list_experiments"],
                    lambda s, h: f"(+{h} more experiments cut at token cap)")


def _param_ranges(p: pd.DataFrame, cols: list[str]) -> str:
    parts = []
    for c in cols:
        v = typed(p[c]).dropna()
        part = f" [set in {len(v)}/{len(p)}]" if len(v) < len(p) else ""
        if pd.api.types.is_numeric_dtype(v):
            parts.append(f"{c} {fmt_param(v.min())}–{fmt_param(v.max())}{part}")
            continue
        else:
            vals = v.value_counts().index.tolist()
            parts.append(f"{c} {{{','.join(fmt_param(x)[:16] for x in vals[:4])}{',...' if len(vals) > 4 else ''}}}{part}")
    return ", ".join(parts)


def overview(ctx: Ctx, experiment) -> str:
    exp = ctx.experiment(experiment)
    er = ctx.exp_runs(exp)
    counts = er["status"].value_counts()
    st = ", ".join(f"{s} {int(counts[s])}" for s in STATUSES if s in counts)
    st += "".join(f", {s} {int(n)}" for s, n in counts.items() if s not in STATUSES)
    p, hidden = readable(ctx.params(ctx.candidates(exp).index))
    allvar = varying(p) if len(p) else []
    var, _ = top_varying(p, len(allvar)) if len(p) else ([], 0)
    const = [c for c in p.columns if c not in allvar]
    lines = [f"{exp}: {len(er)} runs ({st})"]
    fin = ctx.candidates(exp, "FINISHED")
    metric = ctx.primary(exp)
    if metric:
        lines.append(metric_line(ctx, exp, metric, fin.index))
    direction = ctx.direction(exp, metric) if metric else 0
    if direction and len(fin):
        f = ctx.features(metric, fin.index)["final"].astype(float)
        f = f[np.isfinite(f)]
        if len(f):
            rid = f.idxmin() if direction < 0 else f.idxmax()
            lines.append(f"best final {metric}: {fmt(f[rid])} ({ctx.ident(rid)}), "
                         f"median {fmt(f.median())}")
    has_mem = ctx.has("experiment_memory")
    shown = 4 if has_mem else 8  # the memory already lists explored ranges
    more = f" (+{len(var) - shown} more)" if len(var) > shown else ""
    lines.append(f"varying params ({len(var)}): {_param_ranges(p, var[:shown]) + more if var else 'none'}")
    if const or hidden:
        lines.append(f"constant params: {len(const)}" + (f", {hidden} None/long params hidden" if hidden else "")
                     + " (see run(alias))")
    lines.append("next: leaderboard, what_matters, failures")
    mem = None
    if ctx.has("experiment_memory"):
        eid = er["experiment_id"].iloc[0] if len(er) else None
        m = ctx.con.execute("select summary from experiment_memory where experiment_id = ?", [eid]).fetchone()
        mem = m[0] if m else None
    if mem:
        lines = [l for l in lines if not l.startswith("best final")]
        room = BUDGETS["overview"] - n_tokens("\n".join(lines)) - 15
        # whole memory lines only: a cut mid-line could split a run identity
        kept = []
        for ln in ctx.sanitize(mem).strip().split("\n"):
            if ln.startswith(f"{exp}: ") and " runs (" in ln:
                continue  # run counts: already the first overview line
            segs = ln.split("; ")
            while segs and n_tokens("\n".join(kept + ["; ".join(segs)])) > max(room, 20):
                segs.pop()  # shorten at "; " boundaries (never mid-identity); else skip the line
            if segs:
                kept.append("; ".join(segs) + (" ..." if "; ".join(segs) != ln else ""))
        if kept:
            lines.insert(1, "memory: " + "\n".join(kept))
    return "\n".join(lines)
