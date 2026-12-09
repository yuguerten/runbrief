"""what_matters: which params explain the final metric (binned adjusted R2)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from runbrief.server.context import Ctx
from runbrief.server.format import fit_rows, fmt, fmt_param, table
from runbrief.server.limits import BUDGETS
from runbrief.server.params import readable, typed, varying
from runbrief.server.queries.metricline import metric_line
from runbrief.server.queries.noise import noise_level


def _effect_numeric(x: pd.Series, y: pd.Series, lib: bool):
    """Return (adj_r2, text) for a numeric param."""
    n = len(x)
    if x.nunique() <= 6:
        groups = x
        edges = None
    else:
        nb = int(min(5, max(2, n // 6)))
        groups, edges = pd.qcut(x, nb, labels=False, retbins=True, duplicates="drop")
    means = y.groupby(groups).mean().sort_index()
    if len(means) < 2:
        return 0.0, ""
    r2 = _adj_r2(y, groups, len(means))
    s = -1 if lib else 1
    g = means * s
    spread = g.max() - g.min()
    good = np.nonzero((g >= g.max() - 0.25 * spread).to_numpy())[0]
    last = len(means) - 1
    keys = list(means.index)

    def upper(i):
        return edges[i + 1] if edges is not None else keys[i]

    def lower(i):
        return edges[i] if edges is not None else keys[i]

    contiguous = len(good) == good[-1] - good[0] + 1
    best_v, worst_v = fmt(means.iloc[int(np.argmax(g))]), fmt(means.iloc[int(np.argmin(g))])
    tail = f" (best {best_v}, worst {worst_v})"
    if not contiguous:
        return r2, "no clear direction" + tail
    if good[0] == 0 and good[-1] < last:
        return r2, f"higher → worse above {fmt_param(upper(good[-1]))}" + tail
    if good[-1] == last and good[0] > 0:
        return r2, f"lower → worse below {fmt_param(lower(good[0]))}" + tail
    if good[0] > 0 and good[-1] < last:
        return r2, f"best in {fmt_param(lower(good[0]))}–{fmt_param(upper(good[-1]))}, worse outside" + tail
    return r2, "flat" + tail


def _adj_r2(y: pd.Series, groups: pd.Series, k: int) -> float:
    n = len(y)
    tot = ((y - y.mean()) ** 2).sum()
    if tot == 0 or n - k <= 0:
        return 0.0
    within = sum(((g - g.mean()) ** 2).sum() for _, g in y.groupby(groups))
    r2 = 1 - within / tot
    return max(0.0, 1 - (1 - r2) * (n - 1) / (n - k))


def what_matters(ctx: Ctx, experiment, metric) -> str:
    exp = ctx.experiment(experiment)
    metric = ctx.metric_for(exp, metric)
    direction = ctx.direction(exp, metric)
    if not direction:
        return f"{metric}: direction unknown in {exp}. Set runbrief.direction to rank effects."
    fin = ctx.candidates(exp, "FINISHED")
    f = ctx.features(metric, fin.index)["final"].astype(float)
    bad = int((~np.isfinite(f)).sum())
    f = f[np.isfinite(f)]
    if len(f) < 6:
        return f"Only {len(f)} finished runs with finite {metric} in {exp}: too few to rank params."
    p, _ = readable(ctx.params(f.index).reindex(f.index))
    lib = direction < 0
    mline = metric_line(ctx, exp, metric, f.index)
    part = ctx.partition(exp)
    if part:  # runs on different series/datasets: rank within each group (1 = best of its group)
        grp = pd.Series({r: v for r, v in ctx.con.execute(
            "select run_id, value from tags where key = ? and run_id in (select unnest(?))",
            [part[0], list(f.index)]).fetchall()}).reindex(f.index)
        f = (f * direction).groupby(grp).rank(pct=True)
        metric, lib = f"within-{part[0]} rank of {metric} (1 = best)", False
    res = []
    for c in varying(p):
        x = typed(p[c])
        ok = x.notna()
        if ok.sum() < 6:
            continue
        if pd.api.types.is_numeric_dtype(x):
            r2, txt = _effect_numeric(x[ok], f[ok], lib)
        else:
            means = f[ok].groupby(x[ok]).mean().sort_values(ascending=lib)
            r2 = _adj_r2(f[ok], x[ok], len(means))
            txt = f"best {means.index[0]} {fmt(means.iloc[0])} vs {means.index[-1]} {fmt(means.iloc[-1])}"
        res.append((r2, c, txt))
    res.sort(reverse=True)
    sigma, _ = noise_level(ctx, exp, metric)
    head = [f"{exp}: what drives final {metric} ({len(f)} finished runs"
            + (f", {bad} non-finite excluded" if bad else "") + ")", mline]
    strong = [r for r in res if r[0] >= 0.05]
    weak = [r[1] for r in res if r[0] < 0.05]
    lines = table(["param", "R2", "effect"], [[c, f"{r2:.2f}", t] for r2, c, t in strong])
    foot = []
    if weak:  # strong rows come first: the weak list gets at most 8 names
        foot.append(f"no clear effect (R2<0.05): " + ", ".join(weak[:8])
                    + (f" (+{len(weak) - 8} more)" if len(weak) > 8 else ""))
    foot.append("R2: variance share explained by each param alone."
                + (f" Noise ~{fmt(sigma)}." if sigma else ""))
    if not strong:
        return "\n".join(head + ["No param explains more than 5% of the variance."] + foot)
    return fit_rows(head + lines[:1], lines[1:], foot, BUDGETS["what_matters"],
                    lambda s, h: f"(+{h} more params cut at token cap)")
