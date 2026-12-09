"""leaderboard: top-k runs of an experiment by a final metric."""
from __future__ import annotations

import numpy as np
import pandas as pd

from runbrief.server.context import Ctx, ToolError, parse_k, parse_status
from runbrief.server.format import fit_rows, fmt, fmt_final, fmt_param, n_tokens, table
from runbrief.server.limits import BUDGETS, MAX_K
from runbrief.server.params import readable, top_varying
from runbrief.server.queries.metricline import metric_line


def _group_scope(ctx: Ctx, exp: str, group, st) -> tuple[pd.DataFrame, str]:
    """group: a parent run (alias / name / id) -> its children; or 'tag=value' -> runs with that tag."""
    g = str(group).strip()
    if "=" in g and not g.lower().startswith("r"):
        k_, v_ = (x.strip() for x in g.split("=", 1))
        ids = [r for r, in ctx.con.execute("select run_id from tags where key = ? and value = ?", [k_, v_]).fetchall()]
        er = ctx.exp_runs(exp, st)
        er = er.loc[er.index.isin(ids)]
        if er.empty:
            raise ToolError(f"No runs in {exp} with tag {k_}={v_}.")
        return er, f" with tag {k_}={v_}"
    pid = ctx.run_id(g)
    kids = ctx.children(pid)
    if not kids:
        raise ToolError(f"{ctx.ident(pid)} has no child runs. group= takes a sweep or repeats parent, "
                        "or tag=value.")
    er = ctx.runs.loc[kids]
    if st:
        er = er[er["status"] == st]
    return er, f" under {ctx.ident(pid)}"


def leaderboard(ctx: Ctx, experiment, metric, k, status, group=None) -> str:
    exp = ctx.experiment(experiment)
    metric = ctx.metric_for(exp, metric)
    st = parse_status(status)
    k = parse_k(k)
    scope = ""
    if group is not None and str(group).strip():
        er, scope = _group_scope(ctx, exp, group, st)
    else:
        er = ctx.candidates(exp, st)
    if er.empty:
        return f"No {st or ''} runs in {exp}. Status counts: overview('{exp}')."
    f = ctx.features(metric, er.index)
    f = f.loc[[r for r in er.index if r in f.index]].copy()
    if f.empty:
        return f"No '{metric}' values for {st or 'any'} runs in {exp}."
    direction = ctx.direction(exp, metric)
    f["final"] = f["final"].astype(float)
    f["_key"] = f["final"].where(np.isfinite(f["final"]))
    if direction:
        f = f.sort_values("_key", ascending=direction < 0, na_position="last", kind="stable")
    top = f.head(k)
    p, hidden = readable(ctx.params(top.index).reindex(top.index))
    var, n_more = top_varying(p, 8) if len(top) > 1 else ([], 0)
    tags = ctx.tags(top.index)
    header = ["run", "final", "best"] + var + (["tags"] if tags else [])
    rows = []
    for rid, x in top.iterrows():
        row = [ctx.sanitize(ctx.ident(rid)), fmt_final(x["final"]), fmt(x["best"]) if direction else "-"]
        row += [fmt_param(p.at[rid, c]) for c in var]
        if tags:
            row.append(",".join(tags.get(rid, [])) or "-")
        rows.append(row)
    lines = table(header, rows)
    order = f"top {len(top)}" if direction else f"{len(top)} unranked"
    head = [f"{exp}{scope}: {order} of {len(f)} {st or 'ALL'} runs by final {metric} "
            f"({ctx.dir_text(exp, metric)})", metric_line(ctx, exp, metric, f.index)] + lines[:1]
    foot = []
    part = ctx.partition(exp) if not scope else None
    if part:
        head.insert(2, f"WARNING: runs are per {part[0]} ({part[1]} values); {metric} is not comparable across "
                       f"{part[0]}s. Rank within one: leaderboard(..., group='{part[0]}=<value>').")
    if len(f) > len(top):
        foot.append(f"(+{len(f) - len(top)} more runs, use k={min(len(f), MAX_K)})")
    const = len(p.columns) - len(var) - n_more
    if n_more:
        foot.append(f"{n_more} more varying params not shown (set for fewer runs).")
    if const or hidden:
        foot.append(f"{const + hidden} other params identical, None or too long to show; run(alias) shows all.")
    out = fit_rows(head, lines[1:], [], BUDGETS["leaderboard"] - n_tokens("\n".join(foot)),
                   lambda s, h: f"(+{h} more rows cut at token cap, use k={max(s, 1)})")
    if "cut at token cap" in out:
        foot = foot[1:] if len(f) > len(top) else foot
    return "\n".join([out] + foot)
