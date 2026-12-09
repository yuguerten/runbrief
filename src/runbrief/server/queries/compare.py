"""compare: 2-6 runs side by side with a noise-aware significance verdict."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from runbrief.server.context import Ctx, ToolError
from runbrief.server.format import fmt, fmt_final, fmt_param, n_tokens, table
from runbrief.server.limits import BUDGETS, MAX_COMPARE
from runbrief.server.params import readable, varying
from runbrief.server.queries.metricline import metric_line
from runbrief.server.queries.noise import noise_level


def _parse_runs(runs) -> list[str]:
    if runs is None:
        return []
    if isinstance(runs, str):
        return [r for r in re.split(r"[,;]\s*|\s+(?=r\d+(?:\s|$))", runs.strip()) if r]
    return [str(ref).strip() for ref in runs if str(ref).strip()]



def compare(ctx: Ctx, runs) -> str:
    refs = _parse_runs(runs)
    if len(refs) < 2:
        raise ToolError("compare needs at least 2 run aliases, e.g. compare(['r3', 'r7']).")
    note = ""
    if len(refs) > MAX_COMPARE:
        note = f"(only the first {MAX_COMPARE} of {len(refs)} runs compared)"
        refs = refs[:MAX_COMPARE]
    ids = list(dict.fromkeys(ctx.run_id(r) for r in refs))
    if len(ids) < 2:
        raise ToolError("Those aliases point to the same run. Give 2 different runs.")
    al = [ctx.ident(r) for r in ids]
    exps = ctx.runs.loc[ids, "experiment_name"].tolist()
    lines = [f"compare {' vs '.join(al)}" + (f" ({exps[0]})" if len(set(exps)) == 1 else "")]
    if len(set(exps)) > 1:
        lines.append("WARNING: different experiments (datasets); metrics are not comparable: "
                     + ", ".join(f"{a}={e}" for a, e in zip(al, exps)))
    p, _ = readable(ctx.params(ids).reindex(ids))
    var = varying(p)
    if var:
        lines += table(["param"] + al, [[c] + [fmt_param(p.at[r, c]) for r in ids] for c in var])
    lines.append(f"({len(p.columns) - len(var)} params identical)" if var else "all params identical")
    mrows = []
    prim = None
    for m in list(dict.fromkeys(m for exp in exps for m in ctx.key_metrics(exp)))[:3]:
        f = ctx.features(m, ids).reindex(ids)
        if f["final"].isna().all():
            continue
        prim = prim or m
        mrows.append([m] + [fmt_final(f.at[r, "final"]) for r in ids])
        if m == prim:
            mrows.append(["best@step"] + [
                f"{fmt(f.at[r, 'best'])}@{'-' if pd.isna(f.at[r, 'best_step']) else int(f.at[r, 'best_step'])}"
                for r in ids])
            steps = [fmt_param(f.at[r, "n_steps"]) for r in ids]
            if len(set(steps)) > 1:
                mrows.append(["steps"] + steps)
            else:
                lines[0] += f", all {steps[0]} steps"
    sts = ctx.runs.loc[ids, "status"].tolist()
    if len(set(sts)) > 1:
        mrows.append(["status"] + sts)
    else:
        lines[0] += f", all {sts[0]}"
    pre, lines = lines, []
    extra = []
    tags = ctx.tags(ids)
    if tags:
        extra.append("tags: " + "; ".join(f"{ctx.ident(r)} {','.join(tags.get(r, [])) or '-'}" for r in ids))
    fail = ctx.failures(ids)
    if len(fail):
        extra.append("failure: " + "; ".join(f"{ctx.ident(r)} {fail.at[r, 'failure_class']}"
                                            for r in ids if r in fail.index))
    if prim:
        f = ctx.features(prim, ids).reindex(ids)["final"].astype(float)
        fin = f[np.isfinite(f)]
        direction = ctx.direction(exps[0], prim)
        if len(fin) >= 2 and len(set(exps)) == 1 and direction:
            best = fin.idxmin() if direction < 0 else fin.idxmax()
            sigma, src = noise_level(ctx, exps[0], prim)
            parts = []
            for r in fin.index:
                if r == best:
                    continue
                d = abs(fin[best] - fin[r])
                if sigma:
                    verdict = ("inconclusive" if d < 2 * sigma else
                               "likely real" if d >= 3 * sigma else "weak")
                else:
                    verdict = "unknown noise"
                parts.append(f"{ctx.ident(best)} > {ctx.ident(r)} by {fmt(d)}: {verdict}")
            lines.append(metric_line(ctx, exps[0], prim, ids))
            lines.append(f"significance ({prim}): " + "; ".join(parts) + ".")
            lines.append(f"Gaps under 2x estimated noise are inconclusive. "
                         f"Noise ~{fmt(sigma)} ({src}).")
        elif len(fin) < 2:
            lines.append(f"significance: fewer than 2 runs have a finite final {prim}.")
    if note:
        lines.append(note)
    # under the cap, secondary metric rows go before the tags/failure lines (tags last: first to go)
    optional = [i for i, r in enumerate(mrows) if r[0] not in (prim, "best@step", "steps", "status")]
    while True:
        out = "\n".join(pre + table(["final"] + al, mrows) + lines + extra)
        if n_tokens(out) <= BUDGETS["compare"] or not optional:
            return out
        mrows.pop(optional.pop())
