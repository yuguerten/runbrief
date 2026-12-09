"""failures: failed / killed / stalled runs grouped by class with shared-config patterns."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from runbrief.digest.cards import quote_text
from runbrief.server.context import Ctx
from runbrief.server.format import fmt_param, n_tokens, one_line
from runbrief.server.limits import BUDGETS
from runbrief.server.params import readable, typed, varying


def _pattern(sub: pd.DataFrame, pop: pd.DataFrame) -> list[tuple[float, str]]:
    """Shared-config patterns of a failing group vs the population. (base_rate, text)."""
    n = len(sub)
    out = []
    allow_miss = n // 5
    need = n - allow_miss
    for c in varying(pop):
        xs, xp = typed(sub[c]).dropna(), typed(pop[c]).dropna()
        if len(xs) < need or not len(xp):
            continue
        if pd.api.types.is_numeric_dtype(xp):
            sv = np.sort(xs.to_numpy())
            lo, hi = sv[allow_miss], sv[len(sv) - 1 - allow_miss]
            b_hi, b_lo = float((xp >= lo).mean()), float((xp <= hi).mean())
            cov = f"{need}/{n}"
            if b_hi <= b_lo:
                out.append((b_hi, f"{c} ≥ {fmt_param(lo)} ({cov}; {b_hi:.0%} of all runs)"))
            else:
                out.append((b_lo, f"{c} ≤ {fmt_param(hi)} ({cov}; {b_lo:.0%} of all runs)"))
        else:
            vc = xs.value_counts()
            if vc.iloc[0] >= need:
                b = float((xp == vc.index[0]).mean())
                out.append((b, f"{c}={vc.index[0]} ({int(vc.iloc[0])}/{n}; {b:.0%} of all runs)"))
    return sorted(o for o in out if o[0] <= 0.35)[:2]


def failures(ctx: Ctx, experiment) -> str:
    if experiment:
        exp = ctx.experiment(experiment)
        scope = ctx.exp_runs(exp)
        title = exp
    else:
        scope, title = ctx.runs, "all experiments"
    fail = ctx.failures(scope.index)
    status_counts = Counter(scope.status.astype(str))
    raw_statuses = (f"MLflow statuses: FAILED {status_counts.get('FAILED', 0)}, "
                    f"KILLED {status_counts.get('KILLED', 0)}")
    if fail.empty:
        ok = Counter(ctx.benign(scope.index).values())
        extra = (" Not failures: " + ", ".join(f"{n} {t}" for t, n in ok.most_common()) + ".") if ok else ""
        return f"No failed, killed or stalled runs in {title} ({len(scope)} runs). {raw_statuses}.{extra}"
    p, _ = readable(ctx.params(scope.index))
    lines = [f"failures in {title}: {len(fail)} of {len(scope)} runs", raw_statuses + "."]
    order = fail.groupby("failure_class").size().sort_values(ascending=False)
    classes = []
    for cls, cnt in order.items():
        g = fail[fail["failure_class"] == cls]
        ids = sorted(g.index, key=lambda r: (len(ctx.alias(r)), ctx.alias(r)))
        where = ""
        if not experiment:
            ec = Counter(ctx.runs.loc[g.index, "experiment_name"])
            where = " · in " + ", ".join(f"{e} {n}" for e, n in ec.most_common(2))
            if len(ec) > 2:
                where += f" +{len(ec) - 2} exps"
        pats = _pattern(p.reindex(g.index), p) if len(p) and cnt >= 2 else []
        msgs = ctx.runs.loc[g.index, "error_message"].dropna()
        ev = msgs if len(msgs) else g["evidence"].dropna()
        classes.append((cls, cnt, ids, where, pats, ev.iloc[0] if len(ev) and experiment else None))

    # Detail levels, richest first. Every class always keeps its own line: detail is shed
    # (from the smallest classes up) before a class could ever be dropped.
    def block(c, lvl: int) -> str:
        cls, cnt, ids, where, pats, ev = c
        n_ex, name_len = [(4, 40), (2, 40), (2, 24), (1, 16), (1, 12)][lvl]
        ex = " ".join(ctx.ident(r, name_len) for r in ids[:n_ex])
        ex += f" +{len(ids) - n_ex}" if len(ids) > n_ex else ""
        line = f"{cls} x{cnt}: {ex}" + (where if lvl < 4 else "")
        if pats and lvl < 2:
            line += "\n  shared: " + "; ".join(t for _, t in pats[: 2 - lvl])
        if ev is not None and lvl < 3:
            line += f"\n  e.g. {quote_text(one_line(ev, 18 if lvl < 2 else 10))}"
        return line

    foot = []
    ok = Counter(ctx.benign(scope.index).values())
    if ok:
        foot.append("not failures: " + ", ".join(f"{n} {t}" for t, n in ok.most_common())
                    + " (tuner pruning, infrastructure preemption, or continued by a resumed run)")
    foot.append("next: run(alias), curve(alias)")
    level = [0] * len(classes)

    def render() -> str:
        return "\n".join(lines + [block(c, lv) for c, lv in zip(classes, level)] + foot)

    out = render()
    for lvl in range(1, 5):
        if n_tokens(out) <= BUDGETS["failures"]:
            break
        for i in reversed(range(len(classes))):
            level[i] = max(level[i], lvl)
            out = render()
            if n_tokens(out) <= BUDGETS["failures"]:
                break
    if n_tokens(out) > BUDGETS["failures"] and len(foot) > 1:
        foot = foot[-1:]
        out = render()
    return out
