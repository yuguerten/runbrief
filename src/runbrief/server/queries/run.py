"""run (card plus full config) and curve (downsampled metric history)."""
from __future__ import annotations

import re

import numpy as np

from runbrief.digest.cards import quote_text
from runbrief.server.context import Ctx, parse_k
from runbrief.server.format import clip_text, fmt, fmt_param, n_tokens, one_line
from runbrief.server.limits import BUDGETS, MAX_POINTS
from runbrief.server.params import NONE_VALUES


def run(ctx: Ctx, alias) -> str:
    rid = ctx.run_id(alias)
    x = ctx.runs.loc[rid]
    head = f"{ctx.ident(rid)} · {x.experiment_name} · {x.status}"
    role = ctx.role(rid)
    if role != "run":
        group = ctx.groups.at[rid, "group_run_id"]
        children = ctx.children(rid)
        head += f" · {role}"
        if children:
            head += f" ({len(children)} child run{'' if len(children) == 1 else 's'})"
        if isinstance(group, str):
            head += f" · {'continued as' if role == 'segment' else 'parent'} {ctx.ident(group)}"
    elif isinstance(x.parent_run_id, str) and x.parent_run_id:
        head += f" · parent {ctx.ident(x.parent_run_id)}"
    p = ctx.params([rid])
    if len(p):
        items = [(k, v) for k, v in p.iloc[0].dropna().items() if str(v).strip().lower() not in NONE_VALUES]
        n_none = len(p.columns) - len(items)
        cfg = "config: " + " ".join(f"{k}={fmt_param(v)}" for k, v in items) + \
            (f" (+{n_none} None-valued)" if n_none else "")
    else:
        cfg = "config: (no params)"
    extra = []
    card = None
    if ctx.has("run_cards"):
        c = ctx.con.execute("select card from run_cards where run_id = ?", [rid]).fetchone()
        card = c[0] if c else None
    if isinstance(x.note, str) and x.note.strip():  # full note: cards truncate it
        note = ctx.sanitize(" ".join(x.note.split()))
        extra.append("MLflow note (user text, quoted): " + quote_text(clip_text(note, 90)))
    reasons = [f"{t} ({ctx.sanitize(r)})" for t, r in ctx.tag_reasons(rid) if r]
    if reasons:
        extra.append("why: " + clip_text("; ".join(reasons), 50))
    if not card:
        bits = []
        for m in ctx.key_metrics(x.experiment_name):
            f = ctx.features(m, [rid])
            if len(f):
                bits.append(f"{m} final {fmt(f['final'].iloc[0])} best {fmt(f['best'].iloc[0])}")
        tags = ctx.tags([rid]).get(rid, [])
        card = "; ".join(bits) + (f"; tags: {','.join(tags)}" if tags else "")
        fail = ctx.failures([rid])
        if len(fail):
            card += f"; failure: {fail.iloc[0]['failure_class']}"
    if x.status != "FINISHED" and isinstance(x.error_message, str) and x.error_message not in (card or ""):
        et = x.error_type if isinstance(x.error_type, str) else ""
        msg = one_line(x.error_message, 30)
        evidence = quote_text(msg)
        extra.append(f"error: {evidence}" if msg.startswith(et) else f"error: {et}: {evidence}")
    card = ctx.sanitize(card)
    if isinstance(x.note, str) and x.note.strip():  # the full note is its own line: no second copy
        card = re.sub(r' \| note: "(?:[^"\\]|\\.)*"', "", card)
    # priority: identity, card (metrics), note/why/error, then config (cut at a param boundary)
    card = clip_text(card, max(BUDGETS["run"] - n_tokens("\n".join([head] + extra)) - 30, 40))
    room = BUDGETS["run"] - n_tokens("\n".join([head, card] + extra)) - 12
    if n_tokens(cfg) > room:
        words = cfg.split(" ")
        k = len(words)
        while k > 1 and n_tokens(" ".join(words[:k]) + f" (+{len(words) - k} more)") > room:
            k -= 1
        cfg = " ".join(words[:k]) + f" (+{len(words) - k} more)"
    return "\n".join([head, card] + extra + [cfg])


def curve(ctx: Ctx, alias, metric, points) -> str:
    rid = ctx.run_id(alias)
    exp = ctx.runs.at[rid, "experiment_name"]
    metric = ctx.metric_for(exp, metric)
    direction = ctx.direction(exp, metric)
    pts = parse_k(points, hi=MAX_POINTS) if points is not None else 10
    args = [rid, metric]
    where = "from metric_history where run_id = ? and key = ?"
    finite = "value is not null and isfinite(value) and abs(value) < 1e300"
    stats = ctx.con.execute(
        f"select count(*), min(step), max(step), min(timestamp), max(timestamp), "
        f"min(step) filter (where not coalesce({finite}, false)) {where}", args
    ).fetchone()
    count, first_step, last_step, first_at, last_at, first_invalid = stats
    a = ctx.ident(rid)
    if not count:
        return f"{a} has no '{metric}' history. Try run('{a}') to see what it logged."
    by_time = first_step == last_step and first_at != last_at
    order = "timestamp, value" if by_time else "step, timestamp, value"
    pick = np.linspace(1, count, min(pts, count)).round().astype(int).tolist()
    h = ctx.con.execute(f"""
        select step, timestamp, value from (
            select step, timestamp, value, row_number() over (order by {order}) as position {where}
        ) where position in (select unnest(?)) order by position
    """, [*args, pick]).fetchall()

    def coordinate(step, stamp):
        return fmt((stamp - first_at) / 1000) if by_time and stamp is not None else str(step)

    axis, units = ("elapsed seconds", "points") if by_time else ("step", "steps")
    if not by_time and re.search(r"_by_|by_horizon|per_(class|horizon|layer)", metric, re.I):
        axis, units = "index (the step is a position such as a horizon, not training time)", "points"
    pairs = " ".join(f"{coordinate(step, stamp)}:{fmt(value)}" for step, stamp, value in h)
    out = f"{a} {metric} by {axis} ({count} {units}, {len(h)} shown): {pairs}"
    if direction:
        order_value = "asc" if direction < 0 else "desc"
        best = ctx.con.execute(f"select step, timestamp, value {where} and {finite} "
                               f"order by value {order_value}, {order} limit 1", args).fetchone()
        if best:
            step, stamp, value = best
            out += f" | best {fmt(value)}@{coordinate(step, stamp)}"
    else:
        out += " | direction unknown"
    if first_invalid is not None:
        if by_time:
            stamp = ctx.con.execute(f"select min(timestamp) {where} and not coalesce({finite}, false)",
                                    args).fetchone()[0]
            out += f" | first non-finite at {coordinate(first_invalid, stamp)} seconds"
        else:
            out += f" | first non-finite at step {first_invalid}"
    tags = ctx.tags([rid]).get(rid, [])
    if tags:
        out += f" | tags: {','.join(tags)}"
    return out
