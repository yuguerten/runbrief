"""query: read-only SQL over the mirror and the wide run table.

Safety, in layers: the mirror is opened read-only; the statement must be a single SELECT (or WITH ...
SELECT, DESCRIBE, SUMMARIZE) by DuckDB's own parser; file / network access and extension loading are
switched off and the configuration is locked before the statement runs; a timer interrupts long queries;
at most MAX_FETCH rows are read and the printed table is cut at the token budget.
"""
from __future__ import annotations

import math
import re
import threading

import duckdb
from runbrief.digest.wide import build_wide
from runbrief.server.context import Ctx, ToolError
from runbrief.server.format import did_you_mean, fmt, n_tokens, table
from runbrief.server.limits import BUDGETS

TIMEOUT_S = 10.0
MAX_FETCH = 2000
MAX_CELL = 200  # names must survive whole: agents copy them verbatim
_LEAD = re.compile(r"^\s*(select|with|from|describe|summarize|values|table|\()", re.I)
_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)


def check(sql: str) -> str:
    """The statement to run, or ToolError when it is not a single read-only query."""
    s = _COMMENT.sub(" ", str(sql or "")).strip().rstrip(";").strip()
    if not s:
        raise ToolError("Give a SQL SELECT statement.")
    try:
        stmts = duckdb.extract_statements(s)
    except duckdb.Error as e:
        raise ToolError(f"SQL syntax error: {str(e).splitlines()[0][:200]}")
    if len(stmts) != 1:
        raise ToolError("One statement per call (no ';' separated batches).")
    if stmts[0].type != duckdb.StatementType.SELECT or not _LEAD.match(s):
        raise ToolError("Read-only: only SELECT / WITH queries are allowed. Use one SELECT statement.")
    return s


def _lock(con) -> None:
    for stmt in ("SET enable_external_access = false", "SET autoinstall_known_extensions = false",
                 "SET autoload_known_extensions = false", "SET lock_configuration = true"):
        try:
            con.execute(stmt)
        except duckdb.Error:
            pass  # already locked (setting refused) is fine


def _ensure_wide(ctx: Ctx) -> None:
    """Make run_wide / wide_columns / run_attributes queryable: computed now and registered as views
    when the digest has not stored them (mirrors digested by an older version)."""
    if ctx.has("run_wide"):
        return
    wide, cols, attrs = build_wide(ctx.con)
    for name, df in (("run_wide", wide), ("wide_columns", cols), ("run_attributes", attrs)):
        ctx.con.register(name, df)


def _cell(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return "-" if math.isnan(v) else fmt(v)
    if isinstance(v, (list, tuple, dict)):
        v = str(v)
    s = " ".join(str(v).split())
    return s if len(s) <= MAX_CELL else s[:MAX_CELL] + f"...(+{len(s) - MAX_CELL} chars, cut)"


def _unknown_hint(ctx: Ctx, msg: str) -> str:
    m = re.search(r'Referenced column "?([^"\s]+)"? not found', msg) or re.search(r"column \"?([\w.:/]+)\"?", msg)
    if not m or not ctx.con:
        return ""
    try:
        names = [r[0] for r in ctx.con.execute("select column_name from wide_columns").fetchall()]
    except duckdb.Error:
        return ""
    sug = did_you_mean(m.group(1), names)
    return f" Similar run_wide columns: {', '.join(sug)}." if sug else ""


def query(ctx: Ctx, sql) -> str:
    s = check(sql)
    _ensure_wide(ctx)
    _lock(ctx.con)
    timer = threading.Timer(TIMEOUT_S, ctx.con.interrupt)
    timer.start()
    try:
        cur = ctx.con.execute(s)
        rows = cur.fetchmany(MAX_FETCH + 1)
        cols = [d[0] for d in cur.description] if cur.description else []
    except duckdb.InterruptException:
        raise ToolError(f"Query stopped after {TIMEOUT_S:.0f}s. Filter or aggregate more (WHERE, GROUP BY, LIMIT).")
    except duckdb.Error as e:
        msg = str(e).splitlines()[0][:300]
        raise ToolError(f"SQL error: {msg}.{_unknown_hint(ctx, msg)}")
    finally:
        timer.cancel()
    more_than = len(rows) > MAX_FETCH
    rows = rows[:MAX_FETCH]
    if not cols:
        return "(no result)"
    if not rows:
        return "0 rows. Columns: " + ", ".join(cols)
    if n_tokens(" ".join(cols)) > BUDGETS["query"] // 3:
        kinds = {}
        for c in cols:
            k = c.split("_", 1)[0] + "_*" if c.split("_", 1)[0] in ("param", "final", "best", "attr") else "other"
            kinds.setdefault(k, []).append(c)
        parts = [f"{k} ({len(v)})" if k != "other" else ", ".join(v[:12]) + (" ..." if len(v) > 12 else "")
                 for k, v in kinds.items()]
        return (f"{len(rows)}{'+' if len(rows) >= MAX_FETCH else ''} rows x {len(cols)} columns: too wide to print. "
                f"Select the columns you need. Columns: {'; '.join(parts)}\n"
                "Find columns: select column_name, kind, source_key, n_runs from wide_columns "
                "where source_key ilike '%loss%'")
    body = table(cols, [[ctx.sanitize(_cell(v)) for v in r] for r in rows])
    total = f"{MAX_FETCH}+" if more_than else str(len(rows))
    head = [f"{total} rows"] + body[:1]

    note = [f"(more than {MAX_FETCH} rows: only the first {MAX_FETCH} read; add WHERE / GROUP BY / LIMIT)"] \
        if more_than else []
    rows_txt = body[1:]
    budget = BUDGETS["query"] - 10

    def render(k):
        hidden = len(rows_txt) - k
        cut = [f"(+{hidden}{'+' if more_than else ''} more rows; add WHERE / GROUP BY / LIMIT, or select fewer "
               "columns)"] if hidden else []
        return "\n".join(head + rows_txt[:k] + cut + (note if not hidden else []))
    if n_tokens(render(len(rows_txt))) <= budget:
        return render(len(rows_txt))
    lo, hi = 0, len(rows_txt)  # largest k that fits
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if n_tokens(render(mid)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return render(lo)
