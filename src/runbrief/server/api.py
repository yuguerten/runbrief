"""Public tool functions behind the MCP server.

Every public function returns short plain text (never JSON), uses run aliases instead of
UUIDs, prints numbers to 3 significant figures and is hard-capped at a token budget
(tiktoken cl100k_base). They read DuckDB read-only and can be called directly for tests and
benchmarks; pass ``db=`` to point at another DuckDB file.
"""
from __future__ import annotations

import time
from pathlib import Path

import duckdb

from runbrief import config
from runbrief.server.context import UUID_RE, Ctx, ToolError
from runbrief.server.format import cap
from runbrief.server.limits import BUDGETS, PRIMARY
from runbrief.server.queries.compare import compare as query_compare
from runbrief.server.queries.failures import failures as query_failures
from runbrief.server.queries.leaderboard import leaderboard as query_leaderboard
from runbrief.server.queries.overview import list_experiments as query_list_experiments
from runbrief.server.queries.overview import overview as query_overview
from runbrief.server.queries.run import curve as query_curve
from runbrief.server.queries.run import run as query_run
from runbrief.server.queries.search import search_notes as query_search_notes
from runbrief.server.queries.what_matters import what_matters as query_what_matters


def _connect(db) -> duckdb.DuckDBPyConnection:
    path = Path(db) if db else config.duckdb_path()
    if not path.exists():
        raise ToolError(f"No DuckDB mirror at {path}. Run sync and digest first.")
    last = None
    for _ in range(10):
        try:
            return duckdb.connect(str(path), read_only=True)
        except duckdb.Error as e:  # writer holds the lock
            last = e
            time.sleep(0.3)
    raise ToolError(f"Database is busy (sync or digest is writing). Retry in a moment. ({last})")


def _call(name: str, fn, db, *args) -> str:
    budget = BUDGETS[name]
    try:
        con = _connect(db)
    except ToolError as e:
        return cap(UUID_RE.sub("<run>", str(e)), budget)
    try:
        ctx = Ctx(con)
        try:
            out = fn(ctx, *args)
        except ToolError as e:
            out = str(e)
        except Exception as e:  # never crash the agent's tool call
            out = f"{name} failed: {type(e).__name__}: {str(e)[:200]}. Check the arguments."
        return cap(ctx.sanitize(out), budget)
    except ToolError as e:
        return cap(UUID_RE.sub("<run>", str(e)), budget)
    finally:
        con.close()


# --------------------------------------------------------------------------- public API
def list_experiments(*, db=None) -> str:
    """One line per experiment: runs, best final primary metric and run name, failures. ≤400 tokens."""
    return _call("list_experiments", query_list_experiments, db)


def overview(experiment: str, *, db=None) -> str:
    """Experiment memory, status counts, which params vary. ≤250 tokens."""
    return _call("overview", query_overview, db, experiment)


def leaderboard(experiment: str, metric: str | None = PRIMARY, k: int = 10, status: str = "FINISHED",
                group: str | None = None, *, db=None) -> str:
    """Top-k runs by final metric (default: the experiment's primary) with `run name [alias]` and varying
    params. Sweep parents, seed/fold children and resumed segments are left out unless group= selects a
    parent's children (or tag=value). ≤600 tokens."""
    return _call("leaderboard", query_leaderboard, db, experiment, metric, k, status, group)


def what_matters(experiment: str, metric: str | None = PRIMARY, *, db=None) -> str:
    """Hyperparameter importance (binned R2) and effect direction. ≤200 tokens."""
    return _call("what_matters", query_what_matters, db, experiment, metric)


def compare(runs: list[str] | str, *, db=None) -> str:
    """2–6 runs side by side: differing params, key metrics, tags, significance. ≤350 tokens."""
    return _call("compare", query_compare, db, runs)


def run(alias: str, *, db=None) -> str:
    """Run card plus full config. ≤250 tokens."""
    return _call("run", query_run, db, alias)


def curve(alias: str, metric: str | None = PRIMARY, points: int = 10, *, db=None) -> str:
    """Downsampled metric curve on one line. ≤120 tokens."""
    return _call("curve", query_curve, db, alias, metric, points)


def failures(experiment: str | None = None, *, db=None) -> str:
    """Failures grouped by class with counts, shared-config pattern, examples. ≤300 tokens."""
    return _call("failures", query_failures, db, experiment)


def search_notes(query: str, experiment: str | None = None, k: int = 5, *, db=None) -> str:
    """Keyword (BM25) search over run notes, error messages and cards. ≤300 tokens."""
    return _call("search_notes", query_search_notes, db, query, experiment, k)


TOOLS = {
    "list_experiments": list_experiments, "overview": overview, "leaderboard": leaderboard,
    "what_matters": what_matters, "compare": compare, "run": run, "curve": curve,
    "failures": failures, "search_notes": search_notes,
}
