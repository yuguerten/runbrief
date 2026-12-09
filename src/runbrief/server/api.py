"""Public tool functions behind the MCP server.

Every public function returns short plain text (never JSON), uses run aliases instead of
UUIDs, prints numbers to 3 significant figures and is hard-capped at a token budget
(tiktoken cl100k_base). They read DuckDB read-only and can be called directly for tests and
benchmarks; pass ``db=`` to point at another DuckDB file.
"""
from __future__ import annotations

import duckdb

from runbrief import store
from runbrief.server.context import UUID_RE, Ctx, ToolError
from runbrief.server.format import cap
from runbrief.server.limits import BUDGETS
from runbrief.server.queries.analysis import analyze as query_analyze
from runbrief.server.queries.analysis import effect as query_effect
from runbrief.server.queries.compare import compare as query_compare
from runbrief.server.queries.discover import find as query_find
from runbrief.server.queries.discover import schema as query_schema
from runbrief.server.queries.failures import failures as query_failures
from runbrief.server.queries.leaderboard import leaderboard as query_leaderboard
from runbrief.server.queries.overview import list_experiments as query_list_experiments
from runbrief.server.queries.overview import overview as query_overview
from runbrief.server.queries.run import curve as query_curve
from runbrief.server.queries.run import run as query_run
from runbrief.server.queries.search import search_notes as query_search_notes
from runbrief.server.queries.sql import query as query_sql
from runbrief.server.queries.what_matters import what_matters as query_what_matters


def _connect(db) -> duckdb.DuckDBPyConnection:
    try:
        return store.connect_read_only(db)
    except store.MirrorMissing as e:
        raise ToolError(f"No DuckDB mirror at {e}. Run sync and digest first.")
    except store.MirrorBusy as e:
        raise ToolError(f"Database is busy (sync or digest is writing). Retry in a moment. ({e})")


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
    """Experiment memory, status counts, which params vary. ≤300 tokens."""
    return _call("overview", query_overview, db, experiment)


def leaderboard(experiment: str, metric: str | None = None, k: int = 10, status: str = "FINISHED",
                group: str | None = None, *, db=None) -> str:
    """Top-k runs by final metric (default: the experiment's primary) with `run name [alias]` and varying
    params. Sweep parents, seed/fold children and resumed segments are left out unless group= selects a
    parent's children (or tag=value). ≤660 tokens."""
    return _call("leaderboard", query_leaderboard, db, experiment, metric, k, status, group)


def what_matters(experiment: str, metric: str | None = None, *, db=None) -> str:
    """Hyperparameter importance (binned R2) and effect direction. ≤260 tokens."""
    return _call("what_matters", query_what_matters, db, experiment, metric)


def compare(runs: list[str] | str, *, db=None) -> str:
    """2–6 runs side by side: differing params, key metrics, tags, significance. ≤400 tokens."""
    return _call("compare", query_compare, db, runs)


def run(alias: str, *, db=None) -> str:
    """Run card plus full config. ≤250 tokens."""
    return _call("run", query_run, db, alias)


def curve(alias: str, metric: str | None = None, points: int = 10, *, db=None) -> str:
    """Downsampled metric curve on one line. ≤120 tokens."""
    return _call("curve", query_curve, db, alias, metric, points)


def failures(experiment: str | None = None, *, db=None) -> str:
    """Failures grouped by class with counts, shared-config pattern, examples. ≤300 tokens."""
    return _call("failures", query_failures, db, experiment)


def search_notes(query: str, experiment: str | None = None, k: int = 5, *, db=None) -> str:
    """Keyword (BM25) search over run notes, error messages and cards. ≤300 tokens."""
    return _call("search_notes", query_search_notes, db, query, experiment, k)


def effect(attribute: str, experiment: str | None = None, metric: str | None = None, *, db=None) -> str:
    """Matched comparison of runs that differ only in `attribute` (param key, key=value or run-name token):
    pairs, deltas, sign consistency, noise, verdict. All experiments with that attribute when experiment is
    None. ≤450 tokens."""
    return _call("effect", query_effect, db, attribute, experiment, metric)


def analyze(experiment: str, metric: str | None = None, *, db=None) -> str:
    """Experiment report: runs, failures, metric choice, best run, factor importance (forest fANOVA, or
    matched pairs under 10 runs), what the top runs share, curve flags. ≤450 tokens."""
    return _call("analyze", query_analyze, db, experiment, metric)


def query(sql: str, *, db=None) -> str:
    """Read-only SQL (one SELECT / WITH) over the mirror and run_wide; timeout, row and token caps.
    ≤700 tokens."""
    return _call("query", query_sql, db, sql)
def schema(experiment: str | None = None, prefix: str | None = None, page: int = 1, *, db=None) -> str:
    """Every metric / param / tag key of an experiment, grouped by namespace, with counts; without an
    experiment, every experiment with its key counts. Paginated, never cut silently. ≤1000 tokens."""
    return _call("schema", query_schema, db, experiment, prefix, page)


def find(term: str, experiment: str | None = None, page: int = 1, *, db=None) -> str:
    """Every experiment where a word occurs (names, params, tags, metric keys, notes), with the field
    and an example; BM25F + trigram fuzzy matching. Paginated, never cut silently. ≤700 tokens."""
    return _call("find", query_find, db, term, experiment, page)


TOOLS = {
    "list_experiments": list_experiments, "overview": overview, "leaderboard": leaderboard,
    "what_matters": what_matters, "compare": compare, "run": run, "curve": curve,
    "failures": failures, "search_notes": search_notes, "effect": effect, "analyze": analyze, "query": query,
    "failures": failures, "search_notes": search_notes, "schema": schema, "find": find,
}
