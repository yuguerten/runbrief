"""Server tools on a small hand-made DuckDB fixture that follows CONTRACT.md."""
import asyncio
import re

import duckdb
import pytest

from runbrief.server import api as T
from runbrief.server.format import n_tokens
from runbrief.server.limits import BUDGETS, MAX_POINTS
from runbrief.server.queries import search
from runbrief_dev.fixture import build_fixture

UUID = re.compile(r"[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-")


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return build_fixture(tmp_path_factory.mktemp("srv") / "fx.duckdb")


@pytest.fixture(scope="module")
def ids(db):
    con = duckdb.connect(str(db), read_only=True)
    out = dict(con.execute("select alias, run_id from run_aliases").fetchall())
    con.close()
    return out


GOOD_CALLS = [
    ("list_experiments", (), {}),
    ("overview", ("lcbench/toyA",), {}),
    ("leaderboard", ("toyA",), {}),
    ("leaderboard", ("toyA",), {"metric": "loss", "k": 3, "status": "ALL"}),
    ("what_matters", ("toyA",), {}),
    ("compare", (["r1", "r3", "r4"],), {}),
    ("run", ("r6",), {}),
    ("curve", ("r6",), {}),
    ("curve", ("r1",), {"metric": "loss", "points": 20}),
    ("failures", (), {}),
    ("failures", ("toyA",), {}),
    ("search_notes", ("NaN loss",), {}),
]


@pytest.mark.parametrize("name,args,kw", GOOD_CALLS)
def test_tool_under_budget_and_no_uuid(db, ids, name, args, kw):
    out = T.TOOLS[name](*args, db=db, **kw)
    assert out.strip()
    assert n_tokens(out) <= BUDGETS[name], out
    assert not UUID.search(out), out
    for rid in ids.values():
        assert rid not in out
    assert "{" not in out  # never JSON


def test_list_experiments(db):
    out = T.list_experiments(db=db)
    assert "lcbench/toyA" in out and "lcbench/toyB" in out
    assert "14" in out and "5" in out  # runs and failures of toyA


def test_overview_varying_and_status(db):
    out = T.overview("TOYA", db=db)
    assert "learning_rate" in out and "FAILED 3" in out and "RUNNING 1" in out
    assert "optimizer" not in out  # constant params are not listed
    assert out.count(" runs (") == 1  # the memory's run-count line is not repeated


def test_leaderboard_only_varying_params_and_order(db):
    out = T.leaderboard("toyA", k=5, db=db)
    lines = out.split("\n")
    assert lines[1].startswith("metric: val_accuracy (higher is better); alternatives: ")
    assert "learning_rate" in lines[2] and "optimizer" not in out
    assert lines[2].split()[:3] == ["run", "final", "best"]
    con = duckdb.connect(str(db), read_only=True)
    with con:
        names = dict(con.execute("select alias, run_name from run_aliases join runs using (run_id)").fetchall())
    for line in lines[3:8]:
        name, alias, *_ = line.split()
        assert alias.startswith("[r") and names[alias.strip("[]")] == name
    vals = [float(l.split()[2]) for l in lines[3:8]]
    assert vals == sorted(vals, reverse=True)
    assert "(+4 more runs, use k=9)" in out


def test_leaderboard_lower_is_better(db):
    out = T.leaderboard("toyA", metric="val_cross_entropy", k=3, db=db)
    assert "lower is better" in out
    vals = [float(l.split()[2]) for l in out.split("\n")[3:6]]
    assert vals == sorted(vals)


def test_leaderboard_token_cap_truncates(db, monkeypatch):
    monkeypatch.setitem(BUDGETS, "leaderboard", 150)
    out = T.leaderboard("toyA", k=9, db=db)
    assert n_tokens(out) <= 150
    assert "more rows cut at token cap, use k=" in out


def test_what_matters_finds_learning_rate(db):
    out = T.what_matters("toyA", db=db)
    assert out.split("\n")[1].startswith("metric: val_accuracy (higher is better)")
    first = out.split("\n")[3]
    assert first.startswith("learning_rate") and "higher → worse" in first


def test_compare_near_duplicates_inconclusive(db):
    out = T.compare("r3, r4", db=db)
    assert "inconclusive" in out and "most similar configs" in out
    assert "all params identical" in out


def test_compare_real_gap(db):
    out = T.compare(["r2", "r3"], db=db)
    assert "likely real" in out and "learning_rate" in out


def test_compare_accepts_uuid_prints_alias(db, ids):
    out = T.compare([ids["r1"], ids["r2"][:10]], db=db)
    assert "r1" in out and "r2" in out and ids["r1"] not in out


def test_run_card_and_config(db, ids):
    out = T.run(ids["r6"], db=db)
    assert out.startswith("cfg-5 [r6] ·") and "learning_rate=0.5" in out and "nan_divergence" in out
    assert "optimizer=sgd" in out  # full config, constants included


def test_run_note_with_uuid_is_sanitized(db, ids):
    out = T.run("r4", db=db)
    assert "parent cfg-2 [r3]" in out and "retry of cfg-2 [r3]" in out


def test_curve_one_line(db):
    out = T.curve("r6", db=db)
    assert "\n" not in out and "NaN" in out and "first non-finite at step 6" in out
    out = T.curve("r1", points=500, db=db)
    assert f"{MAX_POINTS} shown" in out


def test_failures_grouped_with_pattern(db):
    out = T.failures("toyA", db=db)
    assert "nan_divergence x2" in out and "learning_rate ≥" in out
    assert re.search(r"oom x1: \S+ \[r9\]", out)
    assert "No failed" in T.failures("toyB", db=db)


def test_search_notes(db):
    out = T.search_notes("out of memory", db=db)
    assert re.match(r"\S+ \[r9\]", out.split("\n")[1])
    out = T.search_notes("higher lr convergence", experiment="toyA", k=1, db=db)
    assert "r7" in out
    assert "No matches" in T.search_notes("zebra", db=db)


def test_retriever_hook(db):
    class Fake:
        def search(self, query, docs, k):
            return [(next(iter(docs)), 1.0)]
    old = search._RETRIEVER
    search.set_retriever(Fake())
    try:
        assert "1 matching runs" in T.search_notes("anything", db=db)
    finally:
        search.set_retriever(old)


BAD_CALLS = [
    ("overview", ("toyZ",), "Did you mean"),
    ("overview", ("",), "experiment name"),
    ("leaderboard", ("toyA", "val_acc"), "Did you mean: val_accuracy"),
    ("leaderboard", ("toyA", "val_accuracy", 0), "at least 1"),
    ("leaderboard", ("toyA", "val_accuracy", "ten"), "whole number"),
    ("leaderboard", ("toyA", "val_accuracy", 5, "DONE"), "Unknown status"),
    ("compare", (["r1"],), "at least 2"),
    ("compare", (["r1", "r1"],), "same run"),
    ("compare", (["r1", "r999"],), "not found"),
    ("run", ("r999",), "Did you mean"),
    ("run", ("0123456789abcdef0123456789abcdef",), "not found"),
    ("run", ("cfg-1",), "ambiguous"),
    ("curve", ("r1", "nope"), "not found"),
    ("search_notes", ("",), "search query"),
    ("failures", ("nope",), "not found"),
]


@pytest.mark.parametrize("name,args,expect", BAD_CALLS)
def test_bad_input(db, name, args, expect):
    out = T.TOOLS[name](*args, db=db)
    assert expect in out, out
    assert not UUID.search(out), out
    assert n_tokens(out) <= BUDGETS[name]


def test_missing_db(tmp_path):
    assert "No DuckDB mirror" in T.list_experiments(db=tmp_path / "nope.duckdb")


def test_sync_only_db_falls_back(tmp_path):
    """Before digest runs: no aliases/features tables; tools still answer with run names."""
    path = build_fixture(tmp_path / "s.duckdb")
    con = duckdb.connect(str(path))
    for t in ("run_aliases", "run_features", "run_tags_derived", "run_failures", "run_cards",
              "experiment_memory"):
        con.execute(f"drop table {t}")
    con.close()
    out = T.leaderboard("toyA", k=3, db=path)
    assert "cfg-" in out and not UUID.search(out)
    assert "floatingpointerror x2" in T.failures("toyA", db=path)
    assert not UUID.search(T.run("cfg-5", db=path) + T.overview("toyA", db=path))


def test_mcp_wiring(db, monkeypatch):
    monkeypatch.setenv("MAR_DUCKDB", str(db))
    from runbrief.server.app import mcp

    async def go():
        tools = await mcp.list_tools()
        assert {t.name for t in tools} == set(T.TOOLS)
        for t in tools:
            assert "token" in t.description
        res = await mcp.call_tool("compare", {"runs": "r3,r4"})
        return res
    res = asyncio.run(go())
    text = res.content[0].text if hasattr(res, "content") else str(res)
    assert "compare cfg-2 [r3] vs cfg-3 [r4]" in text


def test_run_names_in_notes_are_preserved(db):
    assert "after cfg-1" in T.run("r7", db=db)
    assert "after cfg-1" in T.search_notes("higher lr", db=db)
