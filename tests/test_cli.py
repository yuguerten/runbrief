"""The `runbrief` command: paths, build-and-swap, catch-up at startup, and a real stdio MCP session."""
import asyncio
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import duckdb
import pytest
from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient

from runbrief import cli


def add_runs(uri, exp_name, n, start=0):
    c = MlflowClient(tracking_uri=uri)
    exp = c.get_experiment_by_name(exp_name)
    eid = exp.experiment_id if exp else c.create_experiment(exp_name)
    for i in range(start, start + n):
        r = c.create_run(eid, run_name=f"run-{i}", start_time=1_000_000 + i)
        c.log_batch(r.info.run_id, params=[Param("lr", str(0.001 * (i + 1)))],
                    metrics=[Metric("val_accuracy", 0.5 + 0.01 * i + 0.01 * e, 1_000_000 + e, e) for e in range(4)])
        c.set_terminated(r.info.run_id, end_time=1_000_100 + i)


def n_runs(db):
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.execute("SELECT count(*) FROM runs").fetchone()[0], \
            con.execute("SELECT count(*) FROM run_cards").fetchone()[0]
    finally:
        con.close()


@pytest.fixture
def store(tmp_path, monkeypatch):
    for e in ("RUNBRIEF_DB", "MAR_DUCKDB", "MLFLOW_TRACKING_URI"):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    add_runs(uri, "sweep", 5)
    return uri


def test_paths(tmp_path, monkeypatch, store):
    monkeypatch.chdir(tmp_path)
    assert cli.resolve_uri("sqlite:///mlflow.db") == f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert cli.resolve_uri("./mlruns") == str(tmp_path / "mlruns")
    assert cli.resolve_uri("http://host:5000") == "http://host:5000"
    a, b = cli.resolve_db(None, "http://a:5000"), cli.resolve_db(None, "http://b:5000")
    assert a != b and a.parent == tmp_path / "cache" / "runbrief"
    monkeypatch.setenv("RUNBRIEF_DB", str(tmp_path / "x.duckdb"))
    assert cli.resolve_db(None, "http://a:5000") == tmp_path / "x.duckdb"
    assert cli.resolve_db(str(tmp_path / "y.duckdb"), "http://a:5000") == tmp_path / "y.duckdb"


def test_sync_builds_then_catches_up(tmp_path, store):
    db = tmp_path / "m.duckdb"
    assert cli.main(["sync", "--tracking-uri", store, "--db", str(db)]) == 0
    assert n_runs(db) == (5, 5)
    con = duckdb.connect(str(db), read_only=True)
    aliases = dict(con.execute("SELECT run_id, alias FROM run_aliases").fetchall())
    con.close()
    add_runs(store, "sweep", 2, start=5)
    assert cli.main(["sync", "--tracking-uri", store, "--db", str(db)]) == 0
    assert n_runs(db) == (7, 7)
    con = duckdb.connect(str(db), read_only=True)
    after = dict(con.execute("SELECT run_id, alias FROM run_aliases").fetchall())
    con.close()
    assert all(after[k] == v for k, v in aliases.items())     # aliases stay stable across updates
    assert not db.with_name(db.name + ".building").exists()


def test_build_skips_when_another_build_holds_the_lock(tmp_path, store):
    db = tmp_path / "m.duckdb"
    with cli.build_lock(db) as mine:
        assert mine
        assert cli.build(db, store) is False
    assert not db.exists()


def test_old_mirror_stays_readable_during_update(tmp_path, store):
    db = tmp_path / "m.duckdb"
    cli.build(db, store)
    reader = duckdb.connect(str(db), read_only=True)     # a tool call in flight
    add_runs(store, "sweep", 1, start=5)
    assert cli.build(db, store)
    assert reader.execute("SELECT count(*) FROM runs").fetchone()[0] == 5
    reader.close()
    assert n_runs(db) == (6, 6)


def test_serve_speaks_clean_mcp_over_stdio(tmp_path, store):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    db = tmp_path / "m.duckdb"
    params = StdioServerParameters(command=sys.executable,
                                   args=["-m", "runbrief.cli", "serve", "--tracking-uri", store, "--db", str(db)],
                                   env={**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"})

    async def session():
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = {t.name for t in (await s.list_tools()).tools}
                out = await s.call_tool("list_experiments", {})
                return tools, out.content[0].text

    tools, text = asyncio.run(asyncio.wait_for(session(), 180))
    assert {"list_experiments", "leaderboard", "schema", "find", "query"} <= tools
    assert "sweep" in text
    assert db.exists()   # first run built the mirror before serving
