"""Sync on damaged MLflow file stores (``mlruns/`` folders), built synthetically in tmp_path.

Reproduces what real lab stores contain: MLflow 3.x refusing file stores without
MLFLOW_ALLOW_FILE_STORE, runs with an empty meta.yaml (job killed mid-write), runs without an
``artifacts/`` folder, unreadable experiments, and experiments sharing a name.
"""
import os
import shutil

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import duckdb
import pytest
import yaml
from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient

from runbrief.digest import run_digest
from runbrief.server import api as T
from runbrief.server.context import Ctx, ToolError
from runbrief.sync import display_names, sync


def q(db, sql, *args):
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.execute(sql, list(args)).fetchall()
    finally:
        con.close()


def make_run(client, exp_id, name, n=4, start=1_000_000):
    rid = client.create_run(exp_id, start_time=start, run_name=name).info.run_id
    client.log_batch(rid, metrics=[Metric("loss", 1.0 / (e + 1), start + e, e) for e in range(n)]
                     + [Metric("score", 0.5 + 0.1 * e, start + e, e) for e in range(n)],
                     params=[Param("lr", str(0.01 * (len(name) % 3 + 1)))])
    client.set_terminated(rid, status="FINISHED", end_time=start + n)
    return rid


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A file store built with MLflow itself, then the env var removed as a user would have it."""
    root = tmp_path / "mlruns"
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    client = MlflowClient(tracking_uri=root.as_uri())
    exps = {}
    exps["good"] = client.create_experiment("proj/good")
    exps["damaged"] = client.create_experiment("proj/damaged")
    exps["twin_a"] = client.create_experiment("twin")
    exps["twin_b"] = client.create_experiment("twin-tmp")
    runs = {
        "g1": make_run(client, exps["good"], "g1"),
        "g2": make_run(client, exps["good"], "g2"),
        "noart": make_run(client, exps["good"], "noart"),
        "d1": make_run(client, exps["damaged"], "d1"),
        "empty": make_run(client, exps["damaged"], "empty"),
        "ta": make_run(client, exps["twin_a"], "ta"),
        "tb": make_run(client, exps["twin_b"], "tb"),
    }
    # Duplicate names: file stores allow them when parallel jobs create an experiment at once.
    meta = root / exps["twin_b"] / "meta.yaml"
    m = yaml.safe_load(meta.read_text())
    m["name"] = "twin"
    meta.write_text(yaml.safe_dump(m))
    # A job killed while writing its run's meta.yaml (its metrics/params/tags folders exist).
    (root / exps["damaged"] / runs["empty"] / "meta.yaml").write_text("")
    shutil.rmtree(root / exps["damaged"] / runs["empty"] / "artifacts")
    # A run folder without artifacts/: listed by search_runs, refused by get_metric_history.
    shutil.rmtree(root / exps["good"] / runs["noart"] / "artifacts")
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE")
    return root, exps, runs


def test_file_store_needs_no_env_var(tmp_path, monkeypatch):
    root = tmp_path / "mlruns"
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    client = MlflowClient(tracking_uri=str(root))
    rid = make_run(client, client.create_experiment("e"), "r")
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE")
    db = tmp_path / "m.duckdb"
    for uri in (root.as_uri(), str(root)):  # file:// URI and plain path
        rep = sync(tracking_uri=uri, db_path=db, full=True)
        assert rep.runs_added + rep.runs_updated == 1 and not rep.issues
    assert q(db, "SELECT count(*) FROM metric_history WHERE run_id = ?", rid) == [(8,)]
    # A missing folder is an error, not a freshly created empty store.
    with pytest.raises(SystemExit, match="not found"):
        sync(tracking_uri=str(tmp_path / "typo"), db_path=db)
    assert not (tmp_path / "typo").exists()


def test_unreadable_runs_are_skipped_and_recorded(store, tmp_path):
    root, exps, runs = store
    db = tmp_path / "m.duckdb"
    rep = sync(tracking_uri=root.as_uri(), db_path=db)
    mirrored = {r[0] for r in q(db, "SELECT run_id FROM runs")}
    assert mirrored == set(runs.values()) - {runs["empty"]}
    assert rep.issue_counts() == {"run": 1, "history": 1}
    assert "unreadable: 0 experiments, 1 runs, 1 metric histories" in rep.summary()
    issues = q(db, "SELECT kind, experiment_id, run_id, error FROM sync_issues ORDER BY kind")
    assert [i[:3] for i in issues] == [("history", exps["good"], runs["noart"]),
                                       ("run", exps["damaged"], runs["empty"])]
    assert issues[0][3].startswith("run folder lacks artifacts/")
    assert issues[1][3].startswith("meta.yaml empty or missing")
    # The healthy run next to the corrupt one is complete; the run without artifacts/ keeps its
    # info and latest metrics but no (partial) history.
    assert q(db, "SELECT count(*) FROM metric_history WHERE run_id = ?", runs["d1"]) == [(8,)]
    assert q(db, "SELECT count(*) FROM metrics_latest WHERE run_id = ?", runs["noart"]) == [(2,)]
    assert q(db, "SELECT count(*) FROM metric_history WHERE run_id = ?", runs["noart"]) == [(0,)]

    first = q(db, "SELECT kind, first_seen FROM sync_issues ORDER BY kind")
    again = sync(tracking_uri=root.as_uri(), db_path=db)
    assert (again.runs_added, again.runs_deleted) == (0, 0)
    assert again.runs_unchanged == len(mirrored) - 1  # the history issue is retried
    assert q(db, "SELECT kind, first_seen FROM sync_issues ORDER BY kind") == first

    # Once the folder is repaired the history is fetched and the issue disappears.
    (root / exps["good"] / runs["noart"] / "artifacts").mkdir()
    fixed = sync(tracking_uri=root.as_uri(), db_path=db)
    assert fixed.issue_counts() == {"run": 1}
    assert q(db, "SELECT count(*) FROM metric_history WHERE run_id = ?", runs["noart"]) == [(8,)]
    assert q(db, "SELECT count(*) FROM sync_issues WHERE kind = 'history'") == [(0,)]


def test_process_executor_records_history_errors(store, tmp_path):
    root, exps, runs = store
    db = tmp_path / "m.duckdb"
    rep = sync(tracking_uri=root.as_uri(), db_path=db, executor="process", workers=2)
    assert rep.issue_counts() == {"run": 1, "history": 1}
    assert q(db, "SELECT count(*) FROM metric_history WHERE run_id = ?", runs["g1"]) == [(8,)]


def test_unreadable_experiment_keeps_mirrored_runs(store, tmp_path):
    root, exps, runs = store
    db = tmp_path / "m.duckdb"
    sync(tracking_uri=root.as_uri(), db_path=db)
    (root / exps["good"] / "meta.yaml").write_text("")
    for full in (False, True):
        rep = sync(tracking_uri=root.as_uri(), db_path=db, full=full)
        assert ("experiment", exps["good"]) in {i[:2] for i in rep.issues}
        assert rep.runs_deleted == 0
        assert q(db, "SELECT count(*) FROM runs WHERE experiment_id = ?", exps["good"]) == [(3,)]


def test_duplicate_experiment_names(store, tmp_path):
    root, exps, runs = store
    db = tmp_path / "m.duckdb"
    sync(tracking_uri=root.as_uri(), db_path=db)
    a, b = exps["twin_a"], exps["twin_b"]
    names = dict(q(db, "SELECT experiment_id, experiment_name FROM runs WHERE experiment_id IN (?, ?)", a, b))
    assert names[a] != names[b] and all(n.startswith("twin [") for n in names.values())
    assert q(db, "SELECT name FROM experiments WHERE experiment_id = ?", b) == [("twin",)]

    con = duckdb.connect(str(db))
    run_digest(con)
    con.close()
    mem = dict(q(db, "SELECT experiment_id, summary FROM experiment_memory"))
    assert mem[a].startswith(names[a]) and mem[b].startswith(names[b])

    listing = T.list_experiments(db=db)
    assert names[a] in listing and names[b] in listing
    assert "Unreadable in MLflow, skipped at sync: 1 runs, 1 runs without metric history." in listing
    for label in names.values():
        assert label in T.overview(label, db=db).splitlines()[0]
    con = duckdb.connect(str(db), read_only=True)
    try:
        ctx = Ctx(con)
        assert ctx.experiment(b) == names[b]  # full id
        assert ctx.experiment(names[b].split("[")[1].rstrip("]")) == names[b]  # short id
        with pytest.raises(ToolError, match="shared by 2 experiments"):
            ctx.experiment("twin")
    finally:
        con.close()

    # A rename that removes the clash reaches runs whose rows did not change.
    meta = root / b / "meta.yaml"
    m = yaml.safe_load(meta.read_text())
    m["name"] = "twin-2"
    meta.write_text(yaml.safe_dump(m))
    sync(tracking_uri=root.as_uri(), db_path=db)
    assert dict(q(db, "SELECT experiment_id, experiment_name FROM runs WHERE experiment_id IN (?, ?)",
                  a, b)) == {a: "twin", b: "twin-2"}


def test_display_names():
    out = display_names([("1", "x"), ("2", "x"), ("3", "y"),
                         ("123456789012", "z"), ("123456700000", "z"), ("4", "")])
    assert out == {"1": "x [1]", "2": "x [2]", "3": "y",
                   "123456789012": "z [12345678]", "123456700000": "z [12345670]",
                   "4": "4"}


def _snapshot(root):
    """Every path under root with its mode and content hash (directories: mode only)."""
    import hashlib
    out = {}
    for p in sorted(root.rglob("*")):
        st = p.lstat()
        out[str(p.relative_to(root))] = (st.st_mode, st.st_mtime_ns,
                                         hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None)
    return out


def test_read_only_store_without_trash_is_never_written(store, tmp_path):
    root, exps, runs = store
    shutil.rmtree(root / ".trash")
    for p in [root, *root.rglob("*")]:
        p.chmod(p.stat().st_mode & ~0o222)
    try:
        before = _snapshot(root)
        db = tmp_path / "m.duckdb"
        for executor in ("thread", "process"):
            rep = sync(tracking_uri=root.as_uri(), db_path=db, full=True, executor=executor, workers=2)
            assert rep.runs_added + rep.runs_updated == len(runs) - 1
            assert rep.issue_counts() == {"run": 1, "history": 1}
        assert _snapshot(root) == before
        assert not (root / ".trash").exists()
    finally:
        for p in [root, *root.rglob("*")]:
            p.chmod(p.stat().st_mode | 0o200)
