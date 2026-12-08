"""Tests for the MLflow -> DuckDB sync (synthetic sqlite MLflow + temporary DuckDB)."""
import math
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import duckdb
import pytest
from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

from mlflow_agent_retrieval.sync import main, sync


@pytest.fixture
def env(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    db = tmp_path / "mirror.duckdb"
    client = MlflowClient(tracking_uri=uri)
    return client, uri, db


def make_run(client, exp_id, name, n_epochs=3, status="FINISHED", tags=None, values=None,
             start=1_000_000):
    run = client.create_run(exp_id, start_time=start, run_name=name)
    rid = run.info.run_id
    metrics = []
    for e in range(n_epochs):
        v = values[e] if values else 1.0 / (e + 1)
        metrics += [Metric("loss", v, start + e, e), Metric("val_accuracy", 50.0 + e, start + e, e)]
    client.log_batch(rid, metrics=metrics, params=[Param("learning_rate", "0.01"),
                                                   Param("batch_size", "64")],
                     tags=[RunTag(k, v) for k, v in (tags or {}).items()])
    if status != "RUNNING":
        client.set_terminated(rid, status=status, end_time=start + n_epochs)
    return rid


def q(db, sql, *args):
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.execute(sql, list(args)).fetchall()
    finally:
        con.close()


def test_initial_sync_schema_and_tag_mapping(env):
    client, uri, db = env
    exp = client.create_experiment("lcbench/a")
    parent = make_run(client, exp, "cfg-1")
    child = make_run(client, exp, "cfg-2", status="FAILED", tags={
        "lineage.parent": parent, "mlflow.note.content": "try lower lr",
        "error.type": "oom", "error.message": "CUDA out of memory"})
    rep = sync(tracking_uri=uri, db_path=db, workers=4)
    assert (rep.runs_added, rep.runs_updated, rep.runs_deleted) == (2, 0, 0)
    assert rep.metric_points == 2 * 2 * 3

    tables = {r[0] for r in q(db, "SELECT table_name FROM information_schema.tables")}
    assert {"runs", "params", "tags", "metric_history", "metrics_latest", "sync_state"} <= tables
    row = q(db, "SELECT experiment_name, run_name, status, parent_run_id, note, error_type, "
                "error_message, start_time IS NOT NULL, end_time IS NOT NULL FROM runs "
                "WHERE run_id = ?", child)[0]
    assert row == ("lcbench/a", "cfg-2", "FAILED", parent, "try lower lr", "oom",
                   "CUDA out of memory", True, True)
    assert q(db, "SELECT value FROM params WHERE run_id=? AND key='batch_size'", child) == [("64",)]
    assert q(db, "SELECT value, step FROM metrics_latest WHERE run_id=? AND key='loss'",
             parent) == [(1 / 3, 2)]
    assert q(db, "SELECT count(*) FROM metric_history WHERE run_id=?", parent) == [(6,)]
    (wm,) = q(db, "SELECT last_synced_update_time FROM sync_state WHERE experiment_id=?", exp)[0]
    assert wm == q(db, "SELECT max(last_update_time) FROM runs")[0][0]


def test_incremental_only_fetches_changes(env):
    client, uri, db = env
    exp = client.create_experiment("lcbench/a")
    r1 = make_run(client, exp, "cfg-1")
    make_run(client, exp, "cfg-2")
    sync(tracking_uri=uri, db_path=db)

    noop = sync(tracking_uri=uri, db_path=db)
    assert (noop.runs_added, noop.runs_updated, noop.runs_deleted) == (0, 0, 0)
    assert noop.history_calls == 0 and noop.runs_unchanged == 2

    r3 = make_run(client, exp, "cfg-3", start=500)  # backfilled (old) start time
    client.set_tag(r1, "mlflow.note.content", "looks converged")
    rep = sync(tracking_uri=uri, db_path=db)
    assert (rep.runs_added, rep.runs_updated, rep.runs_unchanged) == (1, 1, 1)
    # tag-only change on r1 -> no history refetch; only r3's two metrics are fetched
    assert rep.history_calls == 2
    assert q(db, "SELECT note FROM runs WHERE run_id=?", r1) == [("looks converged",)]
    assert q(db, "SELECT count(*) FROM metric_history WHERE run_id=?", r1) == [(6,)]
    assert q(db, "SELECT count(*) FROM metric_history WHERE run_id=?", r3) == [(6,)]
    assert q(db, "SELECT count(*) FROM runs") == [(3,)]


def test_running_to_finished(env):
    client, uri, db = env
    exp = client.create_experiment("lcbench/a")
    rid = make_run(client, exp, "cfg-1", n_epochs=2, status="RUNNING")
    sync(tracking_uri=uri, db_path=db)
    assert q(db, "SELECT status, end_time FROM runs WHERE run_id=?", rid) == [("RUNNING", None)]

    client.log_metric(rid, "loss", 0.1, timestamp=1_000_010, step=2)
    client.set_terminated(rid, "FINISHED", end_time=1_000_020)
    rep = sync(tracking_uri=uri, db_path=db)
    assert rep.runs_updated == 1 and rep.runs_added == 0
    status, end = q(db, "SELECT status, end_time IS NOT NULL FROM runs WHERE run_id=?", rid)[0]
    assert (status, end) == ("FINISHED", True)
    assert q(db, "SELECT max(step) FROM metric_history WHERE run_id=? AND key='loss'", rid) == [(2,)]
    assert q(db, "SELECT count(*) FROM metric_history WHERE run_id=?", rid) == [(5,)]
    assert q(db, "SELECT last_update_time FROM runs WHERE run_id=?", rid) == [(1_000_020,)]


def test_deletion_run_and_experiment(env):
    client, uri, db = env
    a = client.create_experiment("lcbench/a")
    b = client.create_experiment("lcbench/b")
    r1 = make_run(client, a, "cfg-1")
    r2 = make_run(client, a, "cfg-2")
    make_run(client, b, "cfg-3")
    sync(tracking_uri=uri, db_path=db)

    client.delete_run(r1)
    rep = sync(tracking_uri=uri, db_path=db)
    assert rep.runs_deleted == 1
    for tbl in ("runs", "params", "tags", "metric_history", "metrics_latest"):
        assert q(db, f"SELECT count(*) FROM {tbl} WHERE run_id=?", r1) == [(0,)]
    assert q(db, "SELECT count(*) FROM runs WHERE run_id=?", r2) == [(1,)]

    client.delete_experiment(b)
    rep = sync(tracking_uri=uri, db_path=db)
    assert rep.runs_deleted == 1
    assert q(db, "SELECT count(*) FROM runs WHERE experiment_id=?", b) == [(0,)]
    assert q(db, "SELECT count(*) FROM sync_state WHERE experiment_id=?", b) == [(0,)]


def test_nan_and_inf_preserved(env):
    client, uri, db = env
    exp = client.create_experiment("lcbench/a")
    rid = make_run(client, exp, "cfg-1", values=[1.0, float("nan"), float("inf")])
    client.log_metric(rid, "neg", float("-inf"), timestamp=5, step=0)
    sync(tracking_uri=uri, db_path=db)
    vals = [v for (v,) in q(db, "SELECT value FROM metric_history WHERE run_id=? AND key='loss' "
                                "ORDER BY step", rid)]
    assert vals[0] == 1.0 and math.isnan(vals[1]) and vals[2] == math.inf
    assert q(db, "SELECT value FROM metric_history WHERE key='neg'") == [(-math.inf,)]
    (latest,) = q(db, "SELECT value FROM metrics_latest WHERE run_id=? AND key='loss'", rid)[0]
    assert latest == math.inf
    # NaN/inf must not make the run look "changed" forever.
    rep = sync(tracking_uri=uri, db_path=db)
    assert rep.runs_unchanged == 1 and rep.history_calls == 0


def test_full_and_experiment_filter_and_cli(env, capsys):
    client, uri, db = env
    a = client.create_experiment("lcbench/a")
    b = client.create_experiment("other/b")
    make_run(client, a, "cfg-1")
    make_run(client, b, "cfg-2")
    rep = sync(tracking_uri=uri, db_path=db, experiments=["lcbench/*"])
    assert rep.experiments == 1 and rep.runs_added == 1
    rep = sync(tracking_uri=uri, db_path=db, full=True)
    assert rep.runs_added == 1 and rep.runs_updated == 1
    assert q(db, "SELECT count(*) FROM runs") == [(2,)]
    assert main(["--tracking-uri", uri, "--db", str(db), "--workers", "2"]) == 0
    out = capsys.readouterr().out
    assert "added 0, updated 0, deleted 0" in out


def test_process_executor_matches_threads(env, tmp_path):
    client, uri, db = env
    exp = client.create_experiment("lcbench/a")
    for i in range(3):
        make_run(client, exp, f"cfg-{i}", values=[1.0, float("nan"), 2.0])
    sync(tracking_uri=uri, db_path=db, executor="thread", workers=2)
    db2 = tmp_path / "proc.duckdb"
    rep = sync(tracking_uri=uri, db_path=db2, executor="process", workers=2)
    assert rep.metric_points == 18
    sql = "SELECT run_id, key, step, value::VARCHAR, timestamp FROM metric_history ORDER BY ALL"
    assert q(db, sql) == q(db2, sql)


def test_clamped_inf_mapped_back(env):
    """MLflow's SQL store returns ~DBL_MAX for a logged inf; the mirror must store inf."""
    from mlflow_agent_retrieval.sync import _fix

    assert _fix(1.7976931348623157e308) == math.inf
    assert _fix(-1.7976931348623157e308) == -math.inf
    assert _fix(1e300) == math.inf and _fix(9.9e299) == 9.9e299
    assert math.isnan(_fix(float("nan")))

    client, uri, db = env
    exp = client.create_experiment("lcbench/a")
    rid = make_run(client, exp, "cfg-1", values=[1.0, 2.0, 3.0])
    client.log_metric(rid, "big", 1.7976931348623157e308, timestamp=7, step=0)
    client.log_metric(rid, "big", float("inf"), timestamp=8, step=1)
    # confirm what MLflow itself hands back, so the test documents the clamp
    raw = [m.value for m in client.get_metric_history(rid, "big")]
    assert all(v != math.inf and v > 1e300 for v in raw)
    sync(tracking_uri=uri, db_path=db)
    assert q(db, "SELECT value FROM metric_history WHERE key='big' ORDER BY step") == \
        [(math.inf,), (math.inf,)]
    assert q(db, "SELECT value FROM metrics_latest WHERE key='big'") == [(math.inf,)]


def test_experiment_tags_mirrored(env):
    """Experiment tags carry digest overrides (runbrief.primary_metric) and follow edits."""
    client, uri, db = env
    exp = client.create_experiment("reg/a", tags={"runbrief.primary_metric": "val_rmse"})
    make_run(client, exp, "brave-owl-1")
    sync(tracking_uri=uri, db_path=db, workers=2)
    assert ("runbrief.primary_metric", "val_rmse") in q(
        db, "SELECT key, value FROM experiment_tags WHERE experiment_id=?", exp)
    client.set_experiment_tag(exp, "runbrief.primary_metric", "val_mae")
    sync(tracking_uri=uri, db_path=db, workers=2)
    assert q(db, "SELECT value FROM experiment_tags WHERE experiment_id=? AND key='runbrief.primary_metric'",
             exp) == [("val_mae",)]
