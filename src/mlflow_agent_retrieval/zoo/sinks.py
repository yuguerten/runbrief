"""Write a :class:`~.gen.Zoo` somewhere runbrief can read it.

* :func:`write_mlflow` goes through the public ``MlflowClient`` (then run ``sync``). Exercises
  the whole pipeline but costs ~3 s per new sqlite store plus ~20 ms per run.
* :func:`write_mirror` writes the sync-schema tables of CONTRACT.md straight into DuckDB,
  emulating what ``sync`` stores (deleted runs dropped, +/-1e300 clamp read back as inf,
  ``lineage.parent`` / note / error tags denormalised). Used for the large shapes, which
  would take far too long through MLflow. ``tests/test_zoo_invariants.py`` checks that both
  sinks give the same mirror for the same zoo.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa

from .gen import Zoo, ZRun

MLFLOW_TAG_MAX = 8000  # MLflow truncates run tag values to this length

# Sync output schema, copied from CONTRACT.md ("written by sync").
MIRROR_DDL = """
CREATE TABLE IF NOT EXISTS runs(
    run_id VARCHAR PRIMARY KEY, experiment_id VARCHAR, experiment_name VARCHAR,
    run_name VARCHAR, status VARCHAR, start_time TIMESTAMP, end_time TIMESTAMP,
    last_update_time BIGINT, parent_run_id VARCHAR, note VARCHAR,
    error_type VARCHAR, error_message VARCHAR);
CREATE TABLE IF NOT EXISTS params(run_id VARCHAR, key VARCHAR, value VARCHAR);
CREATE TABLE IF NOT EXISTS tags(run_id VARCHAR, key VARCHAR, value VARCHAR);
CREATE TABLE IF NOT EXISTS metric_history(
    run_id VARCHAR, key VARCHAR, step BIGINT, value DOUBLE, timestamp BIGINT);
CREATE TABLE IF NOT EXISTS metrics_latest(
    run_id VARCHAR, key VARCHAR, value DOUBLE, step BIGINT);
CREATE TABLE IF NOT EXISTS sync_state(
    experiment_id VARCHAR PRIMARY KEY, last_synced_update_time BIGINT, synced_at TIMESTAMP);
"""


def _clamp(v: np.ndarray) -> np.ndarray:
    """What a SQL MLflow store hands back: +/-inf -> +/-DBL_MAX; sync reads |v|>=1e300 as inf."""
    v = v.astype(float, copy=True)
    big = np.isfinite(v) & (np.abs(v) >= 1e300)
    v[big] = np.sign(v[big]) * np.inf
    return v


def _resolve_tags(r: ZRun, ids: dict[str, str], compat: bool) -> dict[str, str]:
    out = {}
    for k, v in r.tags.items():
        if isinstance(v, str) and v.startswith("@") and v[1:] in ids:
            v = ids[v[1:]]
        if compat:
            v = v[:MLFLOW_TAG_MAX]
        out[k] = v
    if r.name:
        out.setdefault("mlflow.runName", r.name)
    return out


def _latest(s: np.ndarray, v: np.ndarray, t: np.ndarray) -> int:
    """Index of MLflow's 'latest' point: max (step, timestamp, value), NaN lowest."""
    vv = np.where(np.isnan(v), -np.inf, v)
    return int(np.lexsort((vv, t, s))[-1])


def write_mirror(zoo: Zoo, db_path: str | Path, only: set[str] | None = None,
                 mlflow_compat: bool = True) -> dict[str, str]:
    """Write the sync tables for the zoo's live runs (``only``: subset of run keys, appended).

    Returns {run key: run_id}. ``mlflow_compat`` truncates tags to MLflow's 8000 chars.
    """
    seed = zoo.spec.seed
    ids = {r.key: r.run_id(seed) for r in zoo.runs}
    exp_id = {e: str(i + 1) for i, e in enumerate(zoo.experiments)}
    live = [r for r in zoo.live_runs() if only is None or r.key in only]
    run_rows, prm, tg = [], ([], [], []), ([], [], [])
    h_id, h_key, h_step, h_val, h_ts = [], [], [], [], []
    l_rows = ([], [], [], [])
    for r in live:
        rid = ids[r.key]
        tags = _resolve_tags(r, ids, mlflow_compat)
        lut = [r.start_ms or 0, r.end_ms or 0]
        for k, (s, v, t) in r.metrics.items():
            if not len(s):
                continue
            n = len(s)
            h_id.append(np.full(n, rid, dtype=object))
            h_key.append(np.full(n, k, dtype=object))
            h_step.append(s)
            h_val.append(_clamp(v))
            h_ts.append(t)
            i = _latest(s, v, t)
            for col, x in zip(l_rows, (rid, k, float(_clamp(v[i:i + 1])[0]), int(s[i]))):
                col.append(x)
            lut.append(int(t[i]))
        for k, v in r.params.items():
            for col, x in zip(prm, (rid, k, v)):
                col.append(x)
        for k, v in tags.items():
            for col, x in zip(tg, (rid, k, v)):
                col.append(x)
        run_rows.append((rid, exp_id[r.experiment], r.experiment, r.name, r.status,
                         r.start_ms, r.end_ms, max(lut), tags.get("lineage.parent"),
                         tags.get("mlflow.note.content"), tags.get("error.type"),
                         tags.get("error.message")))
    con = duckdb.connect(str(db_path))
    try:
        con.execute("SET threads = 2")
        con.execute(MIRROR_DDL)
        con.execute("BEGIN TRANSACTION")
        if run_rows:
            cols = list(zip(*run_rows))
            t = pa.table({
                "run_id": pa.array(cols[0], pa.string()), "experiment_id": pa.array(cols[1], pa.string()),
                "experiment_name": pa.array(cols[2], pa.string()), "run_name": pa.array(cols[3], pa.string()),
                "status": pa.array(cols[4], pa.string()),
                "start_time": pa.array(cols[5], pa.timestamp("ms")), "end_time": pa.array(cols[6], pa.timestamp("ms")),
                "last_update_time": pa.array(cols[7], pa.int64()), "parent_run_id": pa.array(cols[8], pa.string()),
                "note": pa.array(cols[9], pa.string()), "error_type": pa.array(cols[10], pa.string()),
                "error_message": pa.array(cols[11], pa.string())})
            _ins(con, "runs", t)
        _ins(con, "params", pa.table({"run_id": pa.array(prm[0], pa.string()), "key": pa.array(prm[1], pa.string()),
                                      "value": pa.array(prm[2], pa.string())}))
        _ins(con, "tags", pa.table({"run_id": pa.array(tg[0], pa.string()), "key": pa.array(tg[1], pa.string()),
                                    "value": pa.array(tg[2], pa.string())}))
        _ins(con, "metrics_latest", pa.table({
            "run_id": pa.array(l_rows[0], pa.string()), "key": pa.array(l_rows[1], pa.string()),
            "value": pa.array(np.array(l_rows[2], dtype=float), pa.float64()),
            "step": pa.array(l_rows[3], pa.int64())}))
        if h_id:
            # chunked so the 200K-point and 50K-run shapes don't build one giant Python list
            for a in range(0, len(h_id), 2000):
                sl = slice(a, a + 2000)
                _ins(con, "metric_history", pa.table({
                    "run_id": pa.array(np.concatenate(h_id[sl]), pa.string()),
                    "key": pa.array(np.concatenate(h_key[sl]), pa.string()),
                    "step": pa.array(np.concatenate(h_step[sl]), pa.int64()),
                    "value": pa.array(np.concatenate(h_val[sl]), pa.float64()),
                    "timestamp": pa.array(np.concatenate(h_ts[sl]), pa.int64())}))
        con.execute("DELETE FROM sync_state")
        con.execute("INSERT INTO sync_state SELECT experiment_id, max(last_update_time), now()::TIMESTAMP "
                    "FROM runs GROUP BY experiment_id")
        con.execute("COMMIT")
    finally:
        con.close()
    return ids


def _ins(con, table: str, t: pa.Table) -> None:
    if t.num_rows:
        con.register("_zoo_tmp", t)
        con.execute(f"INSERT INTO {table} SELECT * FROM _zoo_tmp")
        con.unregister("_zoo_tmp")


def write_mlflow(zoo: Zoo, tracking_uri: str, artifact_root: str | Path) -> dict[str, str]:
    """Log the zoo through MlflowClient. Returns {run key: MLflow run_id}."""
    import os
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    from mlflow.entities import Metric, Param, RunTag
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    root = Path(artifact_root)
    exp_ids = {}
    for i, e in enumerate(zoo.experiments):
        exp_ids[e] = client.create_experiment(e, artifact_location=(root / f"exp{i}").resolve().as_uri())
    ids: dict[str, str] = {}
    pending = list(zoo.runs)
    while pending:  # parents first, so tags can point at real run ids
        ready = [r for r in pending if not r.parent or r.parent in ids]
        if not ready:
            raise ValueError("parent cycle in zoo")
        for r in ready:
            run = client.create_run(exp_ids[r.experiment], start_time=r.start_ms, run_name=r.name)
            rid = ids[r.key] = run.info.run_id
            ms = [Metric(k, float(v[i]), int(t[i]), int(s[i]))
                  for k, (s, v, t) in r.metrics.items() for i in range(len(s))]
            ps = [Param(k, v) for k, v in r.params.items()]
            ts = [RunTag(k, v) for k, v in _resolve_tags(r, ids, True).items() if k != "mlflow.runName"]
            for a in range(0, len(ms), 1000):
                client.log_batch(rid, metrics=ms[a:a + 1000])
            for a in range(0, len(ps), 100):
                client.log_batch(rid, params=ps[a:a + 100])
            for a in range(0, len(ts), 100):
                client.log_batch(rid, tags=ts[a:a + 100])
            for name, text in r.artifacts.items():
                client.log_text(rid, text, name)
            if r.status in ("FINISHED", "FAILED", "KILLED"):
                client.set_terminated(rid, status=r.status, end_time=r.end_ms)
            elif r.status != "RUNNING":
                client.update_run(rid, status=r.status)
        pending = [r for r in pending if r.key not in ids]
    for r in zoo.runs:
        if r.deleted:
            client.delete_run(ids[r.key])
    for e in zoo.deleted_experiments:
        client.delete_experiment(exp_ids[e])
    return ids
