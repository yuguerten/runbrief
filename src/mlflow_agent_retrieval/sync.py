"""Incremental mirror: MLflow tracking server -> DuckDB.

Produces the tables ``runs, params, tags, metric_history, metrics_latest, sync_state,
experiment_tags``
described in CONTRACT.md, using only the public ``MlflowClient`` API, so it works against
any tracking URI (sqlite, postgres, REST server, ...).

How "incremental" works
-----------------------
MLflow runs have no ``last_update_time`` attribute that ``search_runs`` can filter on
(only ``start_time`` / ``end_time``, and importers can backfill both with historical
values). Filtering on those would silently miss backfilled runs, late tag edits and
runs that keep logging. So each sync does one cheap paginated ``search_runs`` listing per
experiment (run info + params + tags + *latest* metrics, no history) and diffs it against
the mirror:

* new run                         -> insert run rows + fetch full metric history
* latest metrics / status changed -> upsert run rows + re-fetch metric history
  (this covers RUNNING -> FINISHED and runs that are still logging)
* only tags / params / name changed -> upsert run rows, keep the stored history
* unchanged                       -> nothing
* missing from the listing        -> deleted (soft-deleted, hard-deleted, or its
  experiment was deleted): removed from every table

Metric history is the expensive part; it is fetched only for new/changed runs, one
``get_metric_history(run_id, key)`` call per (run, key), in a thread pool. (MLflow 3.x's
client offers no full-history bulk call: ``get_metric_history_bulk_interval`` is
server-side only and *downsamples*, so it cannot be used for a faithful mirror.)

``runs.last_update_time`` is derived as max(start_time, end_time, latest metric
timestamp) and ``sync_state.last_synced_update_time`` is its maximum per experiment.

CLI: ``uv run python -m mlflow_agent_retrieval.sync [--full] [--experiments ...] [--workers N]``
"""
from __future__ import annotations

import argparse
import fnmatch
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
from mlflow.entities import ViewType  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from mlflow_agent_retrieval import config  # noqa: E402

PAGE_SIZE = 1000
PROCESS_MIN_JOBS = 4000  # below this, process start-up (~1-2 s) isn't worth it
# MLflow's SQL stores clamp +/-inf to +/-DBL_MAX; map it back so inf is stored as inf.
_INF_THRESHOLD = 1e300

SCHEMA = """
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
CREATE TABLE IF NOT EXISTS experiment_tags(experiment_id VARCHAR, key VARCHAR, value VARCHAR);
"""
RUN_TABLES = ("runs", "params", "tags", "metric_history", "metrics_latest")

RUN_COLS = ["run_id", "experiment_id", "experiment_name", "run_name", "status",
            "start_time", "end_time", "last_update_time", "parent_run_id", "note",
            "error_type", "error_message"]


@dataclass
class SyncReport:
    tracking_uri: str
    db_path: str
    full: bool
    experiments: int = 0
    runs_seen: int = 0
    runs_added: int = 0
    runs_updated: int = 0
    runs_deleted: int = 0
    runs_unchanged: int = 0
    history_calls: int = 0
    metric_points: int = 0
    seconds: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        t = " ".join(f"{k}={v:.2f}s" for k, v in self.timings.items())
        return (
            f"sync {'full' if self.full else 'incremental'}: {self.experiments} experiments, "
            f"{self.runs_seen} runs seen | added {self.runs_added}, updated {self.runs_updated}, "
            f"deleted {self.runs_deleted}, unchanged {self.runs_unchanged} | "
            f"{self.metric_points} metric points via {self.history_calls} history calls | "
            f"{self.seconds:.2f}s ({t})"
        )


def _fix(v: float) -> float:
    # SQL stores return +/-DBL_MAX (possibly rounded, e.g. 1.79769313486232e308 from
    # sqlite) for a logged +/-inf; any |v| >= 1e300 is treated as that clamp.
    if v >= _INF_THRESHOLD:
        return math.inf
    if v <= -_INF_THRESHOLD:
        return -math.inf
    return v


def _canon(v: float) -> str:
    # NaN != NaN, so compare via repr.
    return repr(_fix(float(v)))


def _ts(ms):
    return None if ms is None else pd.Timestamp(int(ms), unit="ms")


def _latest(run) -> list:
    # RunData.metrics only exposes values; the Metric objects carry step/timestamp.
    objs = getattr(run.data, "_metric_objs", None)
    if objs is None:  # pragma: no cover - defensive for other MLflow versions
        return []
    return list(objs)


def _metric_fp(run) -> frozenset:
    return frozenset((m.key, _canon(m.value), int(m.step)) for m in _latest(run))


def _meta_fp(run) -> tuple:
    return (
        run.info.run_name, run.info.status, run.info.end_time,
        frozenset(run.data.params.items()), frozenset(run.data.tags.items()),
    )


def connect(db_path: str | Path | None = None) -> duckdb.DuckDBPyConnection:
    path = Path(db_path) if db_path else config.duckdb_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    return con


def _load_mirror(con, exp_ids: list[str]) -> tuple[dict, dict]:
    """Return {run_id: meta_fp} and {run_id: metric_fp} for runs stored for exp_ids."""
    if not exp_ids:
        return {}, {}
    q = "SELECT run_id, run_name, status, epoch_ms(end_time) FROM runs WHERE experiment_id IN ?"
    base = {r[0]: r[1:] for r in con.execute(q, [exp_ids]).fetchall()}
    params: dict = {rid: [] for rid in base}
    tags: dict = {rid: [] for rid in base}
    mets: dict = {rid: [] for rid in base}
    sub = "SELECT run_id FROM runs WHERE experiment_id IN ?"
    for rid, k, v in con.execute(f"SELECT run_id, key, value FROM params WHERE run_id IN ({sub})", [exp_ids]).fetchall():
        params[rid].append((k, v))
    for rid, k, v in con.execute(f"SELECT run_id, key, value FROM tags WHERE run_id IN ({sub})", [exp_ids]).fetchall():
        tags[rid].append((k, v))
    for rid, k, v, s in con.execute(f"SELECT run_id, key, value, step FROM metrics_latest WHERE run_id IN ({sub})", [exp_ids]).fetchall():
        mets[rid].append((k, _canon(v), int(s)))
    meta = {rid: (name, status, end, frozenset(params[rid]), frozenset(tags[rid]))
            for rid, (name, status, end) in base.items()}
    metric = {rid: frozenset(mets[rid]) for rid in base}
    return meta, metric


def _list_runs(client: MlflowClient, exp_id: str) -> list:
    out, token = [], None
    while True:
        page = client.search_runs([exp_id], run_view_type=ViewType.ACTIVE_ONLY,
                                  max_results=PAGE_SIZE, page_token=token)
        out.extend(page)
        token = page.token
        if not token:
            return out


def _select_experiments(client: MlflowClient, patterns: list[str] | None):
    exps, token = [], None
    while True:
        page = client.search_experiments(view_type=ViewType.ACTIVE_ONLY, max_results=1000,
                                         page_token=token)
        exps.extend(page)
        token = page.token
        if not token:
            break
    if patterns:
        exps = [e for e in exps
                if any(e.experiment_id == p or fnmatch.fnmatchcase(e.name, p) for p in patterns)]
    return exps


def _run_rows(run, exp_name: str) -> dict:
    tags = run.data.tags
    latest = _latest(run)
    lut = max([run.info.start_time or 0, run.info.end_time or 0]
              + [int(m.timestamp) for m in latest])
    return {
        "run_id": run.info.run_id,
        "experiment_id": run.info.experiment_id,
        "experiment_name": exp_name,
        "run_name": run.info.run_name,
        "status": run.info.status,
        "start_time": _ts(run.info.start_time),
        "end_time": _ts(run.info.end_time),
        "last_update_time": lut,
        "parent_run_id": tags.get("lineage.parent"),
        "note": tags.get("mlflow.note.content"),
        "error_type": tags.get("error.type"),
        "error_message": tags.get("error.message"),
    }


def _fetch_history(client: MlflowClient, run_id: str, key: str):
    last_err = None
    for attempt in range(3):
        try:
            return [(run_id, key, int(m.step), _fix(float(m.value)), int(m.timestamp))
                    for m in client.get_metric_history(run_id, key)]
        except Exception as e:  # transient REST errors: retry with backoff
            last_err = e
            time.sleep(0.2 * (attempt + 1))
    raise last_err  # type: ignore[misc]


# --- process-pool path (local SQL stores: the ORM work is CPU/GIL-bound, threads don't help)
_PROC_CLIENT: MlflowClient | None = None


def _proc_init(uri: str) -> None:
    global _PROC_CLIENT
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    _PROC_CLIENT = MlflowClient(tracking_uri=uri)


def _proc_fetch(batch: list[tuple[str, str]]) -> list:
    out: list = []
    for run_id, key in batch:
        out.extend(_fetch_history(_PROC_CLIENT, run_id, key))  # type: ignore[arg-type]
    return out


def _use_processes(uri: str, n_jobs: int, executor: str) -> bool:
    if executor != "auto":
        return executor == "process"
    remote = uri.split(":", 1)[0].lower() in ("http", "https", "databricks", "uc")
    return not remote and n_jobs >= PROCESS_MIN_JOBS


def _fetch_all(client, uri, jobs, workers, executor, verbose) -> list:
    history: list = []
    workers = max(1, workers)
    if _use_processes(uri, len(jobs), executor):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        size = max(1, min(500, len(jobs) // (workers * 4) or 1))
        batches = [jobs[i:i + size] for i in range(0, len(jobs), size)]
        # spawn, not fork: never share the parent's SQLAlchemy connections.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=_proc_init, initargs=(uri,)) as pool:
            for i, rows in enumerate(pool.map(_proc_fetch, batches)):
                history.extend(rows)
                if verbose:
                    print(f"  history batch {i + 1}/{len(batches)}", file=sys.stderr)
        return history
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, rows in enumerate(pool.map(lambda j: _fetch_history(client, *j), jobs)):
            history.extend(rows)
            if verbose and (i + 1) % 1000 == 0:
                print(f"  history {i + 1}/{len(jobs)}", file=sys.stderr)
    return history


def _to_arrow(df: pd.DataFrame) -> pa.Table:
    # pandas -> DuckDB/Arrow turns NaN into NULL by default; keep NaN as a real value in
    # float columns (missing values there are impossible: metrics always have a value).
    cols = {}
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            cols[c] = pa.array(df[c].to_numpy(), type=pa.float64(), from_pandas=False)
        else:
            cols[c] = pa.Array.from_pandas(df[c])
    return pa.table(cols)


def _insert_df(con, table: str, df: pd.DataFrame) -> None:
    if len(df):
        con.register("_df", _to_arrow(df))
        con.execute(f"INSERT INTO {table} SELECT * FROM _df")
        con.unregister("_df")


def sync(
    tracking_uri: str | None = None,
    db_path: str | Path | None = None,
    full: bool = False,
    workers: int = 8,
    experiments: list[str] | None = None,
    verbose: bool = False,
    executor: str = "auto",
) -> SyncReport:
    """Mirror MLflow into DuckDB and return a :class:`SyncReport`.

    ``experiments``: ids or name globs (default: all active experiments).
    ``workers``: parallelism for metric-history fetching.
    ``executor``: "thread", "process" or "auto" (processes for local SQL stores with many
    history calls, threads for HTTP tracking servers where the work is I/O-bound).
    """
    t0 = time.perf_counter()
    uri = tracking_uri or config.tracking_uri()
    path = Path(db_path) if db_path else config.duckdb_path()
    rep = SyncReport(tracking_uri=uri, db_path=str(path), full=full)
    client = MlflowClient(tracking_uri=uri)

    def lap(name: str, since: float) -> float:
        now = time.perf_counter()
        rep.timings[name] = rep.timings.get(name, 0.0) + now - since
        return now

    t = time.perf_counter()
    exps = _select_experiments(client, experiments)
    exp_ids = [e.experiment_id for e in exps]
    rep.experiments = len(exps)
    listed: dict[str, list] = {}
    for e in exps:
        listed[e.experiment_id] = _list_runs(client, e.experiment_id)
    rep.runs_seen = sum(len(v) for v in listed.values())
    t = lap("list", t)

    con = connect(path)
    if full:
        old_meta, old_metric = {}, {}
        if experiments:
            existing = {r[0] for r in con.execute(
                "SELECT run_id FROM runs WHERE experiment_id IN ?", [exp_ids]).fetchall()} if exp_ids else set()
        else:
            existing = {r[0] for r in con.execute("SELECT run_id FROM runs").fetchall()}
    else:
        if experiments:
            old_meta, old_metric = _load_mirror(con, exp_ids)
        else:
            all_ids = [r[0] for r in con.execute("SELECT DISTINCT experiment_id FROM runs").fetchall()]
            old_meta, old_metric = _load_mirror(con, all_ids)
        existing = set(old_meta)

    exp_name = {e.experiment_id: e.name for e in exps}
    upsert, need_history, seen = [], [], set()
    for eid, runs in listed.items():
        for run in runs:
            rid = run.info.run_id
            seen.add(rid)
            if full or rid not in old_meta:
                upsert.append(run)
                need_history.append(run)
                if rid in existing:
                    rep.runs_updated += 1
                else:
                    rep.runs_added += 1
                continue
            metric_changed = old_metric.get(rid) != _metric_fp(run) or \
                old_meta[rid][1] != run.info.status
            if metric_changed or old_meta[rid] != _meta_fp(run):
                upsert.append(run)
                rep.runs_updated += 1
                if metric_changed:
                    need_history.append(run)
            else:
                rep.runs_unchanged += 1
    deleted = sorted(existing - seen)
    rep.runs_deleted = len(deleted)
    t = lap("diff", t)

    # Fetch metric history in parallel for new/changed runs.
    jobs = [(r.info.run_id, m.key) for r in need_history for m in _latest(r)]
    rep.history_calls = len(jobs)
    history = _fetch_all(client, uri, jobs, workers, executor, verbose) if jobs else []
    rep.metric_points = len(history)
    t = lap("history", t)

    # Build frames.
    runs_df = pd.DataFrame([_run_rows(r, exp_name[r.info.experiment_id]) for r in upsert],
                           columns=RUN_COLS)
    for c in ("start_time", "end_time"):
        runs_df[c] = pd.to_datetime(runs_df[c])
    params_df = pd.DataFrame([(r.info.run_id, k, v) for r in upsert for k, v in r.data.params.items()],
                             columns=["run_id", "key", "value"], dtype=object)
    tags_df = pd.DataFrame([(r.info.run_id, k, v) for r in upsert for k, v in r.data.tags.items()],
                           columns=["run_id", "key", "value"], dtype=object)
    latest_df = pd.DataFrame(
        [(r.info.run_id, m.key, _fix(float(m.value)), int(m.step)) for r in upsert for m in _latest(r)],
        columns=["run_id", "key", "value", "step"])
    latest_df = latest_df.astype({"value": "float64", "step": "int64"})
    hist_df = pd.DataFrame(history, columns=["run_id", "key", "step", "value", "timestamp"])
    hist_df = hist_df.astype({"step": "int64", "value": "float64", "timestamp": "int64"})
    hist_ids = sorted({r.info.run_id for r in need_history})
    upsert_ids = sorted({r.info.run_id for r in upsert})

    # Write everything in one transaction so readers never see a half-synced mirror.
    con.execute("BEGIN TRANSACTION")
    try:
        if full and not experiments:
            for tbl in RUN_TABLES + ("sync_state",):
                con.execute(f"DELETE FROM {tbl}")
        elif full:
            con.execute("DELETE FROM sync_state WHERE experiment_id IN ?", [exp_ids])
        drop_all = sorted(set(deleted) | (existing & set(upsert_ids)) if full else set(deleted))
        if drop_all:
            con.register("_ids", pd.DataFrame({"run_id": drop_all}))
            for tbl in RUN_TABLES:
                con.execute(f"DELETE FROM {tbl} WHERE run_id IN (SELECT run_id FROM _ids)")
            con.unregister("_ids")
        if not full:
            if upsert_ids:
                con.register("_ids", pd.DataFrame({"run_id": upsert_ids}))
                for tbl in ("runs", "params", "tags", "metrics_latest"):
                    con.execute(f"DELETE FROM {tbl} WHERE run_id IN (SELECT run_id FROM _ids)")
                con.unregister("_ids")
            if hist_ids:
                con.register("_ids", pd.DataFrame({"run_id": hist_ids}))
                con.execute("DELETE FROM metric_history WHERE run_id IN (SELECT run_id FROM _ids)")
                con.unregister("_ids")
        _insert_df(con, "runs", runs_df)
        _insert_df(con, "params", params_df)
        _insert_df(con, "tags", tags_df)
        _insert_df(con, "metrics_latest", latest_df)
        _insert_df(con, "metric_history", hist_df)
        # Experiment tags are tiny: rewrite them for every listed experiment (carry overrides such as
        # runbrief.primary_metric / runbrief.direction for the digest).
        if experiments:
            if exp_ids:
                con.execute("DELETE FROM experiment_tags WHERE experiment_id IN ?", [exp_ids])
        else:
            con.execute("DELETE FROM experiment_tags")
        etags = pd.DataFrame([(e.experiment_id, k, v) for e in exps for k, v in (e.tags or {}).items()],
                             columns=["experiment_id", "key", "value"], dtype=object)
        _insert_df(con, "experiment_tags", etags)
        # Experiments no longer present (deleted) lose their sync_state when syncing everything.
        if not experiments:
            if exp_ids:
                con.execute("DELETE FROM sync_state WHERE experiment_id NOT IN ?", [exp_ids])
            else:
                con.execute("DELETE FROM sync_state")
        for eid in exp_ids:
            wm = con.execute("SELECT max(last_update_time) FROM runs WHERE experiment_id = ?",
                             [eid]).fetchone()[0]
            con.execute(
                "INSERT OR REPLACE INTO sync_state VALUES (?, ?, now()::TIMESTAMP)", [eid, wm])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    lap("write", t)
    rep.seconds = time.perf_counter() - t0
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mlflow_agent_retrieval.sync",
                                 description="Mirror MLflow runs into DuckDB (incremental).")
    ap.add_argument("--full", action="store_true", help="rebuild the mirror from scratch")
    ap.add_argument("--experiments", nargs="+", metavar="EXP",
                    help="experiment ids or name globs, e.g. 'lcbench/*' (default: all)")
    ap.add_argument("--workers", type=int, default=8, help="threads for metric history (default 8)")
    ap.add_argument("--executor", choices=["auto", "thread", "process"], default="auto")
    ap.add_argument("--tracking-uri", default=None, help="default: config.tracking_uri()")
    ap.add_argument("--db", default=None, help="DuckDB path (default: config.duckdb_path())")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    rep = sync(tracking_uri=a.tracking_uri, db_path=a.db, full=a.full, workers=a.workers,
               experiments=a.experiments, verbose=a.verbose, executor=a.executor)
    print(rep.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
