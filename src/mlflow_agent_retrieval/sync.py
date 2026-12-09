"""Incremental mirror: MLflow tracking server -> DuckDB.

Produces the tables ``runs, params, tags, metric_history, metrics_latest, sync_state,
experiment_tags, experiments, sync_issues``
described in CONTRACT.md, using only the public ``MlflowClient`` API, so it works against
any tracking URI (sqlite, postgres, REST server, ``file://`` or plain-path ``mlruns/`` folder).

Real stores are messy, and one bad run never stops a sync
----------------------------------------------------------
* ``mlruns/`` folder stores: MLflow 3.x refuses them unless ``MLFLOW_ALLOW_FILE_STORE=true``.
  runbrief only reads, so the sync sets it for its own process when the URI is a file store.
  The store is read through a temporary view of symlinks (with an empty ``.trash/`` if it
  has none), so nothing is ever written into it and read-only stores work.
  A missing folder is an error (MLflow would silently create an empty store).
* Unreadable runs (e.g. an empty ``meta.yaml`` left by a killed job) make ``search_runs`` fail
  for their whole experiment. The sync then lists the run folders and reads each with
  ``get_run``, skipping the ones that fail. Unreadable experiments are skipped too (their
  mirrored runs are kept), and a run whose metric history cannot be read (e.g. a run folder
  without ``artifacts/``, which MLflow's path check rejects) is kept without history and
  retried on the next sync. Everything skipped is recorded in ``sync_issues`` and counted in
  the summary line.
* Several experiments may share a name (file stores allow it). Everything is keyed by
  ``experiment_id``; ``runs.experiment_name`` holds the display name, ``name [short id]`` when
  the name is ambiguous (table ``experiments`` keeps the raw MLflow name).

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
import contextlib
import fnmatch
import math
import os
import re
import sys
import tempfile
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
CREATE TABLE IF NOT EXISTS experiments(
    experiment_id VARCHAR PRIMARY KEY, name VARCHAR, display_name VARCHAR);
CREATE TABLE IF NOT EXISTS sync_issues(
    kind VARCHAR, experiment_id VARCHAR, run_id VARCHAR, error VARCHAR,
    first_seen TIMESTAMP, last_seen TIMESTAMP);
"""
ISSUE_COLS = ["kind", "experiment_id", "run_id", "error"]
_ERR_CHARS = 300
# Experiment sub-folders of a file store that are not runs (MLflow's FileStore.RESERVED_EXPERIMENT_FOLDERS).
_FILE_STORE_RESERVED = {"tags", "datasets", "traces", "models"}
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
    # Things MLflow could not read; the sync skips them instead of failing (see sync_issues).
    issues: list[tuple[str, str | None, str | None, str]] = field(default_factory=list)

    def issue_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for kind, *_ in self.issues:
            out[kind] = out.get(kind, 0) + 1
        return out

    def summary(self) -> str:
        t = " ".join(f"{k}={v:.2f}s" for k, v in self.timings.items())
        c = self.issue_counts()
        issues = (f"unreadable: {c.get('experiment', 0)} experiments, {c.get('run', 0)} runs, "
                  f"{c.get('history', 0)} metric histories (see table sync_issues) | ") if c else ""
        return (
            f"sync {'full' if self.full else 'incremental'}: {self.experiments} experiments, "
            f"{self.runs_seen} runs seen | added {self.runs_added}, updated {self.runs_updated}, "
            f"deleted {self.runs_deleted}, unchanged {self.runs_unchanged} | "
            f"{self.metric_points} metric points via {self.history_calls} history calls | "
            f"{issues}{self.seconds:.2f}s ({t})"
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


def file_store_root(uri: str) -> Path | None:
    """Local directory of a ``file://`` or plain-path tracking URI (an ``mlruns/`` folder), else None."""
    scheme = uri.split(":", 1)[0].lower() if re.match(r"^[A-Za-z][A-Za-z0-9+.-]+:", uri) else ""
    if scheme == "file":
        from mlflow.utils.file_utils import local_file_uri_to_path
        return Path(local_file_uri_to_path(uri))
    if scheme == "":
        return Path(uri)
    return None


def _prepare_tracking(uri: str) -> Path | None:
    """Allow MLflow's file store for this process (runbrief only reads it) and check the folder exists.

    MLflow 3.x refuses ``mlruns/`` folder stores unless ``MLFLOW_ALLOW_FILE_STORE=true``. Its
    FileStore also *creates* a fresh store when the folder is missing, so a typo would sync an
    empty mirror: fail with a clear message instead.
    """
    root = file_store_root(uri)
    if root is not None:
        if not root.is_dir():
            raise SystemExit(f"MLflow file store not found: {root} (tracking URI {uri!r})")
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    return root


@contextlib.contextmanager
def _read_view(uri: str, root: Path | None):
    """Tracking URI to read through, guaranteeing nothing is written into a file store.

    MLflow's FileStore creates ``.trash/`` when the store has none (and fails on a read-only
    store). For file stores, read through a temporary folder holding a symlink to every entry of
    the store plus an empty ``.trash/`` when the store lacks one. Other URIs are used as given.
    """
    if root is None:
        yield uri
        return
    with tempfile.TemporaryDirectory(prefix="runbrief-view-") as tmp:
        view = Path(tmp) / "mlruns"
        view.mkdir()
        for entry in root.iterdir():
            (view / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
        (view / ".trash").mkdir(exist_ok=True)
        yield view.as_uri()


def _err(e: BaseException) -> str:
    msg = f"{type(e).__name__}: {e}".strip().replace("\n", " ")
    return msg if len(msg) <= _ERR_CHARS else msg[:_ERR_CHARS - 3] + "..."


def _search_runs(client: MlflowClient, exp_id: str) -> list:
    out, token = [], None
    while True:
        page = client.search_runs([exp_id], run_view_type=ViewType.ACTIVE_ONLY,
                                  max_results=PAGE_SIZE, page_token=token)
        out.extend(page)
        token = page.token
        if not token:
            return out


def _run_dirs(root: Path, exp_id: str) -> list[str]:
    """Run-like sub-folders of a file-store experiment (what MLflow's FileStore would try to read)."""
    d = root / exp_id
    if not d.is_dir():
        return []
    out = []
    for c in sorted(d.iterdir()):
        if not c.is_dir() or c.name in _FILE_STORE_RESERVED or c.name.startswith("."):
            continue
        if any((c / s).exists() for s in ("meta.yaml", "metrics", "params", "tags")):
            out.append(c.name)
    return out


def _diagnose(root: Path | None, exp_id: str, run_id: str) -> str:
    """Why a file-store run folder is unreadable, as far as its layout tells ('' if unknown)."""
    if root is None:
        return ""
    d = root / exp_id / run_id
    meta = d / "meta.yaml"
    if not meta.is_file() or meta.stat().st_size == 0:
        return "meta.yaml empty or missing (run killed while writing it?); "
    missing = [s for s in ("metrics", "params", "artifacts") if not (d / s).is_dir()]
    return f"run folder lacks {', '.join(s + '/' for s in missing)}; " if missing else ""


def _list_runs(client: MlflowClient, exp_id: str, root: Path | None, issues: list) -> list | None:
    """Active runs of one experiment, skipping the ones MLflow cannot read.

    ``search_runs`` reads a whole experiment at once and fails as a whole when a single run is
    corrupt (e.g. an empty ``meta.yaml`` in a file store). Then, for file stores, list the run
    folders and read each with ``get_run``, recording the unreadable ones. Returns None when the
    experiment's runs could not be listed at all (its mirrored runs are then kept as they are).
    """
    try:
        return _search_runs(client, exp_id)
    except Exception as e:
        first = e
    if root is None:
        issues.append(("experiment", exp_id, None, "search_runs failed: " + _err(first)))
        return None
    runs = []
    for rid in _run_dirs(root, exp_id):
        try:
            run = client.get_run(rid)
        except Exception as e:
            issues.append(("run", exp_id, rid, _diagnose(root, exp_id, rid) + _err(e)))
            continue
        if run.info.experiment_id == exp_id and run.info.lifecycle_stage == "active":
            runs.append(run)
    return runs


def _all_experiments(client: MlflowClient, root: Path | None, issues: list) -> list:
    exps, token = [], None
    try:
        while True:
            page = client.search_experiments(view_type=ViewType.ACTIVE_ONLY, max_results=1000,
                                             page_token=token)
            exps.extend(page)
            token = page.token
            if not token:
                break
    except Exception:
        if root is None:
            raise
        exps = []  # one corrupt experiment broke the listing: read them one by one below
    if root is not None:
        # The file store silently drops experiments with a missing or empty meta.yaml; read every
        # experiment folder it did not return, one by one, and record the unreadable ones.
        known = {e.experiment_id for e in exps}
        for d in sorted(root.iterdir()):
            if not d.is_dir() or d.name.startswith(".") or d.name in known or d.name == "models":
                continue
            try:
                e = client.get_experiment(d.name)
            except Exception as err:
                issues.append(("experiment", d.name, None, _err(err)))
                continue
            if e is not None and e.lifecycle_stage == "active":
                exps.append(e)
    return exps


def _select(exps: list, patterns: list[str] | None) -> list:
    if not patterns:
        return exps
    return [e for e in exps
            if any(e.experiment_id == p or fnmatch.fnmatchcase(e.name, p) for p in patterns)]


def display_names(exps: list[tuple[str, str]]) -> dict[str, str]:
    """experiment_id -> name shown to agents: the name, or ``name [short id]`` when several
    experiments share it (MLflow file stores allow duplicate names)."""
    by_name: dict[str, list[str]] = {}
    for eid, name in exps:
        by_name.setdefault(name or "", []).append(eid)
    out = {}
    for name, ids in by_name.items():
        if len(ids) == 1:
            out[ids[0]] = name or ids[0]
            continue
        n = 6
        while n < max(len(i) for i in ids) and len({i[:n] for i in ids}) < len(ids):
            n += 1
        for i in ids:
            short = i if len(i) <= 8 else i[:n]
            out[i] = f"{name} [{short}]" if name else i
    return out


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


_PERMANENT = {"RESOURCE_DOES_NOT_EXIST", "INVALID_STATE", "INVALID_PARAMETER_VALUE"}


def _fetch_history(client: MlflowClient, run_id: str, key: str):
    last_err = None
    for attempt in range(3):
        try:
            return [(run_id, key, int(m.step), _fix(float(m.value)), int(m.timestamp))
                    for m in client.get_metric_history(run_id, key)]
        except Exception as e:  # transient REST errors: retry with backoff
            last_err = e
            if getattr(e, "error_code", None) in _PERMANENT:
                break
            time.sleep(0.2 * (attempt + 1))
    raise last_err  # type: ignore[misc]


def _fetch_safe(client: MlflowClient, run_id: str, key: str) -> tuple[list, tuple | None]:
    """(rows, None) or ([], (run_id, error)): one unreadable history never stops the sync."""
    try:
        return _fetch_history(client, run_id, key), None
    except Exception as e:
        return [], (run_id, f"get_metric_history({key!r}) failed: {_err(e)}")


# --- process-pool path (local SQL stores: the ORM work is CPU/GIL-bound, threads don't help)
_PROC_CLIENT: MlflowClient | None = None


def _proc_init(uri: str) -> None:
    global _PROC_CLIENT
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    _prepare_tracking(uri)
    _PROC_CLIENT = MlflowClient(tracking_uri=uri)


def _proc_fetch(batch: list[tuple[str, str]]) -> tuple[list, list]:
    out: list = []
    errors: list = []
    for run_id, key in batch:
        rows, err = _fetch_safe(_PROC_CLIENT, run_id, key)  # type: ignore[arg-type]
        out.extend(rows)
        if err:
            errors.append(err)
    return out, errors


def _use_processes(uri: str, n_jobs: int, executor: str) -> bool:
    if executor != "auto":
        return executor == "process"
    remote = uri.split(":", 1)[0].lower() in ("http", "https", "databricks", "uc")
    return not remote and n_jobs >= PROCESS_MIN_JOBS


def _fetch_all(client, uri, jobs, workers, executor, verbose) -> tuple[list, dict[str, str]]:
    """Metric history rows for every (run_id, key) job, plus {run_id: first error}."""
    history: list = []
    failed: dict[str, str] = {}
    workers = max(1, workers)
    if _use_processes(uri, len(jobs), executor):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        size = max(1, min(500, len(jobs) // (workers * 4) or 1))
        batches = [jobs[i:i + size] for i in range(0, len(jobs), size)]
        # spawn, not fork: never share the parent's SQLAlchemy connections.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=_proc_init, initargs=(uri,)) as pool:
            for i, (rows, errors) in enumerate(pool.map(_proc_fetch, batches)):
                history.extend(rows)
                for rid, msg in errors:
                    failed.setdefault(rid, msg)
                if verbose:
                    print(f"  history batch {i + 1}/{len(batches)}", file=sys.stderr)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, (rows, err) in enumerate(pool.map(lambda j: _fetch_safe(client, *j), jobs)):
                history.extend(rows)
                if err:
                    failed.setdefault(*err)
                if verbose and (i + 1) % 1000 == 0:
                    print(f"  history {i + 1}/{len(jobs)}", file=sys.stderr)
    if failed:  # a partial history would look complete to the digest: drop it
        history = [h for h in history if h[0] not in failed]
    return history, failed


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


def _write_issues(con, issues: list, prev: list, scope: list[str] | None) -> None:
    """Replace the recorded issues for the synced scope, keeping when each was first seen."""
    first = {(k, e, r): f for k, e, r, f in prev}
    if scope is None:
        con.execute("DELETE FROM sync_issues")
    else:
        ids = sorted(set(scope) | {i[1] for i in issues if i[1] is not None})
        if ids:
            con.execute("DELETE FROM sync_issues WHERE experiment_id IN ?", [ids])
    now = pd.Timestamp.now().floor("s")
    rows = [(k, e, r, msg, first.get((k, e, r), now), now) for k, e, r, msg in dict.fromkeys(issues)]
    df = pd.DataFrame(rows, columns=ISSUE_COLS + ["first_seen", "last_seen"])
    for c in ("first_seen", "last_seen"):
        df[c] = pd.to_datetime(df[c])
    _insert_df(con, "sync_issues", df.astype({c: object for c in ISSUE_COLS}))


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
    root = _prepare_tracking(uri)
    with _read_view(uri, root) as read_uri:
        return _sync(uri, read_uri, root, db_path, full, workers, experiments, verbose, executor, t0)


def _sync(uri, read_uri, root, db_path, full, workers, experiments, verbose, executor, t0) -> SyncReport:
    path = Path(db_path) if db_path else config.duckdb_path()
    rep = SyncReport(tracking_uri=uri, db_path=str(path), full=full)
    client = MlflowClient(tracking_uri=read_uri)

    def lap(name: str, since: float) -> float:
        now = time.perf_counter()
        rep.timings[name] = rep.timings.get(name, 0.0) + now - since
        return now

    t = time.perf_counter()
    all_exps = _all_experiments(client, root, rep.issues)
    labels = display_names([(e.experiment_id, e.name) for e in all_exps])
    exps = _select(all_exps, experiments)
    exp_ids = [e.experiment_id for e in exps]
    rep.experiments = len(exps)
    listed: dict[str, list] = {}
    for e in exps:
        runs = _list_runs(client, e.experiment_id, root, rep.issues)
        if runs is not None:
            listed[e.experiment_id] = runs
    rep.runs_seen = sum(len(v) for v in listed.values())
    # Experiments MLflow could not read at all: keep what the mirror has for them.
    unreadable = sorted({i[1] for i in rep.issues if i[0] == "experiment"})
    t = lap("list", t)

    con = connect(path)
    keep = {r[0] for r in con.execute("SELECT run_id FROM runs WHERE experiment_id IN ?",
                                      [unreadable]).fetchall()} if unreadable else set()
    prev_issues = con.execute("SELECT kind, experiment_id, run_id, first_seen FROM sync_issues").fetchall()
    retry_history = {r[2] for r in prev_issues if r[0] == "history"}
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

    upsert, need_history, seen = [], [], set(keep)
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
                old_meta[rid][1] != run.info.status or rid in retry_history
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
    history, failed = _fetch_all(client, read_uri, jobs, workers, executor, verbose) if jobs else ([], {})
    for r in need_history:
        if r.info.run_id in failed:
            rep.issues.append(("history", r.info.experiment_id, r.info.run_id,
                               _diagnose(root, r.info.experiment_id, r.info.run_id) + failed[r.info.run_id]))
    rep.metric_points = len(history)
    t = lap("history", t)

    # Build frames.
    runs_df = pd.DataFrame([_run_rows(r, labels.get(r.info.experiment_id, r.info.experiment_id))
                            for r in upsert],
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
            con.register("_keep", pd.DataFrame({"run_id": sorted(keep)}, dtype=object))
            for tbl in RUN_TABLES:
                con.execute(f"DELETE FROM {tbl} WHERE run_id NOT IN (SELECT run_id FROM _keep)")
            con.unregister("_keep")
            con.execute("DELETE FROM sync_state WHERE experiment_id NOT IN ?", [unreadable or [""]])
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
        # Names shown to agents: `name [short id]` when several experiments share a name. Rewritten
        # for every sync so renames and newly ambiguous names reach runs whose rows did not change.
        con.execute("DELETE FROM experiments")
        _insert_df(con, "experiments", pd.DataFrame(
            [(e.experiment_id, e.name, labels[e.experiment_id]) for e in all_exps],
            columns=["experiment_id", "name", "display_name"], dtype=object))
        con.execute("UPDATE runs SET experiment_name = e.display_name FROM experiments e "
                    "WHERE runs.experiment_id = e.experiment_id "
                    "AND runs.experiment_name IS DISTINCT FROM e.display_name")
        _write_issues(con, rep.issues, prev_issues, None if not experiments else exp_ids)
        # Experiments no longer present (deleted) lose their sync_state when syncing everything.
        if not experiments:
            alive = exp_ids + unreadable
            if alive:
                con.execute("DELETE FROM sync_state WHERE experiment_id NOT IN ?", [alive])
            else:
                con.execute("DELETE FROM sync_state")
        for eid in listed:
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
