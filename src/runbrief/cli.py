"""`runbrief` command: keep a local mirror of an MLflow store up to date and serve it over MCP.

    runbrief serve [--tracking-uri URI]   sync + digest if needed, then serve (stdio MCP)
    runbrief sync  [--tracking-uri URI]   sync + digest now and exit (first build of a large store)
    runbrief where [--tracking-uri URI]   print the tracking URI and the mirror path in use

The mirror is only ever rebuilt on a copy that replaces it when complete, so a running server
never reads a half-written mirror and never waits on a lock. runbrief only reads from MLflow.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ENV_DB = ("RUNBRIEF_DB", "MAR_DUCKDB")   # MAR_DUCKDB: the name used before the CLI existed


def log(msg: str) -> None:
    # stdout is the MCP channel under `serve`: every message goes to stderr
    print(f"runbrief: {msg}", file=sys.stderr, flush=True)


def resolve_uri(uri: str | None) -> str:
    """--tracking-uri, else $MLFLOW_TRACKING_URI, else MLflow's own default. Relative local paths
    are made absolute, because MCP clients start the server from a directory of their choosing."""
    if not uri:
        uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        import mlflow
        uri = mlflow.get_tracking_uri()
    m = re.match(r"^sqlite:///(?!/)(.+)$", uri)
    if m:
        return f"sqlite:///{Path(m.group(1)).resolve()}"
    if "://" not in uri:          # a plain directory such as ./mlruns
        return str(Path(uri).expanduser().resolve())
    return uri


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(base) / "runbrief"


def resolve_db(db: str | None, uri: str) -> Path:
    """--db, else $RUNBRIEF_DB / $MAR_DUCKDB, else one mirror per tracking URI in the user cache."""
    for v in (db, *(os.environ.get(e) for e in ENV_DB)):
        if v:
            return Path(v).expanduser().resolve()
    slug = re.sub(r"[^A-Za-z0-9]+", "-", uri.split("://")[-1]).strip("-")[-40:] or "mlflow"
    return cache_dir() / f"{slug}-{hashlib.sha1(uri.encode()).hexdigest()[:8]}.duckdb"


@contextlib.contextmanager
def build_lock(db: Path):
    """Yield True if this process may rebuild `db`, False if another process already is."""
    db.parent.mkdir(parents=True, exist_ok=True)
    f = open(db.with_name(db.name + ".lock"), "w")
    try:
        try:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:        # Windows: no advisory lock, builds are rare enough
            pass
        except OSError:
            yield False
            return
        yield True
    finally:
        f.close()


def build(db: Path, uri: str, full: bool = False, experiments: list[str] | None = None,
          verbose: bool = False) -> bool:
    """Sync + digest into a copy of `db`, then swap it in. Returns False if another build ran."""
    from runbrief import store
    from runbrief.digest.core import run_digest
    from runbrief.sync import sync

    with build_lock(db) as mine:
        if not mine:
            log("another runbrief process is already updating this mirror; skipping")
            return False
        tmp = db.with_name(db.name + ".building")
        tmp.unlink(missing_ok=True)
        if db.exists() and not full:
            shutil.copy2(db, tmp)          # incremental: start from the current mirror
        t0 = time.perf_counter()
        rep = sync(tracking_uri=uri, db_path=str(tmp), full=full, experiments=experiments, verbose=verbose)
        log(f"sync: {rep.summary()}")
        con = store.connect(tmp)
        try:
            stats = run_digest(con, verbose=verbose)
            con.execute("CHECKPOINT")
        finally:
            con.close()
        log("digest: " + " ".join(f"{k}={v}" for k, v in stats.items()))
        for attempt in range(20):   # Windows refuses to replace a file a reader has open
            try:
                os.replace(tmp, db)
                break
            except PermissionError:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"could not replace {db}: it stays busy")
        log(f"mirror ready in {time.perf_counter() - t0:.1f}s: {db}")
        return True


def build_in_subprocess(db: Path, uri: str) -> int:
    """Run a build in a child process whose stdout is our stderr, so MLflow or digest output can
    never corrupt the MCP stream."""
    cmd = [sys.executable, "-m", "runbrief.cli", "sync", "--tracking-uri", uri, "--db", str(db)]
    return subprocess.run(cmd, stdout=sys.stderr, stderr=sys.stderr).returncode


def refresher(db: Path, uri: str, every_min: float) -> None:
    while True:
        try:
            if build_in_subprocess(db, uri) != 0:
                log("background update failed; serving the previous mirror")
        except Exception as e:  # never take the server down
            log(f"background update failed: {e}")
        if every_min <= 0:
            return
        time.sleep(every_min * 60)


def cmd_serve(a) -> int:
    uri = resolve_uri(a.tracking_uri)
    db = resolve_db(a.db, uri)
    os.environ["MAR_DUCKDB"] = str(db)     # the server reads its mirror path from here
    log(f"MLflow store: {uri}")
    log(f"mirror: {db}")
    if not db.exists():
        if a.no_sync:
            log("no mirror yet and --no-sync given: run `runbrief sync` first")
            return 1
        log("first run: building the mirror before serving (large stores: run `runbrief sync` once "
            "beforehand so the agent does not wait)")
        if build_in_subprocess(db, uri) != 0 or not db.exists():
            log("could not build the mirror; see the messages above")
            return 1
        catch_up = False
    else:
        catch_up = not a.no_sync
    if catch_up or (a.every and not a.no_sync):
        # the agent gets answers from the current mirror at once; the update swaps in when done
        threading.Thread(target=refresher, args=(db, uri, a.every if not a.no_sync else 0),
                         daemon=True).start()
    from runbrief.server.app import main as serve
    serve()
    return 0


def cmd_sync(a) -> int:
    uri = resolve_uri(a.tracking_uri)
    db = resolve_db(a.db, uri)
    log(f"MLflow store: {uri}")
    log(f"mirror: {db}")
    build(db, uri, full=a.full, experiments=a.experiments, verbose=a.verbose)
    return 0


def cmd_where(a) -> int:
    uri = resolve_uri(a.tracking_uri)
    db = resolve_db(a.db, uri)
    print(f"tracking URI: {uri}\nmirror:       {db} ({'exists' if db.exists() else 'not built yet'})")
    return 0


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    ap = argparse.ArgumentParser(prog="runbrief", description="Short, token-capped answers about MLflow runs "
                                 "for coding agents, over MCP. Reads MLflow, never writes to it.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--tracking-uri", help="MLflow tracking URI (default: $MLFLOW_TRACKING_URI, then "
                       "MLflow's default). Examples: http://localhost:5000, sqlite:///mlflow.db, ./mlruns")
        p.add_argument("--db", help="mirror file (default: $RUNBRIEF_DB, else one file per tracking URI "
                       "in ~/.cache/runbrief)")

    p = sub.add_parser("serve", help="serve the MCP tools over stdio, updating the mirror at startup")
    common(p)
    p.add_argument("--no-sync", action="store_true", help="serve the mirror as it is, never update it")
    p.add_argument("--every", type=float, default=0, metavar="MIN",
                   help="also update the mirror every MIN minutes while serving (default: only at startup)")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("sync", help="update the mirror now (sync from MLflow, then digest) and exit")
    common(p)
    p.add_argument("--full", action="store_true", help="rebuild from scratch instead of incrementally")
    p.add_argument("--experiments", nargs="+", metavar="EXP", help="only these experiment ids or name globs")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(fn=cmd_sync)

    p = sub.add_parser("where", help="print the tracking URI and mirror path that would be used")
    common(p)
    p.set_defaults(fn=cmd_where)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
