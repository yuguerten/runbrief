"""Run the current runbrief pipeline (sync -> digest -> every server tool) on one dataset dir.

    uv run python scripts/probe_dataset.py DIR [--call "curve('r3', 'train/loss')" ...] [--query TEXT ...]

DIR holds mlflow.db; the mirror goes to DIR/mirror.duckdb and the transcript to DIR/probe.txt.
Used to write docs/datasets/*.md (what runbrief gets wrong today). Read-only for MLflow.
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--call", action="append", default=[], help="extra tool call, python syntax, e.g. run('r4')")
    ap.add_argument("--query", action="append", default=[], help="search_notes query")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    d = a.dir.resolve()
    if not (d / "mlflow.db").is_file():
        ap.error(f"tracking store not found: {d / 'mlflow.db'}")
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{d / 'mlflow.db'}"
    os.environ["MAR_DUCKDB"] = str(d / "mirror.duckdb")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import duckdb

    from runbrief.digest.core import run_digest
    from runbrief.server import api as T
    from runbrief.server.context import Ctx
    from runbrief.server.format import n_tokens
    from runbrief.sync import sync

    out: list[str] = []

    def emit(s=""):
        print(s)
        out.append(s)

    t = time.perf_counter()
    rep = sync(full=True, workers=a.workers, executor="thread")
    emit(f"# sync: {time.perf_counter() - t:.1f}s  {rep.summary()}")
    con = duckdb.connect(str(d / "mirror.duckdb"))
    t = time.perf_counter()
    try:
        stats = run_digest(con, verbose=True)
        emit(f"# digest: {time.perf_counter() - t:.1f}s  {stats}")
    except Exception as e:  # noqa: BLE001 - we want the crash in the transcript
        emit(f"# digest CRASHED after {time.perf_counter() - t:.1f}s: {type(e).__name__}: {e}")
    finally:
        con.close()
    emit(f"# mirror size: {(d / 'mirror.duckdb').stat().st_size / 1e6:.1f} MB")

    def call(expr: str):
        t0 = time.perf_counter()
        try:
            parsed = ast.parse(expr, mode="eval").body
            if (not isinstance(parsed, ast.Call) or not isinstance(parsed.func, ast.Name)
                    or parsed.func.id not in T.TOOLS or any(k.arg is None for k in parsed.keywords)):
                raise ValueError("expected a Runbrief tool call with literal arguments")
            args = [ast.literal_eval(a) for a in parsed.args]
            kwargs = {k.arg: ast.literal_eval(k.value) for k in parsed.keywords}
            res = T.TOOLS[parsed.func.id](*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            res = f"CRASH {type(e).__name__}: {e}"
        dt = time.perf_counter() - t0
        emit(f"\n>>> {expr}    [{n_tokens(res)} tok, {dt:.2f}s]")
        emit(res)
        return res

    call("list_experiments()")
    with duckdb.connect(str(d / "mirror.duckdb"), read_only=True) as con:
        exps = Ctx(con).experiments
    for e in exps:
        call(f"overview({e!r})")
        lb = call(f"leaderboard({e!r})")
        call(f"what_matters({e!r})")
        call(f"failures({e!r})")
        al = re.findall(r"^\s*(r\d+)\b", lb, flags=re.M)
        if len(al) >= 2:
            call(f"compare({al[:3]!r})")
        if al:
            call(f"run({al[0]!r})")
            call(f"curve({al[0]!r})")
    call("failures()")
    for q in a.query:
        call(f"search_notes({q!r})")
    for c in a.call:
        call(c)
    (d / "probe.txt").write_text("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
