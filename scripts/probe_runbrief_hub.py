"""Run the unchanged runbrief pipeline (sync -> digest -> every server tool) on one dataset dir
and print what each tool returns, with timings and token counts. Used to write docs/datasets/*.md.

    uv run python scripts/probe_runbrief_hub.py ~/fun/mlflow-agent-retrieval/data/datasets/hf_hub_logs > probe.txt

Sets MLFLOW_TRACKING_URI / MAR_DUCKDB to <dir>/mlflow.db and <dir>/mirror.duckdb (absolute).
Per experiment it calls overview, leaderboard (default metric and the dataset's real primary metric,
read from ground_truth.parquet only to pick the argument), what_matters, compare, run, curve and failures.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir")
    ap.add_argument("--experiments", type=int, default=99, help="probe at most N experiments")
    ap.add_argument("--skip-sync", action="store_true")
    a = ap.parse_args(argv)
    d = Path(a.dataset_dir).expanduser().resolve()
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{d / 'mlflow.db'}"
    os.environ["MAR_DUCKDB"] = str(d / "mirror.duckdb")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

    import duckdb
    import pandas as pd

    from runbrief import sync
    from runbrief.digest import run_digest
    from runbrief.server import api as T
    from runbrief.server.format import n_tokens

    if not a.skip_sync:
        t0 = time.time()
        sync.main(["--full", "--workers", "2", "--executor", "thread"])
        print(f"## sync: {time.time() - t0:.1f}s")
        t0 = time.time()
        con = duckdb.connect(os.environ["MAR_DUCKDB"])
        try:
            run_digest(con)
            print(f"## digest: {time.time() - t0:.1f}s")
        except Exception:
            print("## digest CRASHED:\n" + traceback.format_exc())
        finally:
            con.close()

    con = duckdb.connect(os.environ["MAR_DUCKDB"], read_only=True)
    q = lambda s: con.execute(s).fetchall()  # noqa: E731
    print("## mirror counts:", {t: q(f"select count(*) from {t}")[0][0] for t in
                                ("runs", "params", "metric_history", "metrics_latest")})
    for t in ("run_features", "run_tags_derived", "run_failures", "run_cards"):
        try:
            print(f"   {t}: {q(f'select count(*) from {t}')[0][0]}")
        except Exception as e:  # noqa: BLE001
            print(f"   {t}: missing ({type(e).__name__})")
    try:
        print("## derived tags:", q("select tag, count(*) from run_tags_derived group by 1 order by 2 desc"))
        print("## failures:", q("select failure_class, count(*) from run_failures group by 1"))
        print("## card tokens: ", q("select min(n_tokens), median(n_tokens), max(n_tokens) from run_cards"))
    except Exception as e:  # noqa: BLE001
        print("## derived tables unreadable:", e)
    exps = [r[0] for r in q("select experiment_name from runs group by 1 order by 1")]
    gt_path = d / "ground_truth.parquet"
    gt = pd.read_parquet(gt_path) if gt_path.exists() else pd.DataFrame()
    con.close()

    def call(label, fn, *args, **kw):
        t0 = time.time()
        try:
            out = fn(*args, **kw)
        except Exception:
            out = "EXCEPTION\n" + traceback.format_exc(limit=3)
        print(f"\n### {label}  [{time.time() - t0:.2f}s, {n_tokens(out)} tok]\n{out}")
        return out

    call("list_experiments()", T.list_experiments)
    for exp in exps[: a.experiments]:
        print(f"\n\n========== {exp}")
        call(f"overview({exp!r})", T.overview, exp)
        call(f"leaderboard({exp!r})", T.leaderboard, exp, k=5)
        prim = None
        if not gt.empty:
            p = gt[gt.experiment_name == exp].primary_metric.dropna()
            prim = p.mode().iat[0] if len(p) else None
        if prim:
            call(f"leaderboard({exp!r}, metric={prim!r})", T.leaderboard, exp, metric=prim, k=5)
            call(f"what_matters({exp!r}, metric={prim!r})", T.what_matters, exp, metric=prim)
        else:
            call(f"what_matters({exp!r})", T.what_matters, exp)
        con = duckdb.connect(os.environ["MAR_DUCKDB"], read_only=True)
        aliases = [r[0] for r in con.execute(
            "select a.alias from run_aliases a join runs r using (run_id) where r.experiment_name = ? "
            "order by length(a.alias), a.alias limit 3", [exp]).fetchall()]
        con.close()
        if len(aliases) >= 2:
            call(f"compare({aliases[:2]})", T.compare, aliases[:2])
        if aliases:
            call(f"run({aliases[0]!r})", T.run, aliases[0])
            call(f"curve({aliases[0]!r})", T.curve, aliases[0])
            if prim:
                call(f"curve({aliases[0]!r}, metric={prim!r})", T.curve, aliases[0], metric=prim)
        call(f"failures({exp!r})", T.failures, exp)
    call("failures()", T.failures)
    call("search_notes('nan')", T.search_notes, "nan")


if __name__ == "__main__":
    sys.exit(main())
