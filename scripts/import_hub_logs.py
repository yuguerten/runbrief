"""Import real training logs from public Hugging Face Hub repos into MLflow.

    export MAR_DATASETS=~/fun/mlflow-agent-retrieval/data/datasets D=$MAR_DATASETS
    uv run --with huggingface_hub python scripts/import_hub_logs.py fetch          # network, cached
    MLFLOW_TRACKING_URI=sqlite:///$D/hf_hub_logs/mlflow.db \\
      uv run python scripts/import_hub_logs.py import --reset                     # offline, from the cache

`fetch` lists candidate repos per experiment (anonymous `huggingface_hub`), then downloads only
TensorBoard event files / trainer_state.json / README.md (never weights) into
`data/datasets/_downloads/hf_hub/`. `import` parses the cache, writes one MLflow run per repo, and
writes `ground_truth.parquet` + `ground_truth_metrics.parquet` next to mlflow.db.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlflow_agent_retrieval import config  # noqa: E402
from mlflow_agent_retrieval.datasets import hub_logs as H  # noqa: E402

# Datasets live in the main checkout's data dir (shared, not in git), not in a worktree's.
DATASETS = Path(os.environ.get("MAR_DATASETS", config.DATA / "datasets"))
DOWNLOADS = DATASETS / "_downloads" / "hf_hub"
OUT = DATASETS / "hf_hub_logs"


def _specs(names):
    if not names:
        return list(H.EXPERIMENTS)
    return [s for s in H.EXPERIMENTS if s.name in names or s.name.split("/", 1)[1] in names]


def cmd_fetch(a) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=False)  # anonymous, never use a stored token
    root = Path(a.downloads)
    budget = H.Budget(int(a.max_gb * 2**30), H._dir_bytes(root / "repos"))
    for spec in _specs(a.experiments):
        listing = H.fetch_listing(api, spec, root)
        got = skipped = 0
        t0 = time.time()
        for repo in listing:
            if got >= spec.n:
                break
            try:
                man = H.fetch_repo(api, repo, root, budget)
            except Exception as e:  # noqa: BLE001 - one bad repo must not stop the crawl
                print(f"  ! {repo['id']}: {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
                skipped += 1
                time.sleep(2)
                continue
            if man is None:
                print("download budget exhausted", file=sys.stderr)
                return
            if man["skipped"]:
                skipped += 1
            else:
                got += 1
        print(f"{spec.name}: {got} repos ({skipped} skipped) from {len(listing)} candidates "
              f"in {time.time() - t0:.0f}s; total {budget.used / 2**20:.0f} MiB", flush=True)


def cmd_import(a) -> None:
    import pandas as pd
    from mlflow.tracking import MlflowClient

    from mlflow_agent_retrieval.ingest.writer import reset_store

    uri = config.tracking_uri()
    root = Path(a.downloads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("tracking uri:", uri)
    if a.reset:
        reset_store(uri, out / "ground_truth.parquet")
    client = MlflowClient(uri)
    gt_rows, gt_metrics = [], []
    t0 = time.time()
    for spec in _specs(a.experiments):
        cache = root / "listings" / (spec.name.replace("/", "__") + ".json")
        if not cache.exists():
            print(f"{spec.name}: no listing cached, run fetch first", file=sys.stderr)
            continue
        exp_id = H.ensure_experiment(client, spec.name, {"source": "huggingface_hub", "hf.task": spec.task})
        n = 0
        for repo in json.loads(cache.read_text()):
            if n >= spec.n:
                break
            mp = H._repo_dir(root, repo["id"]) / "_manifest.json"
            if not mp.exists():
                continue
            man = json.loads(mp.read_text())
            if man["skipped"]:
                continue
            ev, ts, readme = H.load_repo(root, man)
            repo = dict(man["repo"], event_files=man["event_files"])
            rec = H.build_run(spec, repo, ev, ts, readme)
            rid = H.write_run(client, exp_id, rec)
            row, per_metric = H.ground_truth(rec, spec)
            row["run_id"] = rid
            for m in per_metric:
                m["run_id"] = rid
            gt_rows.append(row)
            gt_metrics += per_metric
            n += 1
        print(f"{spec.name}: {n} runs ({time.time() - t0:.0f}s)", flush=True)
    gt = pd.DataFrame(gt_rows)
    gt.to_parquet(out / "ground_truth.parquet", index=False)
    pd.DataFrame(gt_metrics).to_parquet(out / "ground_truth_metrics.parquet", index=False)
    print(f"{len(gt)} runs, {len(gt_metrics)} (run, metric) series in {time.time() - t0:.0f}s")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "import"])
    ap.add_argument("--experiments", nargs="*", help="subset of experiment names (default: all)")
    ap.add_argument("--downloads", default=str(DOWNLOADS))
    ap.add_argument("--out", default=str(OUT), help="dataset dir for ground truth (default: %(default)s)")
    ap.add_argument("--max-gb", type=float, default=1.2, help="download budget for this source")
    ap.add_argument("--reset", action="store_true", help="wipe the target mlflow.db and ground truth first")
    a = ap.parse_args(argv)
    cmd_fetch(a) if a.cmd == "fetch" else cmd_import(a)


if __name__ == "__main__":
    main()
