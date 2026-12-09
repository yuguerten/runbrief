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
from dataclasses import replace
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runbrief_dev lives at the repo root
from runbrief import config  # noqa: E402
from runbrief_dev.datasets import hub_logs as H  # noqa: E402

# Datasets live in the main checkout's data dir (shared, not in git), not in a worktree's.
DATASETS = Path(os.environ.get("MAR_DATASETS", config.DATA / "datasets"))
DOWNLOADS = DATASETS / "_downloads" / "hf_hub"
OUT = DATASETS / "hf_hub_logs"


def _specs(names, limit):
    specs = [s for s in H.EXPERIMENTS if not names or s.name in names or s.name.split("/", 1)[1] in names]
    return [replace(s, n=min(s.n, limit)) for s in specs] if limit is not None else specs


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def cmd_fetch(a) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=False)  # anonymous, never use a stored token
    root = Path(a.downloads)
    budget = H.Budget(int(a.max_gb * 2**30), H._dir_bytes(root / "repos"))
    H.fetch_specs(api, _specs(a.experiments, a.limit_per_experiment), root, budget, log=_log)


def cmd_import(a) -> None:
    import pandas as pd
    from mlflow.tracking import MlflowClient

    from runbrief_dev.ingest.writer import reset_store

    uri = config.tracking_uri()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _log(f"tracking uri: {uri}")
    if a.reset:
        reset_store(uri, out / "ground_truth.parquet")
    t0 = time.time()
    rows, per_metric = H.import_from_cache(MlflowClient(uri), _specs(a.experiments, a.limit_per_experiment), Path(a.downloads),
                                           {"source": "huggingface_hub"}, log=_log)
    pd.DataFrame(rows).to_parquet(out / "ground_truth.parquet", index=False)
    pd.DataFrame(per_metric).to_parquet(out / "ground_truth_metrics.parquet", index=False)
    H.write_sources(out / "SOURCES.md", rows)
    _log(f"{len(rows)} runs, {len(per_metric)} (run, metric) series in {time.time() - t0:.0f}s")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "import"])
    ap.add_argument("--experiments", nargs="*", help="subset of experiment names (default: all)")
    ap.add_argument("--limit-per-experiment", type=int, help="cap each experiment for a bounded snapshot")
    ap.add_argument("--downloads", default=str(DOWNLOADS))
    ap.add_argument("--out", default=str(OUT), help="dataset dir for ground truth (default: %(default)s)")
    ap.add_argument("--max-gb", type=float, default=1.2, help="download budget for this source")
    ap.add_argument("--reset", action="store_true", help="wipe the target mlflow.db and ground truth first")
    a = ap.parse_args(argv)
    if a.limit_per_experiment is not None and a.limit_per_experiment < 1:
        ap.error("--limit-per-experiment must be positive")
    cmd_fetch(a) if a.cmd == "fetch" else cmd_import(a)


if __name__ == "__main__":
    main()
