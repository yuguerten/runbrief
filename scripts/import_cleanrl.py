"""Import an Open RL Benchmark slice (CleanRL's public HF repos) into MLflow.

    export MAR_DATASETS=~/fun/mlflow-agent-retrieval/data/datasets D=$MAR_DATASETS
    uv run --with huggingface_hub python scripts/import_cleanrl.py fetch
    MLFLOW_TRACKING_URI=sqlite:///$D/cleanrl/mlflow.db uv run python scripts/import_cleanrl.py import --reset

One experiment per environment (`cleanrl/<env>`), one run per `cleanrl/<Env>-<algo>-seed<N>` repo.
Only TensorBoard event files and README.md are downloaded (never agent weights or videos).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runbrief_dev lives at the repo root
from runbrief import config  # noqa: E402
from runbrief_dev.datasets import cleanrl as C  # noqa: E402
from runbrief_dev.datasets import hub_logs as H  # noqa: E402

DATASETS = Path(os.environ.get("MAR_DATASETS", config.DATA / "datasets"))


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "import"])
    ap.add_argument("--envs", nargs="*", default=list(C.ENVS))
    ap.add_argument("--downloads", default=str(DATASETS / "_downloads" / "cleanrl"))
    ap.add_argument("--out", default=str(DATASETS / "cleanrl"))
    ap.add_argument("--max-gb", type=float, default=0.6)
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args(argv)
    root, specs = Path(a.downloads), C.specs(a.envs)
    if a.cmd == "fetch":
        from huggingface_hub import HfApi

        api = HfApi(token=False)
        C.fetch_all_listings(api, root, a.envs)
        budget = H.Budget(int(a.max_gb * 2**30), H._dir_bytes(root / "repos"))
        H.fetch_specs(api, specs, root, budget, log=_log)
        return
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
    rows, per_metric = H.import_from_cache(MlflowClient(uri), specs, root, {"source": "huggingface_hub/cleanrl"}, log=_log)
    pd.DataFrame(rows).to_parquet(out / "ground_truth.parquet", index=False)
    pd.DataFrame(per_metric).to_parquet(out / "ground_truth_metrics.parquet", index=False)
    H.write_sources(out / "SOURCES.md", rows)
    _log(f"{len(rows)} runs, {len(per_metric)} (run, metric) series in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
