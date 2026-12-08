"""Domain datasets (timeseries, vlm_sim) in --small mode against a temporary sqlite tracking store."""
from __future__ import annotations

import importlib.util
import math
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import duckdb
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from mlflow_agent_retrieval.datasets import timeseries as ts
from mlflow_agent_retrieval.datasets import vlm_sim

HAS_SM = importlib.util.find_spec("statsmodels") is not None
HAS_LGB = importlib.util.find_spec("lightgbm") is not None


def _runs(client: MlflowClient, exp_name: str):
    exp = client.get_experiment_by_name(exp_name)
    return client.search_runs([exp.experiment_id], max_results=5000)


# ----------------------------------------------------------------------------- vlm_sim


@pytest.fixture(scope="module")
def vlm(tmp_path_factory):
    d = tmp_path_factory.mktemp("vlm")
    stats = vlm_sim.generate(d, small=True)
    return d, stats, MlflowClient(f"sqlite:///{d / 'mlflow.db'}")


def test_vlm_experiments_are_marked_simulated(vlm):
    _, _, c = vlm
    for name in (vlm_sim.EXP_PT, vlm_sim.EXP_SFT, vlm_sim.EXP_LORA):
        assert c.get_experiment_by_name(name).tags["dataset.simulated"] == "true"
    assert c.get_experiment_by_name(vlm_sim.EXP_LORA).tags["runbrief.primary_metric"] == "eval/mmmu_acc"
    assert "runbrief.primary_metric" not in c.get_experiment_by_name(vlm_sim.EXP_SFT).tags


def test_vlm_statuses_and_failure_conventions(vlm):
    _, stats, c = vlm
    runs = _runs(c, vlm_sim.EXP_SFT)
    by_status = {s: [r for r in runs if r.info.status == s] for s in ("FINISHED", "FAILED", "KILLED", "RUNNING")}
    assert all(by_status.values()), {k: len(v) for k, v in by_status.items()}
    msgs = [r.data.tags.get("error.message", "") for r in by_status["FAILED"]]
    assert any("CUDA out of memory" in m for m in msgs)
    div = [r for r in by_status["FAILED"] if r.data.tags.get("error.type") == "FloatingPointError"]
    assert len(div) == 1
    hist = c.get_metric_history(div[0].info.run_id, "train/loss")
    assert math.isnan(hist[-1].value) and all(math.isfinite(m.value) for m in hist[:10])
    assert all(r.data.tags.get("slurm.job_state") == "PREEMPTED" for r in by_status["KILLED"])
    zombie = by_status["RUNNING"][0]
    assert zombie.info.end_time is None
    assert stats["runs"] == len(_runs(c, vlm_sim.EXP_PT)) + len(runs) + len(_runs(c, vlm_sim.EXP_LORA))


def test_vlm_resumed_runs_continue_the_global_step(vlm):
    _, _, c = vlm
    runs = {r.info.run_id: r for r in _runs(c, vlm_sim.EXP_SFT)}
    resumed = [r for r in runs.values() if "resumed_from" in r.data.tags]
    assert resumed
    for r in resumed:
        prev = runs[r.data.tags["resumed_from"]]
        assert prev.info.status == "KILLED"
        first = min(m.step for m in c.get_metric_history(r.info.run_id, "train/loss"))
        last_prev = max(m.step for m in c.get_metric_history(prev.info.run_id, "train/loss"))
        assert 0 < first <= last_prev + 10
        assert r.info.start_time > prev.info.end_time


def test_vlm_step_metrics_and_lr_schedule(vlm):
    _, _, c = vlm
    r = next(r for r in _runs(c, vlm_sim.EXP_LORA) if r.info.status == "FINISHED")
    lr = sorted(c.get_metric_history(r.info.run_id, "train/lr"), key=lambda m: m.step)
    vals = np.array([m.value for m in lr])
    peak = float(r.data.params["learning_rate"])
    assert vals.max() == pytest.approx(peak, rel=1e-6) and vals[-1] < 0.01 * peak  # warmup + cosine to ~0
    assert np.all(np.diff([m.timestamp for m in lr]) > 0)
    keys = set(r.data.metrics)
    assert {"eval/mmmu_acc", "eval/pope_f1", "eval/loss", "system/gpu_0_memory_usage_percentage"} <= keys


def test_vlm_ground_truth(vlm):
    d, _, _ = vlm
    gt = pd.read_parquet(d / "ground_truth.parquet")
    assert set(gt["kind"]) >= {"run", "experiment", "structure"}
    causes = set(gt.loc[gt["kind"] == "run", "cause"])
    assert {"oom", "diverged", "preempted", "zombie"} <= causes
    assert len(gt[gt["kind"] == "experiment"]) == 3


def test_vlm_current_pipeline_runs(vlm, tmp_path):
    """Sync + digest of today's runbrief must at least not crash on the dataset."""
    from mlflow_agent_retrieval.digest.core import run_digest
    from mlflow_agent_retrieval.sync import sync
    d, _, _ = vlm
    db = tmp_path / "mirror.duckdb"
    sync(tracking_uri=f"sqlite:///{d / 'mlflow.db'}", db_path=db, full=True, workers=2, executor="thread")
    con = duckdb.connect(str(db))
    try:
        stats = run_digest(con)
    finally:
        con.close()
    assert stats["runs"] >= 10


# ----------------------------------------------------------------------------- timeseries


@pytest.fixture(scope="module")
def tsd(tmp_path_factory):
    d = tmp_path_factory.mktemp("ts")
    res = ts.generate(d, small=True, source="synthetic", workers=1)
    return d, res, MlflowClient(f"sqlite:///{d / 'mlflow.db'}")


def test_forecast_metrics_basic():
    y = [np.full(ts.H, 10.0)]
    f = [np.full(ts.H, 11.0)]
    tr = [np.arange(240.0)]  # seasonal-naive in-sample MAE = 24
    m, by_h = ts.forecast_metrics(y, f, tr)
    assert m["mape_h1"] == pytest.approx(10.0) and m["mae_h48"] == pytest.approx(1.0)
    assert m["mase"] == pytest.approx(1.0 / 24) and m["smape"] == pytest.approx(200 / 21)
    assert len(by_h) == ts.H


def test_ts_backtest_is_nested_with_fold_means(tsd):
    _, _, c = tsd
    runs = _runs(c, ts.EXP_BACKTEST)
    parents = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
    children = [r for r in runs if "mlflow.parentRunId" in r.data.tags]
    assert parents and children
    p = next(r for r in parents if r.info.run_name == "snaive-24")
    kids = [r for r in children if r.data.tags["mlflow.parentRunId"] == p.info.run_id]
    assert len(kids) == 2 and {k.info.run_name for k in kids} == {"fold-0", "fold-1"}
    assert p.data.metrics["smape"] == pytest.approx(np.mean([k.data.metrics["smape"] for k in kids]))
    for k in kids:
        assert {"mape_h1", "mape_h24", "mae_h1", "mae_h48", "smape", "mase"} <= set(k.data.metrics)
        steps = [m.step for m in c.get_metric_history(k.info.run_id, "smape_by_horizon")]
        assert sorted(steps) == list(range(1, ts.H + 1))


def test_ts_per_series_runs(tsd):
    _, _, c = tsd
    runs = _runs(c, ts.EXP_PER_SERIES)
    assert len(runs) >= 6 * 2
    assert all("series_id" in r.data.tags for r in runs)
    r = runs[0]
    assert set(r.data.metrics) >= {"smape", "mase"}
    assert all(len(c.get_metric_history(r.info.run_id, k)) == 1 for k in r.data.metrics)


@pytest.mark.skipif(not HAS_SM, reason="statsmodels not installed (use uv run --with statsmodels)")
def test_ts_real_failures(tsd):
    d, _, c = tsd
    runs = {r.info.run_name: r for r in _runs(c, ts.EXP_BACKTEST) if "mlflow.parentRunId" not in r.data.tags}
    ets = runs["ets-a-168-w240"]
    assert ets.info.status == "FAILED" and "error.type" not in ets.data.tags  # status-only convention
    gt = pd.read_parquet(d / "ground_truth.parquet")
    assert gt["cause"].str.contains("two full seasonal cycles").any()
    if HAS_LGB:
        lg = runs["lgbm-stumps"]
        assert lg.info.status == "FAILED" and lg.data.tags["error.type"] == "LightGBMError"


def test_ts_ground_truth_structure(tsd):
    d, _, _ = tsd
    gt = pd.read_parquet(d / "ground_truth.parquet")
    exp = gt[gt["kind"] == "experiment"].set_index("experiment_name")
    assert '"smape"' in exp.loc[ts.EXP_BACKTEST, "details"] and '"min"' in exp.loc[ts.EXP_BACKTEST, "details"]
    assert (gt["kind"] == "structure").sum() >= 2


# ----------------------------------------------------------------------------- reset safety


def test_reset_refuses_foreign_directory(tmp_path):
    from mlflow_agent_retrieval.datasets.domain_common import MANIFEST
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "mlflow.db").write_bytes(b"someone else's store")
    with pytest.raises(PermissionError):
        vlm_sim.generate(foreign, small=True, reset=True)
    with pytest.raises(PermissionError):
        ts.generate(foreign, small=True, source="synthetic", reset=True, workers=1)
    assert (foreign / "mlflow.db").read_bytes() == b"someone else's store"
    # another dataset's manifest is not enough either
    (foreign / MANIFEST).write_text('{"dataset": "timeseries"}')
    with pytest.raises(PermissionError):
        vlm_sim.generate(foreign, small=True, reset=True)
    assert (foreign / "mlflow.db").exists()


def test_reset_accepts_own_directory(vlm):
    # a fresh process, as from the CLI: MLflow caches sqlite engines per URI inside one process
    import subprocess
    import sys
    from pathlib import Path
    d, _, _ = vlm
    script = Path(__file__).resolve().parents[1] / "scripts" / "make_vlm_dataset.py"
    out = subprocess.run([sys.executable, str(script), "--small", "--reset", "--out", str(d)],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "runs=" in out.stdout
