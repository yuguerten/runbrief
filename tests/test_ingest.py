"""Tests for the LCBench importer on a tiny synthetic fixture and a temporary sqlite MLflow store."""
from __future__ import annotations

import json
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from mlflow_agent_retrieval.ingest import import_lcbench
from mlflow_agent_retrieval.ingest.lcbench import load, resolve_datasets
from mlflow_agent_retrieval.ingest.plan import plan_dataset

N_CFG, N_EP = 60, 14
DATASETS = ["toy_a", "toy_b"]
METRICS = ["time", "loss", "train_accuracy", "val_accuracy", "train_cross_entropy", "val_cross_entropy",
           "train_balanced_accuracy", "val_balanced_accuracy", "test_accuracy", "test_cross_entropy",
           "test_balanced_accuracy", "lr"]


def make_fixture(d):
    rng = np.random.default_rng(0)
    cfg_rows, cur_rows = [], []
    for ds in DATASETS:
        for cid in range(N_CFG):
            lr = 10 ** rng.uniform(-4, -1)
            cfg_rows.append({
                "dataset": ds, "config_id": cid,
                "param.batch_size": int(rng.integers(16, 512)), "param.imputation_strategy": "mean",
                "param.learning_rate_scheduler": "cosine_annealing", "param.loss": "cross_entropy_weighted",
                "param.network": "shapedmlpnet", "param.max_dropout": rng.uniform(0, 1),
                "param.normalization_strategy": "standardize", "param.optimizer": "sgd",
                "param.cosine_annealing_T_max": 50, "param.cosine_annealing_eta_min": 1e-8,
                "param.activation": "relu", "param.max_units": int(rng.integers(64, 1024)),
                "param.mlp_shape": "funnel", "param.num_layers": int(rng.integers(1, 5)),
                "param.learning_rate": lr, "param.momentum": rng.uniform(0.1, 0.99),
                "param.weight_decay": 10 ** rng.uniform(-5, -1),
                "result.final_val_accuracy": 80.0, "result.classes": 3,
            })
            for e in range(N_EP):
                acc = 33 + 50 * (1 - np.exp(-e / 4)) + rng.normal(0, 1)
                ce = 1.1 * np.exp(-e / 5) + 0.2
                row = {"dataset": ds, "config_id": cid, "epoch": e, "time": 2.0 * e + 1e-4,
                       "loss": ce, "train_accuracy": acc + 2, "val_accuracy": acc, "train_cross_entropy": ce,
                       "val_cross_entropy": ce + 0.05, "train_balanced_accuracy": acc / 100,
                       "val_balanced_accuracy": acc / 100, "test_accuracy": acc - 1,
                       "test_cross_entropy": ce + 0.1, "test_balanced_accuracy": acc / 100,
                       "lr": 0.0 if e == 0 else lr}
                if ds == "toy_a" and cid == 7 and e >= 9:
                    row["loss"] = float("inf")   # a "real" LCBench divergence
                cur_rows.append(row)
    cp, kp = d / "configs.parquet", d / "curves.parquet"
    pd.DataFrame(cfg_rows).to_parquet(cp, index=False)
    cur = pd.DataFrame(cur_rows)
    cur["dataset"] = cur["dataset"].astype("category")
    cur["epoch"] = cur["epoch"].astype("int16")
    cur.to_parquet(kp, index=False)
    return cp, kp


@pytest.fixture(scope="module")
def fixture_files(tmp_path_factory):
    return make_fixture(tmp_path_factory.mktemp("lcb"))


@pytest.fixture(scope="module")
def imported(fixture_files, tmp_path_factory):
    d = tmp_path_factory.mktemp("mlf")
    uri = f"sqlite:///{d / 'mlflow.db'}"
    gt = d / "gt" / "injections.parquet"
    res = import_lcbench(*fixture_files, uri, gt, datasets=DATASETS, runs_per_dataset=40, seed=3,
                         failure_rate=0.3, reset=True, log=lambda *a: None)
    return res, MlflowClient(uri), pd.read_parquet(gt)


def test_resolve_datasets():
    avail = ["a", "adult", "car", "z"]
    assert resolve_datasets(None, avail) == ["adult", "car"]
    assert resolve_datasets(["3"], avail) == ["adult", "car", "a"]
    assert resolve_datasets(["z,a"], avail) == ["z", "a"]
    with pytest.raises(ValueError):
        resolve_datasets(["nope"], avail)


def test_plan_deterministic(fixture_files):
    data = load(*fixture_files, DATASETS)
    a = plan_dataset(data["toy_a"], 40, 1, 0.3)
    b = plan_dataset(data["toy_a"], 40, 1, 0.3)
    c = plan_dataset(data["toy_a"], 40, 2, 0.3)
    key = lambda ps: [(p.config_id, p.status, p.parent, p.note, p.start_ms, p.end_ms, p.error_message) for p in ps]
    assert key(a) == key(b)
    assert key(a) != key(c)


def test_plan_properties(fixture_files):
    data = load(*fixture_files, DATASETS)
    plans = plan_dataset(data["toy_a"], 40, 1, 0.3)
    assert any(p.config_id == 7 and p.real_divergence_epoch == 9 and p.injection is None for p in plans)
    for i, p in enumerate(plans):
        if p.batch == 0:
            assert p.parent is None
        if p.parent is not None:
            assert plans[p.parent].batch < p.batch
            assert plans[p.parent].start_ms < p.start_ms
        if p.end_ms is not None:
            assert p.end_ms >= (p.epoch_ts[-1] if p.epoch_ts else p.start_ms)
        inj = p.injection
        if inj is None:
            continue
        n_logged = len(p.curve["loss"])
        assert n_logged == inj.last_epoch + 1
        if inj.kind == "oom":
            assert inj.epoch <= 2 and p.status == "FAILED"
        if inj.kind == "nan_divergence":
            assert np.isnan(p.curve["loss"][inj.epoch:]).all()
            assert np.isfinite(p.curve["loss"][:inj.epoch]).all()
            assert np.allclose(p.curve["val_balanced_accuracy"][inj.epoch:], 1 / 3)
        if inj.kind == "stalled":
            assert p.status == "RUNNING" and p.end_ms is None
        if inj.kind == "time_limit":
            assert p.status == "KILLED" and "DUE TO TIME LIMIT" in inj.error_message
    with_parent = sum(p.parent is not None for p in plans) / len(plans)
    assert 0.45 <= with_parent <= 0.9


def test_import_mlflow(imported):
    res, client, gt = imported
    exps = {e.name: e for e in client.search_experiments()}
    assert {"lcbench/toy_a", "lcbench/toy_b"} <= set(exps)
    runs = client.search_runs([exps["lcbench/toy_a"].experiment_id], max_results=1000, run_view_type=3)
    assert len(runs) == 40
    by_id = {r.info.run_id: r for r in runs}
    statuses = {r.info.status for r in runs}
    assert "FINISHED" in statuses and statuses <= {"FINISHED", "FAILED", "KILLED", "RUNNING"}
    for r in runs:
        assert r.info.run_name == f"cfg-{r.data.tags['source.config_id']}"
        assert r.data.tags["source.dataset"] == "toy_a"
        assert r.data.params["optimizer"] == "sgd" and len(r.data.params) == 17
        parent = r.data.tags.get("lineage.parent")
        if parent:
            assert parent in by_id and by_id[parent].info.start_time < r.info.start_time
        if r.info.status == "RUNNING":
            assert r.info.end_time is None
        if r.info.status in ("FAILED", "KILLED"):
            assert r.data.tags.get("error.type") and r.data.tags.get("error.message")
    fin = next(r for r in runs if r.info.status == "FINISHED")
    hist = client.get_metric_history(fin.info.run_id, "val_accuracy")
    assert [m.step for m in sorted(hist, key=lambda m: m.step)] == list(range(N_EP))
    assert all(fin.info.start_time < m.timestamp <= fin.info.end_time for m in hist)
    assert "train/loss" not in fin.data.metrics and "loss" in fin.data.metrics


def test_ground_truth(imported):
    res, client, gt = imported
    assert list(gt.columns) == ["run_id", "experiment_name", "dataset", "config_id", "kind", "epoch", "details"]
    assert set(gt["kind"]) - {"real_divergence"} <= {"oom", "nan_divergence", "time_limit", "stalled", "crash"}
    rd = gt[gt["kind"] == "real_divergence"]
    assert len(rd) == 1 and rd.iloc[0]["config_id"] == 7 and rd.iloc[0]["epoch"] == 9
    run = client.get_run(rd.iloc[0]["run_id"])
    assert run.info.status == "FINISHED"
    assert client.get_metric_history(run.info.run_id, "loss")[-1].value > 1e300  # MLflow stores +inf as max float
    injected = gt[gt["kind"] != "real_divergence"]
    assert 0.15 * 79 <= len(injected) <= 0.45 * 79
    expected_status = {"oom": "FAILED", "nan_divergence": "FAILED", "time_limit": "KILLED",
                       "stalled": "RUNNING", "crash": "FAILED"}
    for row in injected.itertuples():
        r = client.get_run(row.run_id)
        assert r.info.status == expected_status[row.kind]
        assert json.loads(row.details)["status"] == r.info.status
        hist = client.get_metric_history(row.run_id, "val_accuracy")
        n = len(hist)
        if row.kind != "nan_divergence":
            assert n == row.epoch
    assert res["status"]["RUNNING"] == (injected["kind"] == "stalled").sum()


def test_existing_experiment_requires_reset(fixture_files, imported, tmp_path):
    res, client, gt = imported
    uri = client.tracking_uri if hasattr(client, "tracking_uri") else client._tracking_client.tracking_uri
    with pytest.raises(RuntimeError, match="--reset"):
        import_lcbench(*fixture_files, uri, tmp_path / "gt.parquet", datasets=["toy_a"], runs_per_dataset=5,
                       log=lambda *a: None)


def test_oom_bias_toward_big_models():
    from mlflow_agent_retrieval.ingest.failures import choose_victims
    rng = np.random.default_rng(0)
    n = 2000
    cfg = pd.DataFrame({"batch_size": rng.integers(16, 512, n), "max_units": rng.integers(64, 1024, n),
                        "learning_rate": 10 ** rng.uniform(-4, -1, n), "momentum": rng.uniform(0.1, 0.99, n)})
    v = choose_victims(cfg, list(range(n)), 0.2, np.random.default_rng(1))
    size = (cfg.batch_size * cfg.max_units).rank(pct=True)
    lr = cfg.learning_rate.rank(pct=True)
    oom = [c for c, k in v.items() if k == "oom"]
    nan = [c for c, k in v.items() if k == "nan_divergence"]
    assert size[oom].mean() > 0.75 and lr[nan].mean() > 0.7
