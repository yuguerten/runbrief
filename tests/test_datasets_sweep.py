"""The sklearn/optuna sweep generator, in --small mode against a temporary sqlite tracking store.

One generation (~30-60 s of real CPU training) is shared by every test in this module.
"""
from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import json  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from mlflow.entities import ViewType  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from mlflow_agent_retrieval.datasets.common import FAILURE_KINDS  # noqa: E402
from mlflow_agent_retrieval.datasets.sweep import generate  # noqa: E402

EXPERIMENTS = {"housing/xgb-optuna", "cancer/lgbm-optuna", "cancer/logreg-optuna",
               "housing/sklearn-baselines", "housing/mlp", "digits/mlp"}


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    out = tmp_path_factory.mktemp("sweep")
    manifest = generate(out, seed=0, small=True, jobs=2, log=lambda *_: None)
    client = MlflowClient(f"sqlite:///{out / 'mlflow.db'}")
    runs = []
    for e in client.search_experiments(view_type=ViewType.ACTIVE_ONLY):
        runs += [(e.name, r) for r in client.search_runs([e.experiment_id], max_results=5000)]
    return {"out": out, "manifest": manifest, "client": client, "runs": runs,
            "gt": pd.read_parquet(out / "ground_truth.parquet"),
            "exps": pd.read_parquet(out / "experiments.parquet")}


def test_experiments_and_primary_metrics(ds):
    exps = ds["exps"].set_index("name")
    assert set(exps.index) == EXPERIMENTS
    assert set(exps["direction"]) == {"minimize", "maximize"}
    assert set(exps["task"]) == {"regression", "binary", "multiclass"}
    # every experiment's primary metric was really logged on at least one FINISHED run
    for name, row in exps.iterrows():
        logged = [r for n, r in ds["runs"] if n == name and r.info.status == "FINISHED"
                  and row["primary_metric"] in r.data.metrics]
        assert logged, (name, row["primary_metric"])


def test_ground_truth_matches_mlflow(ds):
    gt = ds["gt"].set_index("run_id")
    non_finished = {r.info.run_id: r.info.status for _, r in ds["runs"] if r.info.status != "FINISHED"}
    assert set(gt.index) == set(non_finished)
    for rid, status in non_finished.items():
        assert gt.at[rid, "status"] == status
        assert gt.at[rid, "run_name"] == ds["client"].get_run(rid).info.run_name
    assert set(gt["failure_kind"]) <= set(FAILURE_KINDS)
    m = json.loads((ds["out"] / "manifest.json").read_text())
    assert m["runs"] == len(ds["runs"])


def test_every_status_and_core_failure_kinds(ds):
    statuses = {r.info.status for _, r in ds["runs"]}
    assert statuses == {"FINISHED", "FAILED", "KILLED", "RUNNING"}
    kinds = set(ds["gt"]["failure_kind"])
    # deterministic in small mode: invalid logreg combos, a forced divergent SGD MLP, two zombies, pruning
    assert {"invalid_params", "divergence", "zombie", "pruned"} <= kinds


def test_failure_conventions_are_real(ds):
    gt = ds["gt"].set_index("run_id")
    c = ds["client"]
    for rid, row in gt.iterrows():
        run = c.get_run(rid)
        tags = run.data.tags
        conv = row["error_convention"]
        if conv == "error_tags":
            assert tags["error.message"] == row["exception_message"]
            assert tags["error.type"] == row["exception_type"]
        elif conv == "traceback_artifact":
            assert "error.type" not in tags
            arts = [a.path for a in c.list_artifacts(rid)]
            assert "traceback.txt" in arts
        elif conv == "failure_reason_tag":
            assert tags["failure_reason"].startswith(row["exception_type"].split(".")[-1])
        if row["failure_kind"] == "pruned":
            assert tags["optuna.pruned"] == "true" and run.info.status == "KILLED"
        if row["failure_kind"] == "zombie":
            assert run.info.status == "RUNNING" and run.info.end_time is None
            assert run.data.metrics, "zombie should have logged a few epochs before dying"


def test_nested_optuna_runs(ds):
    by_id = {r.info.run_id: (n, r) for n, r in ds["runs"]}
    parents = {rid for rid, (_, r) in by_id.items() if r.data.tags.get("optuna.role") == "study_parent"}
    assert len(parents) == 4  # xgb-wide, xgb-refined, lgbm, logreg
    children = [r for _, r in by_id.values() if "mlflow.parentRunId" in r.data.tags]
    assert children and all(r.data.tags["mlflow.parentRunId"] in parents for r in children)
    for r in children:
        assert by_id[r.data.tags["mlflow.parentRunId"]][0] == by_id[r.info.run_id][0]


def test_logging_styles(ds):
    c = ds["client"]
    def first(name, metric):
        return next(r for n, r in ds["runs"]
                    if n == name and r.info.status == "FINISHED" and metric in r.data.metrics)
    xgb = first("housing/xgb-optuna", "validation_1-rmse")
    assert len(c.get_metric_history(xgb.info.run_id, "validation_1-rmse")) > 5
    mlp = first("digits/mlp", "train_loss")
    assert len(c.get_metric_history(mlp.info.run_id, "train_loss")) > 1
    skl = first("housing/sklearn-baselines", "rmse_holdout")
    assert "training_score" in skl.data.metrics and "rmse_holdout" in skl.data.metrics
    assert len(c.get_metric_history(skl.info.run_id, "rmse_holdout")) == 1


def test_default_run_names_notes_and_seed_repeats(ds):
    names = [r.info.run_name for _, r in ds["runs"]]
    assert all(n and "-" in n and not n.startswith("cfg-") for n in names)
    notes = [r.data.tags["mlflow.note.content"] for _, r in ds["runs"] if "mlflow.note.content" in r.data.tags]
    assert len(notes) >= 5
    # seed repeats: same params except random_state
    for exp in ("digits/mlp", "housing/sklearn-baselines"):
        groups = {}
        for n, r in ds["runs"]:
            if n != exp or not r.data.params:
                continue
            key = tuple(sorted((k, v) for k, v in r.data.params.items() if k != "random_state"))
            groups.setdefault(key, set()).add(r.data.params.get("random_state"))
        assert max(len(s) for s in groups.values()) >= 3, exp


def test_deterministic_run_names(tmp_path):
    a = generate(tmp_path / "a", seed=3, small=True, only=["logreg_optuna"], log=lambda *_: None)
    b = generate(tmp_path / "b", seed=3, small=True, only=["logreg_optuna"], log=lambda *_: None)
    ga, gb = (pd.read_parquet(tmp_path / x / "ground_truth.parquet") for x in "ab")
    assert a["status"] == b["status"]
    assert list(ga["run_name"]) == list(gb["run_name"])
    assert list(ga["exception_message"]) == list(gb["exception_message"])


def test_reset_refuses_foreign_directory(tmp_path):
    foreign = tmp_path / "lcbench_root"
    foreign.mkdir()
    (foreign / "mlflow.db").write_text("not ours")
    (foreign / "artifacts").mkdir()
    with pytest.raises(RuntimeError, match="refusing to reset"):
        generate(foreign, small=True, reset=True, log=lambda *_: None)
    (foreign / "manifest.json").write_text(json.dumps({"dataset": "something_else"}))
    with pytest.raises(RuntimeError, match="refusing to reset"):
        generate(foreign, small=True, reset=True, log=lambda *_: None)
    assert (foreign / "mlflow.db").read_text() == "not ours" and (foreign / "artifacts").is_dir()


def test_manifest_names_the_dataset(ds):
    assert json.loads((ds["out"] / "manifest.json").read_text())["dataset"] == "sklearn_optuna"
