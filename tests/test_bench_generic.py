"""Tests for the dataset-agnostic question generator, the `names` grader and `run.py --dataset`."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import grading as G  # noqa: E402
from bench import questions as Q  # noqa: E402
from bench import questions_generic as QG  # noqa: E402
from bench import run as RUN  # noqa: E402


# ---------------------------------------------------------------- names grader

def test_names_grader_whole_tokens():
    vocab = ["trial-1", "trial-10", "bold-cat-123", "calm-dog-7"]
    g = {"type": "names", "gold": ["trial-1"], "vocab": vocab, "mode": "f1", "threshold": 1.0}
    assert G.grade("trial-1", g)["correct"]
    assert G.grade("The best is `Trial-1`.", g)["correct"]
    assert not G.grade("trial-10", g)["correct"]                 # no match inside a longer name
    assert not G.grade("trial-1 or trial-10", g)["correct"]      # hedging costs precision
    gs = {"type": "names", "gold": ["bold-cat-123", "calm-dog-7"], "vocab": vocab, "mode": "f1", "threshold": 1.0}
    assert G.grade("calm-dog-7: killed; bold-cat-123: ValueError", gs)["correct"]
    r = G.grade("bold-cat-123", gs)
    assert not r["correct"] and 0.6 < r["score"] < 0.7
    assert G.grade("yes, calm-dog-7", {**gs, "mode": "any"})["correct"]


def test_names_grader_prefers_longest_overlapping_run_name():
    names = ["lgbm-lags24", "lgbm-lags24+168-nl63"]
    grader = {"type": "names", "gold": [names[1]], "vocab": names, "mode": "f1", "threshold": 1.0}
    assert G.grade(names[1], grader)["correct"]
    assert G.grade(f"{names[0]}, {names[1]}", grader)["correct"] is False
    assert G.grade("r57", {**grader, "aliases": {"r57": names[1]}})["correct"]


def test_question_preamble_default_and_custom():
    q = Q.Question("q1", "best", "Which?", "fmt", {"type": "exact", "accept": ["x"]}, "x")
    assert "lcbench/" in q.prompt()
    q2 = Q.Question("q1", "best", "Which?", "fmt", {"type": "exact", "accept": ["x"]}, "x", {}, QG.PREAMBLE)
    assert "lcbench" not in q2.prompt() and "Which?" in q2.prompt()


def test_helpers():
    assert QG.direction("val_rmse") == "min" and QG.direction("validation_0-logloss") == "min"
    assert QG.direction("test_accuracy") == "max" and QG.direction("training_r2_score") == "max"
    assert QG.direction("fit_time") is None and QG.direction("value") is None
    run = {"tags": {"error": "Traceback (most recent call last):\n  File x\nValueError: Input contains NaN"},
           "note": None}
    assert QG.error_info(run) == ("ValueError", "Input contains NaN")


# ---------------------------------------------------------------- generator on a tiny MLflow store

@pytest.fixture(scope="module")
def tiny_store(tmp_path_factory):
    from mlflow.tracking import MlflowClient
    d = tmp_path_factory.mktemp("store")
    uri = f"sqlite:///{d / 'mlflow.db'}"
    c = MlflowClient(uri)

    def mk(exp, name, status="FINISHED", metrics=None, params=None, tags=None):
        r = c.create_run(exp, run_name=name, tags=tags or {})
        for k, v in (params or {}).items():
            c.log_param(r.info.run_id, k, v)
        for k, v in (metrics or {}).items():
            c.log_metric(r.info.run_id, k, v)
        c.set_terminated(r.info.run_id, status)
        return r.info.run_id

    reg = c.create_experiment("housing-regression")
    for i in range(10):   # ridge clearly worse than lasso; run 3 is the best
        model = "ridge" if i % 2 else "lasso"
        rmse = (2.0 if model == "ridge" else 1.0) + 0.05 * i - (0.5 if i == 4 else 0)
        mk(reg, f"brave-owl-{i}", metrics={"val_rmse": rmse, "training_score": 0.5 + 0.01 * i},
           params={"model": model, "alpha": str(0.1 * (i + 1))},
           tags={"mlflow.note.content": "trying label smoothing on the target" if i == 2 else "baseline sweep"})
    mk(reg, "sad-fox-1", "FAILED", params={"model": "ridge"},
       tags={"error": "Traceback (most recent call last):\n  File train.py\nValueError: Input contains NaN"})
    mk(reg, "lazy-cow-2", "KILLED")

    opt = c.create_experiment("optuna-study")
    parent = mk(opt, "study-parent", metrics={"best_val_rmse": 0.3})
    for i in range(7):
        pruned = i in (5, 6)
        mk(opt, f"trial-{i}", "KILLED" if pruned else "FINISHED",
           metrics={"val_rmse": 1.0 - 0.1 * i} if not pruned else {"val_rmse": 5.0},
           params={"booster": "gbtree" if i % 2 else "dart"},
           tags={"mlflow.parentRunId": parent, "optuna.state": "PRUNED" if pruned else "COMPLETE"})
    return uri


def test_generate_on_tiny_store(tiny_store):
    world = QG.load_world(tiny_store)
    assert len(world["runs"]) == 12 + 8
    qs = QG.generate(world, seed=0)
    assert len(qs) == 12
    by_cat = {}
    for q in qs:
        by_cat.setdefault(q.category, []).append(q)
        assert q.preamble == QG.PREAMBLE and "ANSWER" in q.prompt()
    for cat in ("best", "topk", "nonfinished", "diagnose", "compare", "count_status", "optuna_best",
                "optuna_pruned", "notes", "param_effect"):
        assert cat in by_cat, cat
    for q in by_cat["best"]:   # explicit metric + direction, gold is a run name
        assert f"`{q.meta['metric']}`" in q.question and "is better" in q.question
    best_reg = [q for q in by_cat["best"] if q.meta["experiment"] == "housing-regression"
                and q.meta["metric"] == "val_rmse"]
    if best_reg:
        assert best_reg[0].gold == "brave-owl-4"
    nf = by_cat["nonfinished"][0]
    assert sorted(nf.grader["gold"]) in (["lazy-cow-2", "sad-fox-1"], ["trial-5", "trial-6"])
    diag = by_cat["diagnose"][0]
    assert diag.gold.startswith("ValueError") and G.grade("ValueError: input contains NaN", diag.grader)["correct"]
    assert by_cat["count_status"][0].grader["value"] == 1 + 0   # FAILED: sad-fox-1 only
    assert by_cat["optuna_pruned"][0].gold == "2"
    ob = by_cat["optuna_best"][0]
    assert ob.gold.startswith("trial-4") and ob.meta["parent"] == "study-parent"
    assert by_cat["notes"][0].gold == "brave-owl-2"
    pe = by_cat["param_effect"][0]
    assert pe.meta["param"] == "model" and pe.grader["gold"] == "lasso"
    # every answerable gold passes its own grader
    for q in qs:
        if q.grader["type"] == "names":
            assert G.grade(", ".join(q.grader["gold"]), q.grader)["correct"], q.id


def test_generate_is_deterministic(tiny_store, tmp_path):
    w = QG.load_world(tiny_store)
    a, b = QG.generate(w, seed=3), QG.generate(w, seed=3)
    assert [(q.question, q.gold) for q in a] == [(q.question, q.gold) for q in b]
    out = tmp_path / "q.json"
    QG.save(a, out)
    back = Q.load(out)
    assert back[0].prompt() == a[0].prompt()


# ---------------------------------------------------------------- dataset switching

def test_dataset_paths(tmp_path):
    lc = RUN.dataset_paths("lcbench", tmp_path)
    assert lc == {"mlflow_db": tmp_path / "mlflow.db", "duckdb": tmp_path / "data" / "mirror.duckdb",
                  "qfile": Q.DEFAULT_OUT}
    so = RUN.dataset_paths("sklearn_optuna", tmp_path)
    assert so["mlflow_db"] == tmp_path / "data" / "datasets" / "sklearn_optuna" / "mlflow.db"
    assert so["duckdb"] == tmp_path / "data" / "datasets" / "sklearn_optuna" / "mirror.duckdb"
    assert so["qfile"] == RUN.ROOT / "bench" / "datasets" / "sklearn_optuna" / "questions.json"


def test_run_main_dataset_switch(tmp_path, monkeypatch, capsys):
    qf = tmp_path / "questions.json"
    qf.write_text(json.dumps([{"id": "g01", "category": "best", "question": "?", "fmt": "", "gold": "x",
                               "grader": {"type": "names", "gold": ["x"], "vocab": ["x"]}}]))
    seen = {}
    real = RUN.dataset_paths

    def fake(name, data_root=None):
        seen["name"] = name
        return {**real(name, tmp_path), "qfile": qf}
    monkeypatch.setattr(RUN, "dataset_paths", fake)
    monkeypatch.setattr(RUN, "RESULTS", tmp_path / "results")
    RUN.main(["--dataset", "tiny", "--dry-run", "--agents", "codex:x", "--tag", "t"])
    out = capsys.readouterr().out
    assert seen["name"] == "tiny" and "2 cells" in out and "g01" in out
    # without --dry-run a missing store is an error, not a silent fallback to LCBench
    with pytest.raises(SystemExit):
        RUN.main(["--dataset", "tiny", "--agents", "codex:x", "--tag", "t"])


# ---------------------------------------------------------------- other dataset shapes (pure world dicts)

def _run(rid, exp, name, status="FINISHED", metrics=None, params=None, tags=None, parent=None):
    return {"run_id": rid, "experiment": exp, "run_name": name, "status": status, "start_ms": 0, "end_ms": 1,
            "parent_run_id": parent, "note": (tags or {}).get("mlflow.note.content"), "params": params or {},
            "metrics": metrics or {}, "tags": tags or {}}


def test_folds_slash_metrics_and_preemption():
    import pandas as pd
    runs = [_run("p", "vlm/finetune", "cv-parent", metrics={"eval/vqav2_acc": 0.5})]
    for i in range(6):
        runs.append(_run(f"f{i}", "vlm/finetune", f"fold-{i}", parent="p",
                         metrics={"eval/vqav2_acc": 0.6 + 0.05 * i, "eval/loss": 2 - 0.1 * i, "train/step_time": 1.0},
                         params={"lora_rank": "8" if i % 2 else "16"}))
    runs.append(_run("x1", "vlm/finetune", "quiet-elk-1", "KILLED",
                     tags={"error.type": "SIGTERM", "slurm.job_state": "PREEMPTED"}))
    runs.append(_run("x2", "vlm/finetune", "quiet-elk-2", "FAILED",
                     tags={"error.type": "torch.cuda.OutOfMemoryError", "error.message": "CUDA out of memory"}))
    runs.append(_run("x3", "vlm/other", "noisy-bee-3", "FAILED", tags={"error.type": "ValueError"}))
    # timeseries/vlm_sim layout: kind = row type, cause = failure kind; event rows must not win
    gt = pd.DataFrame([{"run_id": "x1", "kind": "run", "cause": "preempted"},
                       {"run_id": "x1", "kind": "event", "cause": "loss_spike_recovered"},
                       {"run_id": "x2", "kind": "run", "cause": "oom"}])
    qs = QG.generate({"runs": runs, "ground_truth": gt}, seed=0)
    cats = {q.category: q for q in qs}
    assert "nested_best" in cats and "optuna_best" not in cats and "optuna_pruned" not in cats
    nb = cats["nested_best"]
    assert "nested child runs" in nb.question and "study" not in nb.question
    assert nb.meta["metric"].startswith("eval/") and nb.gold.startswith("fold-5")   # slash metric, named explicitly
    nf = cats["nonfinished"]
    assert nf.meta["preempted"] == ["quiet-elk-1"] and "preempted" in nf.gold
    assert not G.grade("quiet-elk-1: SIGTERM; quiet-elk-2: OOM", nf.grader)["correct"]
    assert G.grade("quiet-elk-1: preempted (SIGTERM); quiet-elk-2: OOM", nf.grader)["correct"]
    assert QG.direction("eval/vqav2_acc") == "max" and QG.direction("train/step_time") is None


def test_retry_failed_includes_unreachable_server(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in [
        {"key": "a", "server_unreachable": True}, {"key": "b", "server_unreachable": False}]))
    assert RUN.done_keys(p, retry_failed=True) == {"b"}
    assert RUN.done_keys(p, retry_failed=False) == {"a", "b"}


def test_preemption_required_only_when_visible():
    run = _run("a", "e", "n", "KILLED")
    assert not QG.is_preempted(run, {"failure_kind": "preempted"})
    run["tags"]["slurm.job_state"] = "PREEMPTED"
    assert QG.is_preempted(run, {"kind": "run", "cause": "preempted"})
    assert QG.gt_kind({"kind": "structure", "cause": "resumed_from"}) is None


def test_diagnose_keywords_keep_words_shared_with_type():
    kws = QG.message_keywords("run exceeded its 12s time budget after 5 epochs", exclude="x.TrialTimeBudgetExceeded")
    assert "exceeded" in kws and "budget" in kws
