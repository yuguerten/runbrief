"""Digest on non-LCBench data: metric semantics, nested studies, final-value-only runs, pruning."""
from __future__ import annotations

import re

import pytest

from generic_data import build
from mlflow_agent_retrieval.digest import run_digest
from mlflow_agent_retrieval.digest.metrics import infer_metrics, name_direction, parse_name


@pytest.fixture(scope="module")
def mirror():
    m = build()
    run_digest(m.con)
    return m


def _sem(con, exp):
    return {r[0]: r[1:] for r in con.execute(
        "SELECT metric, direction, role, reason FROM experiment_metrics WHERE experiment_id=?", [exp]).fetchall()}


@pytest.mark.parametrize("name,d,split", [
    ("val_accuracy", 1, "validation"), ("val_cross_entropy", -1, "validation"), ("loss", -1, None),
    ("training_rmse", -1, "train"), ("validation_0-logloss", -1, "validation"), ("valid_1-auc", 1, "validation"),
    ("training-binary_logloss", -1, "train"), ("r2_score_X_test", 1, "test"), ("training_score", 1, "train"),
    ("training_mean_absolute_error", -1, "train"), ("neg_mean_squared_error", 1, None),
    ("eval_bleu", 1, "validation"), ("test_wer", -1, "test"), ("perplexity", -1, None),
    ("system/gpu_utilization_percentage", 0, None), ("lr", 0, None), ("time", 0, None), ("value", 0, None),
])
def test_name_rules(name, d, split):
    assert name_direction(name)[0] == d
    assert parse_name(name).split == split


def test_override_and_unknown():
    keys = {"r": {"wobble", "zorp"}}
    assert infer_metrics(keys).primary is None  # never guess a direction from an unknown name
    em = infer_metrics(keys, tags={"runbrief.primary_metric": "zorp", "runbrief.direction": "minimize"})
    assert em.primary == "zorp" and em.d("zorp") == -1 and "runbrief" in em.infos["zorp"].reason
    # Optuna-style study direction applies to the objective metric
    em = infer_metrics({"a": {"value"}, "b": {"value"}}, run_tags=[{"direction": "MAXIMIZE"}])
    assert em.primary == "value" and em.d("value") == 1


def test_direction_inferred_from_curves_is_labelled():
    import numpy as np
    curves = {"val_foo": [(np.arange(10), np.linspace(1, 0.2, 10)) for _ in range(6)]}
    em = infer_metrics({str(i): {"val_foo"} for i in range(6)}, curves)
    assert em.d("val_foo") == -1 and "inferred from curves" in em.infos["val_foo"].reason


def test_regression_semantics(mirror):
    con = mirror.con
    sem = _sem(con, "10")
    prim = [m for m, (_, role, _) in sem.items() if role == "primary"]
    assert prim and "rmse" in prim[0] and sem[prim[0]][0] == "down"
    assert sem["training_rmse"][:2] == ("down", "train")
    # best of a lower-is-better curve is its minimum
    rid = mirror.ids["t0"]
    best, final = con.execute("SELECT best, final FROM run_features WHERE run_id=? AND metric='validation_0-rmse'",
                              [rid]).fetchone()
    lo = con.execute("SELECT min(value) FROM metric_history WHERE run_id=? AND key='validation_0-rmse'",
                     [rid]).fetchone()[0]
    assert best == pytest.approx(lo) and best <= final


def test_classification_semantics(mirror):
    sem = _sem(mirror.con, "11")
    prim = [m for m, (_, role, _) in sem.items() if role == "primary"]
    assert prim == ["validation_0-logloss"]  # a validation metric beats test/train ones
    assert sem["accuracy_score_X_test"][:2] == ("up", "test")
    assert sem["system/cpu_utilization_percentage"][:2] == ("unknown", "system")


def test_unknown_metrics_say_so(mirror):
    sem = _sem(mirror.con, "12")
    assert all(v[0] == "unknown" for v in sem.values()) and "primary" not in {v[1] for v in sem.values()}
    (summary,) = mirror.con.execute("SELECT summary FROM experiment_memory WHERE experiment_id='12'").fetchone()
    assert "none inferred" in summary and "runbrief.primary_metric" in summary


def _tags(con, rid):
    return {t for (t,) in con.execute("SELECT tag FROM run_tags_derived WHERE run_id=?", [rid]).fetchall()}


def test_final_value_only_runs_get_no_shape_tags(mirror):
    for i in range(10):
        assert not (_tags(mirror.con, mirror.ids[f"c{i}"]) & {"converged", "plateau", "still_improving",
                                                               "no_learning", "truncated"})
    card = mirror.con.execute("SELECT card FROM run_cards WHERE run_id=?", [mirror.ids["c3"]]).fetchone()[0]
    assert "@ep" not in card and "@step" not in card and "best" not in card.split("\n")[1]


def test_early_stopped_finished_runs_are_not_truncated(mirror):
    assert not any("truncated" in _tags(mirror.con, mirror.ids[f"t{i}"]) for i in range(14))


def test_pruned_is_not_a_failure(mirror):
    con, rid = mirror.con, mirror.ids["pruned"]
    assert con.execute("SELECT * FROM run_failures WHERE run_id=?", [rid]).fetchone() is None
    assert "pruned" in _tags(con, rid)
    card = con.execute("SELECT card FROM run_cards WHERE run_id=?", [rid]).fetchone()[0]
    assert "pruned" in card and "time_limit" not in card


def test_failures_without_contract_tags(mirror):
    con = mirror.con
    f = dict(con.execute("SELECT run_id, failure_class FROM run_failures").fetchall())
    assert f[mirror.ids["cls_oom"]] == "oom"  # error text found in a non-CONTRACT tag
    assert f[mirror.ids["reg_crash"]] == "crash"
    assert f[mirror.ids["reg_killed"]] == "killed"  # short KILLED run, no error info: not a time limit


def test_studies(mirror):
    con, study = mirror.con, mirror.ids["study"]
    kind, n = con.execute("SELECT kind, n_trials FROM run_groups WHERE run_id=?", [study]).fetchone()
    assert (kind, n) == ("study", 17)
    trial = con.execute("SELECT kind, study_run_id FROM run_groups WHERE run_id=?", [mirror.ids["t1"]]).fetchone()
    assert trial == ("trial", study)
    card = con.execute("SELECT card FROM run_cards WHERE run_id=?", [study]).fetchone()[0]
    assert "17 trials" in card and "best trial r" in card and "pruned" in card
    (summary,) = con.execute("SELECT summary FROM experiment_memory WHERE experiment_id='10'").fetchone()
    assert "studies:" in summary and "lower is better" in summary
    assert "16 runs" not in summary and "17 runs" in summary  # the parent is not counted as a run
    # the parent's params (n_trials, sampler) are not treated as hyperparameters
    assert "sampler" not in summary


ALIAS = re.compile(r"\br\d+\b")


def test_every_alias_has_its_run_name(mirror):
    con = mirror.con
    names = dict(con.execute("SELECT alias, run_name FROM run_aliases JOIN runs USING (run_id)").fetchall())
    texts = [c for (c,) in con.execute("SELECT card FROM run_cards").fetchall()]
    texts += [s for (s,) in con.execute("SELECT summary FROM experiment_memory").fetchall()]
    for t in texts:
        for m in ALIAS.finditer(t):
            after = t[m.end():]
            assert after.startswith(f" ({names[m.group(0)]}"), (m.group(0), t)
