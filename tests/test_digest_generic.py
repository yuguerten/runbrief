"""Digest on non-LCBench data: metric semantics, nested studies, final-value-only runs, pruning."""
from __future__ import annotations

import re

import numpy as np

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
    kind, n = con.execute("SELECT kind, n_children FROM run_groups WHERE run_id=?", [study]).fetchone()
    assert (kind, n) == ("sweep", 17)
    trial = con.execute("SELECT kind, group_run_id FROM run_groups WHERE run_id=?", [mirror.ids["t1"]]).fetchone()
    assert trial == ("trial", study)
    card = con.execute("SELECT card FROM run_cards WHERE run_id=?", [study]).fetchone()[0]
    assert "17 trials" in card and re.search(r"best trial \S+ \[r\d+\]", card) and "pruned" in card
    (summary,) = con.execute("SELECT summary FROM experiment_memory WHERE experiment_id='10'").fetchone()
    assert "structure:" in summary and "lower is better" in summary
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
        t = re.sub(r'note: ".*?"', "", t)  # notes are user text, quoted verbatim
        for m in ALIAS.finditer(t):
            after = t[m.end():]
            assert after.startswith("]") and t[:m.start()].endswith(
                f"{names[m.group(0)] or '<no name>'} ["), (m.group(0), t)


from generic_data import build_axes  # noqa: E402


@pytest.fixture(scope="module")
def axes():
    m = build_axes()
    run_digest(m.con)
    return m


def test_repeats_parent_ranked_with_mean_of_children(axes):
    con, p = axes.con, axes.ids["model2"]
    assert con.execute("SELECT kind, n_children FROM run_groups WHERE run_id=?", [p]).fetchone() == ("repeats", 4)
    assert con.execute("SELECT kind FROM run_groups WHERE run_id=?", [axes.ids["model2_fold0"]]).fetchone() == ("repeat",)
    # per-horizon metrics: no single primary, the memory says so instead of picking one
    sem = _sem(con, "13")
    assert "primary" not in {v[1] for v in sem.values()}
    (summary,) = con.execute("SELECT summary FROM experiment_memory WHERE experiment_id='13'").fetchone()
    assert "no single primary" in summary and "mape_h*" in summary
    # the parent got the mean of its folds for every per-horizon metric
    folds = [axes.ids[f"model2_fold{f}"] for f in range(4)]
    mean = con.execute("SELECT avg(final) FROM run_features WHERE metric='mape_h7' AND run_id IN (SELECT unnest(?))",
                       [folds]).fetchone()[0]
    assert con.execute("SELECT final FROM run_features WHERE run_id=? AND metric='mape_h7'", [p]).fetchone()[0] == \
        pytest.approx(mean)
    assert con.execute("SELECT kind, detail FROM run_groups WHERE run_id=?", [axes.ids["orphan"]]).fetchone()[1] \
        .startswith("parent ffffffff not synced")


def test_override_tag_wins(axes):
    con = axes.con
    con.execute("INSERT INTO experiment_tags VALUES ('13', 'runbrief.primary_metric', 'mape_h7')")
    try:
        run_digest(con)
        sem = _sem(con, "13")
        assert sem["mape_h7"][:2] == ("down", "primary")
        rank = con.execute("SELECT card FROM run_cards WHERE run_id=?", [axes.ids["model2"]]).fetchone()[0]
        assert "#" in rank  # parents of folds are ranked
        assert "#" not in con.execute("SELECT card FROM run_cards WHERE run_id=?",
                                      [axes.ids["model2_fold0"]]).fetchone()[0]
    finally:
        con.execute("DELETE FROM experiment_tags")
        run_digest(con)


def test_many_eval_sets_and_system_metrics(axes):
    sem = _sem(axes.con, "14")
    assert "primary" not in {v[1] for v in sem.values()}
    assert sem["system/gpu_0_utilization"][:2] == ("unknown", "system")
    assert sem["train/lr"][0] == "unknown" and sem["train/grad_norm"][0] == "unknown"
    (summary,) = axes.con.execute("SELECT summary FROM experiment_memory WHERE experiment_id='14'").fetchone()
    assert "no single primary metric; evals:" in summary and "eval/gqa_acc" in summary


def test_long_curves_are_downsampled_but_exact(axes):
    con, rid = axes.con, axes.ids["vlm2"]
    n, best = con.execute("SELECT n_steps, best FROM run_features WHERE run_id=? AND metric='eval/vqav2_acc'",
                          [rid]).fetchone()
    assert n == 3000
    assert best == pytest.approx(con.execute("SELECT max(value) FROM metric_history WHERE run_id=? AND "
                                             "key='eval/vqav2_acc'", [rid]).fetchone()[0])


def test_preempted_and_resumed(axes):
    con, first, cont = axes.con, axes.ids["vlm0"], axes.ids["vlm0b"]
    assert con.execute("SELECT * FROM run_failures WHERE run_id=?", [first]).fetchone() is None
    assert {"preempted", "resumed"} <= _tags(con, first)
    assert con.execute("SELECT kind, group_run_id FROM run_groups WHERE run_id=?", [first]).fetchone() == \
        ("segment", cont)
    # the continuation carries the whole logical training
    n = con.execute("SELECT n_steps FROM run_features WHERE run_id=? AND metric='train/loss'", [cont]).fetchone()[0]
    assert n == 3000
    card = con.execute("SELECT card FROM run_cards WHERE run_id=?", [first]).fetchone()[0]
    assert re.search(r"resumed as \S+ \[r\d+\]", card) and "vlm-lr0-resume" in card


def test_timestamp_only_steps_and_untrusted_note(axes):
    con, rid = axes.con, axes.ids["tsonly"]
    n, best_step = con.execute("SELECT n_steps, best_step FROM run_features WHERE run_id=? AND metric='train/loss'",
                               [rid]).fetchone()
    assert n == 10 and best_step == 9  # ordered by timestamp, not collapsed onto step 0
    card = con.execute("SELECT card FROM run_cards WHERE run_id=?", [rid]).fetchone()[0]
    assert "\x07" not in card and card.count("\n") == 1


def test_axes_identity(axes):
    test_every_alias_has_its_run_name(axes)


def test_domain_names_and_failure_text():
    from mlflow_agent_retrieval.digest.analysis import _classify_text
    assert name_direction("mase")[0] == -1 and name_direction("smape_h7")[0] == -1
    assert name_direction("val_map")[0] == 1  # token match, not substring
    assert _classify_text("DistBackendError: Watchdog caught collective operation timeout") == "crash"
    assert _classify_text("must be an int in the range [1, inf)") is None
    assert _classify_text("trial exceeded its 2s time budget") == "time_limit"


def test_per_series_runs_are_compared_within_a_series():
    from generic_data import Mirror
    rng = np.random.default_rng(1)
    m = Mirror()
    exp = ("20", "per-series")
    for s_ in range(8):
        scale = 10.0 ** s_
        for model, q in (("ets", 0.8), ("arima", 1.0), ("naive", 1.3)):
            m.add(f"{s_}{model}", exp, f"{model}-{s_}", {"rmse": scale * q * (1 + rng.normal(0, 0.01))},
                  params={"model": model}, tags={"series_id": f"S{s_}"})
    run_digest(m.con)
    assert m.con.execute("SELECT tag FROM experiment_partitions").fetchall() == [("series_id",)]
    (summary,) = m.con.execute("SELECT summary FROM experiment_memory").fetchone()
    assert "runs are per series_id" in summary and "model=ets wins 8/8" in summary
    card = m.con.execute("SELECT card FROM run_cards WHERE run_id=?", [m.ids["3ets"]]).fetchone()[0]
    assert "#1/3 in series_id" in card


def test_ambiguous_words_need_a_split():
    from mlflow_agent_retrieval.digest.metrics import name_direction
    for m in ("score", "entropy", "epoch_time_average", "anomaly_score"):
        assert name_direction(m)[0] == 0, m
    assert name_direction("val_score")[0] == 1 and name_direction("training_score")[0] == 1
    assert name_direction("test_entropy")[0] == -1 and name_direction("cross_entropy")[0] == -1


def test_importance_is_empty_when_no_param_predicts_the_target():
    import numpy as np
    import pandas as pd
    from mlflow_agent_retrieval.digest.memory import importance
    rng = np.random.default_rng(0)
    p = pd.DataFrame({"model": rng.choice(["a", "b", "c"], 200), "lr": rng.uniform(0, 1, 200).astype(str)})
    assert importance(p, pd.Series(rng.uniform(0, 1, 200), index=p.index)) == []
    y = pd.Series(p["lr"].astype(float) * 3 + rng.normal(0, 0.1, 200), index=p.index)
    assert importance(p, y)[0][0] == "lr"


def test_long_run_names_are_shortened_before_metrics():
    from mlflow_agent_retrieval.digest.cards import CARD_MAX, CardInput, ident, make_card
    long = "llava-vicuna13b-clip336-r336-lr2e-5-665k-sharegpt4v-final-rerun"
    c = CardInput(alias=ident("r23", long), exp_short="sft-llava-style", status="FINISHED",
                  lineage="vs best " + ident("r40", long + "-seed7"),
                  diff=[("base_model", "lmsys/vicuna-7b-v1.5", "Qwen/Qwen2-7B-Instruct", "major")] * 4,
                  metric="eval/mmmu_acc", final=33.9, best=34.2, best_step=30000, tags=["mild overfit", "converged"],
                  duration=93600.0, note="a long note " * 10, n_steps=40)
    text, n = make_card(c)
    assert n <= CARD_MAX and "eval/mmmu_acc 33.9" in text and text.startswith("llava") and "[r23]" in text.split(" | ")[0], text


def test_config_errors_are_invalid_params():
    from mlflow_agent_retrieval.digest.analysis import _classify_text
    assert _classify_text("sklearn.utils._param_validation.InvalidParameterError: The 'max_features' parameter "
                          "of RandomForestRegressor must be an int in the range [1, inf). Got 'auto' instead.") \
        == "invalid_params"
    assert _classify_text("ValueError: Solver newton-cg supports only 'l2' or None penalties, got l1 penalty.") \
        == "invalid_params"
    assert _classify_text("Loss is NaN at step 30") == "nan_divergence"
