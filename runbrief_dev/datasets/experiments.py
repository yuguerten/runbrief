"""The six experiments of the sklearn/optuna sweep dataset.

Each ``run_*`` function trains real models and logs them to MLflow in its own style, and
records every run that did not end FINISHED in the ``Recorder`` (the ground truth).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge, SGDRegressor
from sklearn.metrics import (f1_score, log_loss, mean_absolute_error, r2_score, roc_auc_score,
                             root_mean_squared_error)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data, mlp
from .common import (CONV_NONE, CONV_REASON_TAG, CONV_TAGS, CONV_TRACEBACK, ExperimentSpec, Recorder,
                     Stopwatch, TrialTimeBudgetExceeded, disable_autolog, fmt, get_or_create_experiment,
                     log_exception, start_run)


@dataclass
class Ctx:
    seed: int
    small: bool
    jobs: int
    tracking_uri: str
    artifact_root: object
    rec: Recorder
    budget_xgb_s: float = 2.0
    budget_digits_s: float = 12.0

    def rng(self, salt: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, salt])


def _active_info():
    r = mlflow.active_run()
    return r.info.run_id, r.info.run_name


def _setup(ctx: Ctx, spec: ExperimentSpec) -> str:
    exp_id = get_or_create_experiment(spec.name, ctx.artifact_root)
    mlflow.set_experiment(experiment_id=exp_id)
    ctx.rec.add_experiment(spec, exp_id)
    return exp_id


def _plateau_phrase(metric: str, hist: list[float], lower_better: bool) -> str:
    """Describe the last change of a metric across previous runs, from real values."""
    if len(hist) < 2:
        return f"{metric} {fmt(hist[-1])}"
    a, b = hist[-2], hist[-1]
    gain = (a - b) if lower_better else (b - a)
    rel = gain / max(abs(a), 1e-12)
    if rel < 0:
        return f"{metric} got worse ({fmt(a)} -> {fmt(b)})"
    if rel < 0.01:
        return f"{metric} plateaued ({fmt(a)} -> {fmt(b)})"
    return f"{metric} still improving ({fmt(a)} -> {fmt(b)})"


def _diff_phrase(prev: dict, cur: dict) -> str:
    ch = [f"{k} {prev.get(k)} -> {v}" for k, v in cur.items() if prev.get(k) != v]
    return ", ".join(ch)


# ============================================================================ 1. XGBoost + Optuna


XGB_SPEC = ExperimentSpec(
    name="housing/xgb-optuna", task="regression", dataset="california_housing",
    primary_metric="validation_1-rmse", direction="minimize", logging_style="autolog-xgboost",
    has_curves=True, nested_optuna=True, failure_convention=CONV_TAGS,
    description="Two Optuna TPE studies (wide, then refined) of XGBRegressor; parent run per study, "
                "one nested child run per trial. eval_set=[train, val] so validation_0-rmse is the TRAIN "
                "curve and validation_1-rmse the validation curve. PercentilePruner(75); per-trial wall-clock budget (KILLED when exceeded).")


class _XgbTrialCallback(xgb.callback.TrainingCallback):
    def __init__(self, trial, budget_s: float, every: int):
        self.trial, self.budget_s, self.every = trial, budget_s, every
        self.sw = Stopwatch()
        self.last_round = 0

    def after_iteration(self, model, epoch, evals_log):
        self.last_round = epoch
        v = evals_log["validation_1"]["rmse"][-1]
        if epoch % self.every == 0:
            self.trial.report(float(v), epoch)
            if self.trial.should_prune():
                raise optuna.TrialPruned(f"pruned at boosting round {epoch}: validation rmse {v:.4f}")
        if self.sw.elapsed() > self.budget_s:
            raise TrialTimeBudgetExceeded(
                f"trial exceeded its {self.budget_s:g}s time budget after {epoch + 1} boosting rounds "
                f"({self.sw.elapsed():.1f}s)")
        return False


def _xgb_space_wide(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 1500, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.5, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def _xgb_space_refined(best: dict):
    d, lr = int(best["max_depth"]), float(best["learning_rate"])

    def space(trial):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500, log=True),
            "max_depth": trial.suggest_int("max_depth", max(2, d - 2), min(12, d + 2)),
            "learning_rate": trial.suggest_float("learning_rate", max(0.005, lr / 3), min(0.5, lr * 3), log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
    return space


def run_xgb_optuna(ctx: Ctx) -> None:
    spec = XGB_SPEC
    _setup(ctx, spec)
    disable_autolog()
    mlflow.xgboost.autolog(log_models=False, log_datasets=False, importance_types=[], silent=True)
    rng = ctx.rng(1)
    sp = data.housing(ctx.seed)
    n_wide, n_ref = (5, 3) if ctx.small else (70, 40)
    budget = 3.0 if ctx.small else ctx.budget_xgb_s

    def make_objective(space, study_name):
        def objective(trial):
            params = space(trial)
            start_run(rng, nested=True)
            rid, rname = _active_info()
            ctx.rec.count(spec.name)
            mlflow.set_tags({"optuna.study_name": study_name, "optuna.trial_number": trial.number})
            cb = _XgbTrialCallback(trial, budget, every=10)
            try:
                model = xgb.XGBRegressor(**params, tree_method="hist", n_jobs=ctx.jobs, random_state=ctx.seed,
                                         early_stopping_rounds=30, eval_metric="rmse", callbacks=[cb])
                model.fit(sp.Xtr, sp.ytr, eval_set=[(sp.Xtr, sp.ytr), (sp.Xva, sp.yva)], verbose=False)
            except optuna.TrialPruned as e:
                mlflow.set_tags({"optuna.pruned": "true", "optuna.trial_state": "PRUNED",
                                 "optuna.pruned_at_round": cb.last_round})
                mlflow.end_run("KILLED")
                ctx.rec.failure(rid, rname, spec.name, "KILLED", "pruned", e, convention="optuna.pruned tag")
                raise
            except TrialTimeBudgetExceeded as e:
                log_exception(e, CONV_TAGS)
                mlflow.set_tag("optuna.trial_state", "FAIL")
                mlflow.end_run("KILLED")
                ctx.rec.failure(rid, rname, spec.name, "KILLED", "time_budget", e, CONV_TAGS)
                raise
            pred = model.predict(sp.Xva)
            val = root_mean_squared_error(sp.yva, pred)
            mlflow.set_tag("optuna.trial_state", "COMPLETE")
            mlflow.end_run()
            return val
        return objective

    best_prev = best_val_prev = None
    for study_name, n, space in (("xgb-wide", n_wide, _xgb_space_wide), ("xgb-refined", n_ref, None)):
        if space is None:
            space = _xgb_space_refined(best_prev)
        sampler = optuna.samplers.TPESampler(seed=int(rng.integers(1 << 30)), n_startup_trials=2 if ctx.small else 10)
        pruner = optuna.pruners.PercentilePruner(75.0, n_startup_trials=2 if ctx.small else 10,
                                                 n_warmup_steps=20 if ctx.small else 50, interval_steps=10)
        study = optuna.create_study(study_name=study_name, direction="minimize", sampler=sampler, pruner=pruner)
        start_run(rng)
        ctx.rec.count(spec.name)
        mlflow.set_tags({"optuna.study_name": study_name, "optuna.sampler": "TPESampler",
                         "optuna.pruner": "PercentilePruner(75)", "optuna.role": "study_parent"})
        if best_prev is not None:
            mlflow.set_tag("mlflow.note.content",
                           f"refined search around the xgb-wide best (val rmse {fmt(best_val_prev)}): "
                           f"max_depth {best_prev['max_depth']}+-2, learning_rate {fmt(best_prev['learning_rate'])} x/3, "
                           "narrower subsample/colsample ranges")
        mlflow.log_params({"n_trials": n, "per_trial_budget_s": budget, "early_stopping_rounds": 30})
        study.optimize(make_objective(space, study_name), n_trials=n, catch=(TrialTimeBudgetExceeded,))
        states = [t.state.name for t in study.trials]
        mlflow.log_metrics({"n_complete": states.count("COMPLETE"), "n_pruned": states.count("PRUNED"),
                            "n_failed": states.count("FAIL")})
        if "COMPLETE" in states:
            mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
            mlflow.log_metric("best_val_rmse", study.best_value)
            best_prev, best_val_prev = study.best_params, study.best_value
        mlflow.end_run()
        if best_prev is None:
            raise RuntimeError("xgb-wide study completed no trial; raise the time budget")


# ============================================================================ 2. LightGBM + Optuna


LGBM_SPEC = ExperimentSpec(
    name="cancer/lgbm-optuna", task="binary", dataset="breast_cancer",
    primary_metric="valid_0-binary_logloss", direction="minimize", logging_style="autolog-lightgbm",
    has_curves=True, nested_optuna=True, failure_convention=CONV_TAGS,
    description="Optuna TPE study of LGBMClassifier (objective: best validation binary logloss) with nested "
                "trial runs, per-iteration valid_0-binary_logloss / valid_0-auc from autolog, early stopping, "
                "PercentilePruner(75). Final test_roc_auc / test_f1 / test_log_loss logged manually.")


def run_lgbm_optuna(ctx: Ctx) -> None:
    spec = LGBM_SPEC
    _setup(ctx, spec)
    disable_autolog()
    mlflow.lightgbm.autolog(log_models=False, log_datasets=False, silent=True)
    rng = ctx.rng(2)
    sp = data.breast_cancer(ctx.seed)
    n = 6 if ctx.small else 70

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 1000, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 128, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.5, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 2, 150, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        start_run(rng, nested=True)
        rid, rname = _active_info()
        ctx.rec.count(spec.name)
        mlflow.set_tags({"optuna.study_name": "lgbm-cancer", "optuna.trial_number": trial.number})
        last = {"it": 0}

        def prune_cb(env):
            last["it"] = env.iteration
            if env.iteration % 5 == 0:
                v = next(r[2] for r in env.evaluation_result_list if r[1] == "binary_logloss")
                trial.report(float(v), env.iteration)
                if trial.should_prune():
                    raise optuna.TrialPruned(f"pruned at iteration {env.iteration}: valid binary_logloss {v:.4f}")

        try:
            model = lgb.LGBMClassifier(**params, subsample_freq=1, num_threads=ctx.jobs, random_state=ctx.seed,
                                       verbose=-1)
            model.fit(sp.Xtr, sp.ytr, eval_set=[(sp.Xva, sp.yva)], eval_metric=["binary_logloss", "auc"],
                      callbacks=[lgb.early_stopping(30, verbose=False), prune_cb])
        except optuna.TrialPruned as e:
            mlflow.set_tags({"optuna.pruned": "true", "optuna.trial_state": "PRUNED",
                             "optuna.pruned_at_iteration": last["it"]})
            mlflow.end_run("KILLED")
            ctx.rec.failure(rid, rname, spec.name, "KILLED", "pruned", e, convention="optuna.pruned tag")
            raise
        proba = model.predict_proba(sp.Xte)[:, 1]
        mlflow.log_metrics({"test_roc_auc": roc_auc_score(sp.yte, proba),
                            "test_f1": f1_score(sp.yte, proba > 0.5),
                            "test_log_loss": log_loss(sp.yte, proba)})
        mlflow.set_tag("optuna.trial_state", "COMPLETE")
        mlflow.end_run()
        return float(model.best_score_["valid_0"]["binary_logloss"])

    sampler = optuna.samplers.TPESampler(seed=int(rng.integers(1 << 30)), n_startup_trials=2 if ctx.small else 10)
    pruner = optuna.pruners.PercentilePruner(75.0, n_startup_trials=2 if ctx.small else 10,
                                             n_warmup_steps=10 if ctx.small else 25, interval_steps=5)
    study = optuna.create_study(study_name="lgbm-cancer", direction="minimize", sampler=sampler, pruner=pruner)
    start_run(rng)
    ctx.rec.count(spec.name)
    mlflow.set_tags({"optuna.study_name": "lgbm-cancer", "optuna.sampler": "TPESampler",
                     "optuna.pruner": "PercentilePruner(75)", "optuna.role": "study_parent"})
    mlflow.log_params({"n_trials": n, "early_stopping_rounds": 30})
    study.optimize(objective, n_trials=n)
    states = [t.state.name for t in study.trials]
    mlflow.log_metrics({"n_complete": states.count("COMPLETE"), "n_pruned": states.count("PRUNED")})
    if "COMPLETE" in states:
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_valid_logloss", study.best_value)
    mlflow.end_run()


# ============================================================================ 3. LogisticRegression + Optuna


LOGREG_SPEC = ExperimentSpec(
    name="cancer/logreg-optuna", task="binary", dataset="breast_cancer",
    primary_metric="roc_auc", direction="maximize", logging_style="autolog-sklearn",
    has_curves=False, nested_optuna=True, failure_convention=CONV_TRACEBACK,
    description="Optuna study over a StandardScaler+LogisticRegression pipeline that samples penalty and "
                "solver independently, so incompatible pairs really raise ValueError (FAILED runs, the "
                "exception only in a traceback.txt artifact). sklearn autolog training_* metrics plus manual "
                "validation roc_auc / f1 / log_loss (no prefix). Final metrics only, no curves.")


def run_logreg_optuna(ctx: Ctx) -> None:
    spec = LOGREG_SPEC
    _setup(ctx, spec)
    disable_autolog()
    mlflow.sklearn.autolog(log_models=False, log_datasets=False, log_post_training_metrics=False, silent=True)
    rng = ctx.rng(3)
    sp = data.breast_cancer(ctx.seed)
    n = 8 if ctx.small else 60

    def objective(trial):
        penalty = trial.suggest_categorical("penalty", ["l1", "l2", "elasticnet", None])
        solver = trial.suggest_categorical("solver", ["lbfgs", "liblinear", "saga", "newton-cg", "newton-cholesky"])
        C = trial.suggest_float("C", 1e-3, 1e2, log=True)
        l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)
        max_iter = trial.suggest_categorical("max_iter", [100, 500, 2000])
        start_run(rng, nested=True)
        rid, rname = _active_info()
        ctx.rec.count(spec.name)
        try:
            model = make_pipeline(StandardScaler(), LogisticRegression(
                penalty=penalty, solver=solver, C=C, l1_ratio=l1_ratio, max_iter=max_iter, random_state=ctx.seed))
            model.fit(sp.Xtr, sp.ytr)
        except ValueError as e:
            log_exception(e, CONV_TRACEBACK)
            mlflow.end_run("FAILED")
            ctx.rec.failure(rid, rname, spec.name, "FAILED", "invalid_params", e, CONV_TRACEBACK,
                            detail=f"penalty={penalty} solver={solver}")
            raise
        proba = model.predict_proba(sp.Xva)[:, 1]
        auc = roc_auc_score(sp.yva, proba)
        mlflow.log_metrics({"roc_auc": auc, "f1": f1_score(sp.yva, proba > 0.5), "log_loss": log_loss(sp.yva, proba)})
        mlflow.end_run()
        return auc

    sampler = optuna.samplers.TPESampler(seed=int(rng.integers(1 << 30)), n_startup_trials=10)
    study = optuna.create_study(study_name="logreg-cancer", direction="maximize", sampler=sampler)
    start_run(rng)
    ctx.rec.count(spec.name)
    mlflow.set_tags({"optuna.study_name": "logreg-cancer", "optuna.sampler": "TPESampler",
                     "optuna.role": "study_parent"})
    mlflow.log_param("n_trials", n)
    study.optimize(objective, n_trials=n, catch=(ValueError,))
    states = [t.state.name for t in study.trials]
    if any(s == "COMPLETE" for s in states):
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_roc_auc", study.best_value)
    mlflow.log_metrics({"n_complete": states.count("COMPLETE"), "n_failed": states.count("FAIL")})
    mlflow.end_run()


# ============================================================================ 4. sklearn baselines (manual sweep)


SKL_SPEC = ExperimentSpec(
    name="housing/sklearn-baselines", task="regression", dataset="california_housing",
    primary_metric="rmse_holdout", direction="minimize", logging_style="autolog-sklearn",
    has_curves=False, nested_optuna=False, failure_convention=CONV_TAGS,
    description="Hand-run baselines (Ridge, SGDRegressor on unscaled features, KNN, RandomForest, "
                "HistGradientBoosting) with sklearn autolog training_* metrics and manual rmse_holdout / "
                "mae_holdout / r2_holdout on the validation split. Final metrics only. Large SGD step sizes "
                "silently diverge (FINISHED with absurd rmse); RandomForest is re-run with 3 seeds.")


def run_sklearn_baselines(ctx: Ctx) -> None:
    spec = SKL_SPEC
    _setup(ctx, spec)
    disable_autolog()
    mlflow.sklearn.autolog(log_models=False, log_datasets=False, log_post_training_metrics=False, silent=True)
    rng = ctx.rng(4)
    sp = data.housing(ctx.seed)
    j = ctx.jobs

    def fit_eval(model, note=None):
        start_run(rng)
        rid, rname = _active_info()
        ctx.rec.count(spec.name)
        if note:
            mlflow.set_tag("mlflow.note.content", note)
        try:
            model.fit(sp.Xtr, sp.ytr)
        except ValueError as e:  # InvalidParameterError subclasses ValueError
            log_exception(e, CONV_TAGS)
            mlflow.end_run("FAILED")
            ctx.rec.failure(rid, rname, spec.name, "FAILED", "invalid_params", e, CONV_TAGS)
            return None, rname
        pred = model.predict(sp.Xva)
        rmse = root_mean_squared_error(sp.yva, pred)
        mlflow.log_metrics({"rmse_holdout": rmse, "mae_holdout": mean_absolute_error(sp.yva, pred),
                            "r2_holdout": r2_score(sp.yva, pred)})
        mlflow.end_run()
        return rmse, rname

    alphas = [1.0, 100.0] if ctx.small else [0.1, 1.0, 10.0, 100.0, 1000.0]
    for a in alphas:
        fit_eval(make_pipeline(StandardScaler(), Ridge(alpha=a)))
    etas = [1e-6, 1e-2] if ctx.small else [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    for eta in etas:  # unscaled features: the large step sizes blow up without raising
        fit_eval(SGDRegressor(learning_rate="constant", eta0=eta, max_iter=50, random_state=ctx.seed))
    if not ctx.small:
        for k in [3, 5, 10, 25, 50]:
            fit_eval(make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k)))

    # a hand-tuned RandomForest sequence; each note is written from the previous real result
    seq = [dict(n_estimators=50, max_depth=6, min_samples_leaf=1),
           dict(n_estimators=100, max_depth=10, min_samples_leaf=1),
           dict(n_estimators=100, max_depth=16, min_samples_leaf=1),
           dict(n_estimators=100, max_depth=None, min_samples_leaf=1),
           dict(n_estimators=100, max_depth=None, min_samples_leaf=4),
           dict(n_estimators=200, max_depth=None, min_samples_leaf=2)]
    if ctx.small:
        seq = [dict(n_estimators=20, max_depth=6, min_samples_leaf=1), dict(n_estimators=20, max_depth=12, min_samples_leaf=1)]
    hist, prev, prev_name, best = [], None, None, (np.inf, None, None)
    for cfg in seq:
        note = None
        if prev is not None:
            why = _plateau_phrase("rmse_holdout", hist, lower_better=True)
            verb = "trying deeper trees" if (cfg["max_depth"] or 99) > (prev["max_depth"] or 99) else "changing"
            note = f"{prev_name}: {why}. {verb}: {_diff_phrase(prev, cfg)}"
        rmse, name = fit_eval(RandomForestRegressor(**cfg, n_jobs=j, random_state=0), note)
        hist.append(rmse)
        if rmse < best[0]:
            best = (rmse, cfg, name)
        prev, prev_name = cfg, name
    # copied from an old notebook: max_features="auto" was removed from sklearn -> InvalidParameterError
    fit_eval(RandomForestRegressor(n_estimators=100, max_features="auto", n_jobs=j, random_state=0),
             "params copied from the 2021 kaggle notebook (max_features='auto')")
    # repeated seeds of the best RF config: 3 runs that differ only in random_state
    for s in (1, 2):
        fit_eval(RandomForestRegressor(**best[1], n_jobs=j, random_state=s),
                 f"same config as {best[2]} (rmse_holdout {fmt(best[0])}), random_state 0 -> {s} to measure seed noise")
    hgb = [(100, 0.1)] if ctx.small else [(100, 0.05), (100, 0.1), (100, 0.3), (300, 0.05), (300, 0.1), (300, 0.3)]
    for it, lr in hgb:
        fit_eval(HistGradientBoostingRegressor(max_iter=it, learning_rate=lr, random_state=ctx.seed))


# ============================================================================ 5. housing MLP (manual)


HMLP_SPEC = ExperimentSpec(
    name="housing/mlp", task="regression", dataset="california_housing",
    primary_metric="val_rmse", direction="minimize", logging_style="manual",
    has_curves=True, nested_optuna=False, failure_convention=CONV_REASON_TAG,
    description="Random search of MLPRegressor trained epoch by epoch with partial_fit and logged manually: "
                "per-epoch loss (loss_curve_), val_rmse, val_r2; final test_rmse / test_mae / test_r2. "
                "SGD with large learning rates really diverges (sklearn ValueError: non-finite weights); "
                "failures recorded only in a `failure_reason` tag. One run is a zombie (process SIGKILLed).")


def _zombie(ctx: Ctx, spec: ExperimentSpec, exp_id: str, task: str, cfg: dict, rng, die_at: int,
            max_train=None, note=None) -> None:
    payload = {"tracking_uri": ctx.tracking_uri, "experiment_id": exp_id, "task": task, "cfg": cfg,
               "data_seed": ctx.seed, "name_seed": int(rng.integers(0, 2**31 - 1)), "max_train": max_train,
               "die_at_epoch": die_at, "max_epochs": die_at + 50, "patience": 1000, "note": note}
    root = str(Path(__file__).resolve().parents[2])  # runbrief_dev is not installed: put the repo root on the path
    env = dict(os.environ, OMP_NUM_THREADS=str(ctx.jobs), OPENBLAS_NUM_THREADS=str(ctx.jobs),
               MLFLOW_DISABLE_AGENT_HINT="1",
               PYTHONPATH=os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])))
    p = subprocess.run([sys.executable, "-m", "runbrief_dev.datasets.zombie", json.dumps(payload)],
                       capture_output=True, text=True, env=env, timeout=600)
    if p.returncode != -9:
        raise RuntimeError(f"zombie process exited with {p.returncode}: {p.stderr[-2000:]}")
    rid = p.stdout.split()[0]
    run = mlflow.get_run(rid)
    assert run.info.status == "RUNNING", run.info.status
    ctx.rec.count(spec.name)
    ctx.rec.failure(rid, run.info.run_name, spec.name, "RUNNING", "zombie", None, CONV_NONE,
                    exception_type="SIGKILL", detail=f"process killed after epoch {die_at}")


def _mlp_run(ctx: Ctx, spec: ExperimentSpec, task: str, cfg: dict, sp, rng, *, max_epochs, patience, budget_s,
             convention, note=None):
    start_run(rng)
    rid, rname = _active_info()
    ctx.rec.count(spec.name)
    mlp.log_params(cfg)
    if note:
        mlflow.set_tag("mlflow.note.content", note)
    try:
        out = mlp.train(task, cfg, sp, max_epochs=max_epochs, patience=patience, budget_s=budget_s)
    except (ValueError, FloatingPointError) as e:
        log_exception(e, convention)
        mlflow.end_run("FAILED")
        ctx.rec.failure(rid, rname, spec.name, "FAILED", "divergence", e, convention)
        return None, rname
    except TrialTimeBudgetExceeded as e:
        log_exception(e, convention)
        mlflow.end_run("KILLED")
        ctx.rec.failure(rid, rname, spec.name, "KILLED", "time_budget", e, convention)
        return None, rname
    mlflow.end_run()
    return out, rname


def _sample_mlp(rng, sizes, adam_lr, sgd_lr, batches) -> dict:
    solver = str(rng.choice(["adam", "adam", "sgd"]))
    lo, hi = adam_lr if solver == "adam" else sgd_lr
    cfg = {"hidden_layer_sizes": list(sizes[int(rng.integers(len(sizes)))]), "solver": solver,
           "learning_rate_init": float(f"{10 ** rng.uniform(np.log10(lo), np.log10(hi)):.3g}"),
           "alpha": float(f"{10 ** rng.uniform(-5, -1):.3g}"), "batch_size": int(rng.choice(batches)),
           "random_state": 0}
    if solver == "sgd":
        cfg["momentum"] = 0.9
    return cfg


def run_housing_mlp(ctx: Ctx) -> None:
    spec = HMLP_SPEC
    exp_id = _setup(ctx, spec)
    disable_autolog()
    rng = ctx.rng(5)
    max_train = 1500 if ctx.small else 6000
    sp = data.scaled(data.housing(ctx.seed, max_train))
    n, epochs = (4, 6) if ctx.small else (45, 30)
    sizes = [(32,), (64,), (64, 32), (128, 64)]
    kw = dict(max_epochs=epochs, patience=4, budget_s=60.0, convention=CONV_REASON_TAG)
    results = []
    for i in range(n):
        cfg = _sample_mlp(rng, sizes, (3e-4, 3e-2), (1e-3, 0.5), [64, 128, 256])
        if i == 1:  # always include one SGD config that really diverges
            cfg.update(solver="sgd", learning_rate_init=0.3, momentum=0.9)
        out, name = _mlp_run(ctx, spec, "regression", cfg, sp, rng, **kw)
        if out is not None:
            results.append((out["test_rmse"], cfg, name))
        if i == n // 2:
            zcfg = {"hidden_layer_sizes": [128, 64], "solver": "adam", "learning_rate_init": 0.001,
                    "alpha": 1e-4, "batch_size": 64, "random_state": 0}
            _zombie(ctx, spec, exp_id, "regression", zcfg, rng, die_at=2 if ctx.small else 5, max_train=max_train)
    best = min(results, key=lambda r: r[0])
    for s in (1, 2):
        cfg = dict(best[1], random_state=s)
        _mlp_run(ctx, spec, "regression", cfg, sp, rng, **kw,
                 note=f"rerun of {best[2]} with random_state {s} (test_rmse was {fmt(best[0])})")


# ============================================================================ 6. digits MLP (manual)


DMLP_SPEC = ExperimentSpec(
    name="digits/mlp", task="multiclass", dataset="digits",
    primary_metric="val_accuracy", direction="maximize", logging_style="manual",
    has_curves=True, nested_optuna=False, failure_convention=CONV_TAGS,
    description="MLPClassifier on 8x8 digits, trained with partial_fit and logged manually per epoch: "
                "train_loss, val_accuracy, val_macro_f1; final test_accuracy / test_macro_f1. Random search, "
                "then hand-picked follow-ups with notes: big-lr SGD trips the loss guard (FloatingPointError), "
                "a huge network exceeds the per-run time budget (KILLED), one zombie, 3-seed repeat.")


def run_digits_mlp(ctx: Ctx) -> None:
    spec = DMLP_SPEC
    exp_id = _setup(ctx, spec)
    disable_autolog()
    rng = ctx.rng(6)
    sp = data.digits(ctx.seed)
    n, epochs = (5, 8) if ctx.small else (40, 60)
    budget = 3.0 if ctx.small else ctx.budget_digits_s
    kw = dict(max_epochs=epochs, patience=6, budget_s=budget, convention=CONV_TAGS)
    sizes = [(32,), (64,), (128,), (64, 32), (128, 64), (256, 128)]
    results = []
    for i in range(n):
        cfg = _sample_mlp(rng, sizes, (1e-4, 3e-2), (1e-3, 0.5), [16, 32, 64, 128])
        out, name = _mlp_run(ctx, spec, "multiclass", cfg, sp, rng, **kw)
        if out is not None:
            results.append((out["test_accuracy"], cfg, name, out))
        if i == n // 2:
            zcfg = {"hidden_layer_sizes": [128], "solver": "adam", "learning_rate_init": 0.001,
                    "alpha": 1e-4, "batch_size": 32, "random_state": 0}
            _zombie(ctx, spec, exp_id, "multiclass", zcfg, rng, die_at=3)
    best = max(results, key=lambda r: r[0])
    bcfg, bname = best[1], best[2]
    # hand-picked follow-ups, notes written from the real best run
    fast = dict(bcfg, solver="sgd", learning_rate_init=20.0, momentum=0.9)
    _mlp_run(ctx, spec, "multiclass", fast, sp, rng, **kw,
             note=f"{bname} reached test_accuracy {fmt(best[0])} but took {best[3]['epochs_trained']} epochs; "
                  "trying sgd with a much larger learning rate (20) to converge faster")
    wide = dict(bcfg, hidden_layer_sizes=[1024, 1024], batch_size=8)
    _mlp_run(ctx, spec, "multiclass", wide, sp, rng, **kw,
             note=f"widening {bname}: hidden_layer_sizes {tuple(bcfg['hidden_layer_sizes'])} -> (1024, 1024), "
                  f"batch_size {bcfg['batch_size']} -> 8")
    for s in (1, 2):
        _mlp_run(ctx, spec, "multiclass", dict(bcfg, random_state=s), sp, rng, **kw,
                 note=f"same config as {bname}, random_state 0 -> {s} to see how much of its "
                      f"{fmt(best[0])} test_accuracy is seed luck")


ALL = [run_xgb_optuna, run_lgbm_optuna, run_logreg_optuna, run_sklearn_baselines, run_housing_mlp, run_digits_mlp]
