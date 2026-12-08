"""Time-series forecasting dataset: REAL models trained on M4 Hourly, logged to MLflow.

Two experiments, both with the plain fluent MLflow API a forecasting team would use:

* ``forecast/m4-hourly-backtest``: rolling-origin backtests. One parent run per (model, config),
  one nested child run per fold (``mlflow.parentRunId``). Children log per-horizon metrics
  (``mape_h1`` ... ``mae_h48``), overall ``smape``/``mase``/``mae``/``rmse`` and a
  ``smape_by_horizon`` curve whose MLflow *step is the forecast horizon*, not a training step.
  Parents log the fold means. Real failures happen here: ARIMA with convergence warnings
  promoted to errors, ETS with a weekly season on a 10-day training window, LightGBM with an
  invalid ``num_leaves``, and an over-budget ARIMA backtest killed between folds.
* ``forecast/m4-hourly-per-series``: one small run per (series, model), final metrics only,
  tagged ``series_id``.

Models: seasonal naive, ETS (statsmodels Holt-Winters), ARIMA with Fourier exogenous terms
(statsmodels), ridge on Fourier terms (scikit-learn), LightGBM on lag features (recursive).
statsmodels and lightgbm are optional imports: run with ``uv run --with statsmodels --with lightgbm``.
"""
from __future__ import annotations

import math
import multiprocessing
import os
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from .domain_common import create_experiment, prepare_store, write_ground_truth  # noqa: E402

H = 48  # M4 Hourly forecast horizon
HORIZONS = (1, 6, 12, 24, 48)
SEASON = 24
M4_URL = "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/{0}/Hourly-{1}.csv"
EXP_BACKTEST = "forecast/m4-hourly-backtest"
EXP_PER_SERIES = "forecast/m4-hourly-per-series"


# ----------------------------------------------------------------------------- data


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https URL)
            dest.write_bytes(r.read())
    return dest


def load_m4_hourly(cache: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """series_id -> (train, test) from the official M4 Hourly csv files (2.4 MB, cached)."""
    tr = pd.read_csv(_download(M4_URL.format("Train", "train"), cache / "Hourly-train.csv"), index_col=0)
    te = pd.read_csv(_download(M4_URL.format("Test", "test"), cache / "Hourly-test.csv"), index_col=0)
    return {sid: (tr.loc[sid].dropna().to_numpy(float), te.loc[sid].dropna().to_numpy(float))
            for sid in tr.index}


def synthetic_series(n: int, seed: int = 0, length: int = 700) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Offline stand-in for tests: daily + weekly seasonality, trend and noise."""
    rng = np.random.default_rng(seed)
    out = {}
    t = np.arange(length + H)
    for i in range(n):
        lvl = rng.uniform(50, 5000)
        y = lvl * (1 + 0.3 * np.sin(2 * np.pi * t / 24 + rng.uniform(0, 6))
                   + 0.1 * np.sin(2 * np.pi * t / 168) + 0.0002 * t + 0.05 * rng.standard_normal(len(t)))
        out[f"S{i + 1}"] = (np.abs(y[:length]) + 1, np.abs(y[length:]) + 1)
    return out


def pick_series(all_series: dict, n: int, offset: int = 0) -> list[str]:
    """Deterministic spread over the id range (mixes the 700- and 960-point series)."""
    ids = sorted(all_series, key=lambda s: (len(s), s))
    step = max(1, len(ids) // n)
    return [ids[(offset + i * step) % len(ids)] for i in range(n)]


# ----------------------------------------------------------------------------- models


def fourier(t: np.ndarray, period: float, k: int) -> np.ndarray:
    if k <= 0:
        return np.empty((len(t), 0))
    cols = []
    for j in range(1, k + 1):
        cols += [np.sin(2 * np.pi * j * t / period), np.cos(2 * np.pi * j * t / period)]
    return np.column_stack(cols)


def _window(y: np.ndarray, cfg: dict) -> np.ndarray:
    w = cfg.get("train_window")
    return y[-int(w):] if w else y


def fc_snaive(y, h, cfg):
    s = int(cfg["season_length"])
    return np.tile(y[-s:], math.ceil(h / s) + 1)[:h]


def fc_ets(y, h, cfg):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = _window(y, cfg)
    m = ExponentialSmoothing(y, trend=cfg.get("trend") or None, damped_trend=bool(cfg.get("damped")),
                             seasonal=cfg.get("seasonal", "add"), seasonal_periods=int(cfg["season_length"]),
                             initialization_method="heuristic").fit()
    return m.forecast(h)


def fc_arima(y, h, cfg):
    from statsmodels.tsa.arima.model import ARIMA
    y = _window(y, cfg)
    k = int(cfg.get("fourier_k", 0))
    t = np.arange(len(y) + h)
    x = np.column_stack([fourier(t, 24, k), fourier(t, 168, int(cfg.get("fourier_k_weekly", 0)))])
    exog, exog_f = (x[:len(y)], x[len(y):]) if x.shape[1] else (None, None)
    m = ARIMA(y, order=tuple(cfg["order"]), exog=exog).fit(method_kwargs={"maxiter": int(cfg.get("maxiter", 50))})
    return m.forecast(h, exog=exog_f)


def fc_ridge(y, h, cfg):
    from sklearn.linear_model import Ridge
    y = _window(y, cfg)
    t = np.arange(len(y) + h)
    x = np.column_stack([t / len(y), fourier(t, 24, int(cfg["fourier_k"])),
                         fourier(t, 168, int(cfg.get("fourier_k_weekly", 0)))])
    m = Ridge(alpha=float(cfg["alpha"])).fit(x[:len(y)], y)
    return m.predict(x[len(y):])


def fc_lgbm(y, h, cfg):
    import lightgbm as lgb
    y = _window(y, cfg)
    lags = list(range(1, int(cfg["max_lag"]) + 1)) if cfg.get("max_lag") else []
    lags += [int(x) for x in cfg.get("extra_lags", [])]
    scale = float(np.mean(np.abs(y[-168:]))) or 1.0
    z = y / scale
    L = max(lags)
    rows = np.array([[z[i - l] for l in lags] + [i % 24, (i // 24) % 7] for i in range(L, len(z))])
    params = {"objective": cfg.get("objective", "l2"), "num_leaves": int(cfg["num_leaves"]),
              "learning_rate": float(cfg["learning_rate"]), "min_data_in_leaf": int(cfg.get("min_data_in_leaf", 20)),
              "num_threads": 1, "verbose": -1, "seed": 0}
    booster = lgb.train(params, lgb.Dataset(rows, z[L:]), num_boost_round=int(cfg["n_estimators"]))
    hist = list(z)
    out = []
    for j in range(h):
        i = len(hist)
        feat = [hist[i - l] for l in lags] + [i % 24, (i // 24) % 7]
        p = float(booster.predict(np.array([feat]))[0])
        hist.append(p)
        out.append(p * scale)
    return np.array(out)


FORECASTERS = {"seasonal_naive": fc_snaive, "ets": fc_ets, "arima": fc_arima, "ridge_fourier": fc_ridge,
               "lightgbm": fc_lgbm}
NEEDS = {"ets": "statsmodels", "arima": "statsmodels", "lightgbm": "lightgbm"}


def available(model: str) -> bool:
    mod = NEEDS.get(model)
    if mod is None:
        return True
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


def fit_predict(task):
    """Worker: (model, cfg, y_train, h) -> (forecast, n_convergence_warnings, seconds). Raises on real errors."""
    model, cfg, y, h = task
    from warnings import catch_warnings, simplefilter
    t0 = time.perf_counter()
    with catch_warnings(record=True) as w:
        simplefilter("always")
        if cfg.get("strict_convergence"):
            from statsmodels.tools.sm_exceptions import ConvergenceWarning
            simplefilter("error", ConvergenceWarning)
        yhat = np.asarray(FORECASTERS[model](y, h, cfg), dtype=float)
    nconv = sum("converge" in str(x.message).lower() for x in w)
    return yhat, nconv, time.perf_counter() - t0


# ----------------------------------------------------------------------------- metrics


def forecast_metrics(ys: list[np.ndarray], yhats: list[np.ndarray], trains: list[np.ndarray]) -> tuple[dict, np.ndarray]:
    """Pooled metrics over series. Returns (metrics, smape per horizon 1..H)."""
    Y, F = np.vstack(ys), np.vstack(yhats)
    E = np.abs(Y - F)
    with np.errstate(divide="ignore", invalid="ignore"):
        ape = 100 * E / np.abs(Y)
        sm = 200 * E / (np.abs(Y) + np.abs(F))
    scale = np.array([np.mean(np.abs(tr[SEASON:] - tr[:-SEASON])) for tr in trains])
    out = {}
    for h in HORIZONS:
        if h <= Y.shape[1]:
            out[f"mape_h{h}"] = float(np.mean(ape[:, h - 1]))
            out[f"mae_h{h}"] = float(np.mean(E[:, h - 1]))
    out["smape"] = float(np.mean(sm))
    out["mase"] = float(np.mean(E.mean(axis=1) / scale))
    out["mape"] = float(np.mean(ape))
    out["mae"] = float(np.mean(E))
    out["rmse"] = float(np.sqrt(np.mean((Y - F) ** 2)))
    return out, sm.mean(axis=0)


# ----------------------------------------------------------------------------- configs


@dataclass
class BTConfig:
    name: str  # run name of the parent
    model: str
    cfg: dict
    note: str | None = None
    baseline: str | None = None  # config this one changes (note gets the measured delta)
    budget_s: float | None = None  # wall-clock budget for the whole backtest -> KILLED between folds
    error_tags: bool = True  # on failure: write error.type / error.message tags on the parent


BACKTEST = [
    BTConfig("snaive-24", "seasonal_naive", {"season_length": 24}),
    BTConfig("snaive-168", "seasonal_naive", {"season_length": 168}, baseline="snaive-24",
             note="Weekly seasonal naive instead of daily: same hour last week should beat same hour "
                  "yesterday on the series with weekday/weekend patterns."),
    BTConfig("ets-a-24", "ets", {"trend": None, "seasonal": "add", "season_length": 24, "train_window": 504}),
    BTConfig("ets-ad-24", "ets", {"trend": "add", "damped": True, "seasonal": "add", "season_length": 24,
                                  "train_window": 504}, baseline="ets-a-24",
             note="Adds a damped additive trend to ETS(A,N,A); 3-week window unchanged."),
    BTConfig("ets-a-168-w240", "ets", {"trend": None, "seasonal": "add", "season_length": 168, "train_window": 240},
             note="Weekly season with only the last 10 days of history, to react faster to level shifts.",
             error_tags=False),
    BTConfig("arima-212-f3", "arima", {"order": [2, 1, 2], "fourier_k": 3, "train_window": 504}),
    BTConfig("arima-513-f6-strict", "arima", {"order": [5, 1, 3], "fourier_k": 6, "fourier_k_weekly": 2,
                                              "train_window": 504, "maxiter": 50, "strict_convergence": True},
             baseline="arima-212-f3",
             note="Bigger ARMA order + weekly harmonics. Strict mode: treat ConvergenceWarning as an error "
                  "so we never report a forecast from a non-converged fit."),
    BTConfig("arima-814-f6-full", "arima", {"order": [8, 1, 4], "fourier_k": 6, "fourier_k_weekly": 3,
                                            "train_window": None, "maxiter": 200}, budget_s=25.0,
             note="Full history, order (8,1,4), 200 iterations. Budget 25 s for the whole backtest."),
    BTConfig("ridge-f4", "ridge_fourier", {"fourier_k": 4, "alpha": 1.0, "train_window": 336}),
    BTConfig("ridge-f8-w3", "ridge_fourier", {"fourier_k": 8, "fourier_k_weekly": 3, "alpha": 1.0,
                                              "train_window": 336}, baseline="ridge-f4",
             note="More daily harmonics (4 -> 8) and 3 weekly harmonics, same 2-week window."),
    BTConfig("ridge-f8-w3-a10", "ridge_fourier", {"fourier_k": 8, "fourier_k_weekly": 3, "alpha": 10.0,
                                                  "train_window": 336}, baseline="ridge-f8-w3",
             note="Same features, alpha 1 -> 10 to shrink the weekly terms."),
    BTConfig("lgbm-lags24", "lightgbm", {"max_lag": 24, "num_leaves": 31, "learning_rate": 0.05,
                                         "n_estimators": 200}),
    BTConfig("lgbm-lags24+168", "lightgbm", {"max_lag": 24, "extra_lags": [168], "num_leaves": 31,
                                             "learning_rate": 0.05, "n_estimators": 200}, baseline="lgbm-lags24",
             note="Adds lag 168 (same hour last week) to lags 1..24."),
    BTConfig("lgbm-lags24+168-nl63", "lightgbm", {"max_lag": 24, "extra_lags": [168], "num_leaves": 63,
                                                  "learning_rate": 0.03, "n_estimators": 300},
             baseline="lgbm-lags24+168", note="Bigger trees (31 -> 63 leaves), lr 0.05 -> 0.03, 300 rounds."),
    BTConfig("lgbm-stumps", "lightgbm", {"max_lag": 24, "num_leaves": 1, "learning_rate": 0.1,
                                         "n_estimators": 500},
             note="Stumps + more rounds as a low-variance variant."),
]

PER_SERIES = [
    ("seasonal_naive", {"season_length": 24}),
    ("ets", {"trend": "add", "damped": True, "seasonal": "add", "season_length": 24, "train_window": 504}),
    ("arima", {"order": [2, 1, 2], "fourier_k": 3, "train_window": 504}),
    ("ridge_fourier", {"fourier_k": 8, "fourier_k_weekly": 3, "alpha": 1.0, "train_window": 336}),
    ("lightgbm", {"max_lag": 24, "extra_lags": [168], "num_leaves": 31, "learning_rate": 0.05,
                  "n_estimators": 200}),
]


def flat_params(model: str, cfg: dict) -> dict[str, str]:
    p = {"model": model}
    for k, v in cfg.items():
        p[k] = ",".join(map(str, v)) if isinstance(v, (list, tuple)) else ("None" if v is None else v)
    return p


# ----------------------------------------------------------------------------- generation


@dataclass
class Result:
    gt: list[dict] = field(default_factory=list)
    counts: dict = field(default_factory=dict)


def _exc_text(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ''}"[:500]


def run_backtest(pool, series: dict, ids: list[str], n_folds: int, configs: list[BTConfig], res: Result) -> None:
    exp = mlflow.set_experiment(EXP_BACKTEST)
    MlflowClient().set_experiment_tag(exp.experiment_id, "mlflow.note.content",
                                      f"Rolling-origin backtest on {len(ids)} M4 Hourly series, {n_folds} folds, "
                                      f"horizon {H}h. Child runs = folds.")
    done: dict[str, float] = {}
    for c in configs:
        if not available(c.model):
            print(f"  skip {c.name}: {NEEDS[c.model]} not installed")
            continue
        t0 = time.perf_counter()
        children, status, cause, err = [], "FINISHED", None, None
        parent = mlflow.start_run(run_name=c.name)
        mlflow.log_params({**flat_params(c.model, c.cfg), "n_folds": n_folds, "horizon": H, "n_series": len(ids),
                           "fold_step": H})
        mlflow.set_tags({"model_family": c.model, "backtest.kind": "rolling_origin"})
        if c.note:
            mlflow.set_tag("mlflow.note.content", c.note)
        fold_metrics = []
        try:
            for k in range(n_folds):
                if c.budget_s and time.perf_counter() - t0 > c.budget_s:
                    status, cause = "KILLED", f"backtest budget {c.budget_s:.0f}s exceeded after {k} folds"
                    break
                cut_back = H * (n_folds - k)
                with mlflow.start_run(run_name=f"fold-{k}", nested=True) as child:
                    children.append(child.info.run_id)
                    mlflow.log_params({"fold": k, "cutoff_from_end": cut_back, "model": c.model})
                    trains = [series[s][0][:-cut_back] for s in ids]
                    actual = [series[s][0][-cut_back:][:H] for s in ids]
                    try:
                        outs = list(pool.map(fit_predict, [(c.model, c.cfg, tr, H) for tr in trains]))
                    except Exception as e:
                        err = e
                        mlflow.set_tags({"error.type": type(e).__name__, "error.message": _exc_text(e)}
                                        if not c.error_tags else {})
                        raise
                    m, by_h = forecast_metrics(actual, [o[0] for o in outs], trains)
                    m["fit_seconds"] = float(sum(o[2] for o in outs))
                    nconv = sum(o[1] for o in outs)
                    if nconv:
                        mlflow.set_tag("fit.convergence_warnings", str(nconv))
                    mlflow.log_metrics(m)
                    for h, v in enumerate(by_h, start=1):
                        mlflow.log_metric("smape_by_horizon", float(v), step=h)
                    fold_metrics.append(m)
        except Exception as e:
            status, err = "FAILED", e
            cause = _exc_text(e)
        if fold_metrics:
            mean = {k: float(np.mean([f[k] for f in fold_metrics])) for k in fold_metrics[0]}
            mean["smape_fold_std"] = float(np.std([f["smape"] for f in fold_metrics]))
            mlflow.log_metrics(mean)
            mlflow.log_metric("folds_completed", len(fold_metrics))
            if status == "FINISHED":
                done[c.name] = mean["smape"]
        if status == "FAILED" and c.error_tags:
            mlflow.set_tags({"error.type": type(err).__name__, "error.message": _exc_text(err)})
        if c.note and c.baseline in done and c.name in done:
            d = done[c.name] - done[c.baseline]
            mlflow.set_tag("mlflow.note.content", c.note + f" Result: smape {done[c.name]:.2f} vs "
                           f"{done[c.baseline]:.2f} for {c.baseline} ({'better' if d < 0 else 'worse'}).")
        mlflow.end_run(status)
        rid = parent.info.run_id
        print(f"  {c.name}: {status} {len(children)} folds {time.perf_counter() - t0:.1f}s")
        res.gt.append({"kind": "structure", "experiment_name": EXP_BACKTEST, "run_id": rid, "run_name": c.name,
                       "status": status, "cause": "backtest_parent",
                       "details": {"model": c.model, "config": c.cfg, "children": children, "n_folds": n_folds}})
        if status != "FINISHED":
            res.gt.append({"kind": "run", "experiment_name": EXP_BACKTEST, "run_id": rid, "run_name": c.name,
                           "status": status, "cause": cause,
                           "details": {"error_tags": c.error_tags and status == "FAILED",
                                       "failed_child": children[-1] if status == "FAILED" and children else None}})
            if status == "FAILED" and children:
                res.gt.append({"kind": "run", "experiment_name": EXP_BACKTEST, "run_id": children[-1],
                               "run_name": f"fold-{len(children) - 1}", "status": "FAILED", "cause": cause,
                               "details": {"error_tags": not c.error_tags, "parent": rid}})


def run_per_series(pool, series: dict, ids: list[str], res: Result) -> None:
    exp = mlflow.set_experiment(EXP_PER_SERIES)
    MlflowClient().set_experiment_tag(exp.experiment_id, "mlflow.note.content",
                                      "One run per (series, model) on the official M4 Hourly holdout (48h).")
    models = [(m, c) for m, c in PER_SERIES if available(m)]
    tasks = [(m, c, series[s][0], H) for s in ids for m, c in models]
    keys = [(s, m, c) for s in ids for m, c in models]
    # fit in parallel, log sequentially (each run is short and final-metrics-only)
    futs = [pool.submit(fit_predict, t) for t in tasks]
    for (sid, m, c), fut in zip(keys, futs):
        with mlflow.start_run() as r:  # MLflow default run names here
            mlflow.log_params(flat_params(m, c))
            mlflow.set_tags({"series_id": sid, "model_family": m, "m4.frequency": "hourly"})
            try:
                yhat, nconv, secs = fut.result()
            except Exception as e:  # noqa: BLE001 - real fit errors: logged, run FAILED
                mlflow.set_tags({"error.type": type(e).__name__, "error.message": _exc_text(e)})
                res.gt.append({"kind": "run", "experiment_name": EXP_PER_SERIES, "run_id": r.info.run_id,
                               "run_name": r.info.run_name, "status": "FAILED", "cause": _exc_text(e),
                               "details": {"series_id": sid, "model": m}})
                mlflow.end_run("FAILED")
                continue
            met, _ = forecast_metrics([series[sid][1]], [yhat], [series[sid][0]])
            # final metrics only; per-horizon errors of a single series are too noisy to log
            met = {k: met[k] for k in ("smape", "mase", "mape", "mae", "rmse")}
            met["fit_seconds"] = secs
            mlflow.log_metrics(met)
            if nconv:
                mlflow.set_tag("fit.convergence_warnings", str(nconv))


def generate(out_dir: Path, *, small: bool = False, source: str = "m4", reset: bool = False,
             workers: int = 2, tracking_uri: str | None = None) -> Result:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    uri = prepare_store(out_dir, tracking_uri, reset=reset, dataset="timeseries")
    mlflow.set_tracking_uri(uri)
    # create experiments with a per-dataset artifact root
    client = MlflowClient(uri)
    for name in (EXP_BACKTEST, EXP_PER_SERIES):
        create_experiment(client, uri, name, {"dataset": "m4-hourly" if source == "m4" else "synthetic",
                                              "dataset.simulated": "false"})
    series = load_m4_hourly(out_dir / "raw") if source == "m4" else synthetic_series(40)
    n_bt, n_folds, n_ps = (4, 2, 6) if small else (12, 4, 80)
    configs = BACKTEST
    if small:
        keep = {"snaive-24", "snaive-168", "ets-a-168-w240", "ridge-f4", "ridge-f8-w3", "lgbm-stumps",
                "arima-212-f3"}
        configs = [c for c in BACKTEST if c.name in keep]
    bt_ids = pick_series(series, n_bt)
    ps_ids = pick_series(series, n_ps, offset=3)
    res = Result()
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("forkserver")) as pool:
        run_backtest(pool, series, bt_ids, n_folds, configs, res)
        run_per_series(pool, series, ps_ids, res)
    res.gt += [
        {"kind": "experiment", "experiment_name": EXP_BACKTEST, "cause": "primary_metric",
         "details": {"metric": "smape", "direction": "min", "also_reported": ["mase", "mape_h1", "mape_h24", "mape_h48"],
                     "unit": "parent run = fold mean; child run = one fold", "series": bt_ids}},
        {"kind": "experiment", "experiment_name": EXP_PER_SERIES, "cause": "primary_metric",
         "details": {"metric": "mase", "direction": "min", "group_by": "series_id tag",
                     "series": ps_ids}},
    ]
    write_ground_truth(out_dir, res.gt)
    runs = mlflow.search_runs(search_all_experiments=True)
    res.counts = {"runs": len(runs), "seconds": round(time.perf_counter() - t0, 1),
                  **runs["status"].value_counts().to_dict()}
    return res
