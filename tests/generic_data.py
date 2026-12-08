"""Synthetic non-LCBench mirror: sklearn/XGBoost-autolog style names, an Optuna-like study with nested
trials, final-value-only runs, MLflow default run names (one duplicated), pruned and untagged failures.
Shared by tests/test_digest_generic.py and tests/test_server_generic.py."""
from __future__ import annotations

from datetime import datetime, timedelta

import duckdb
import numpy as np

SCHEMA = """
CREATE TABLE runs(run_id VARCHAR PRIMARY KEY, experiment_id VARCHAR, experiment_name VARCHAR, run_name VARCHAR,
     status VARCHAR, start_time TIMESTAMP, end_time TIMESTAMP, last_update_time BIGINT,
     parent_run_id VARCHAR, note VARCHAR, error_type VARCHAR, error_message VARCHAR);
CREATE TABLE params(run_id VARCHAR, key VARCHAR, value VARCHAR);
CREATE TABLE tags(run_id VARCHAR, key VARCHAR, value VARCHAR);
CREATE TABLE metric_history(run_id VARCHAR, key VARCHAR, step BIGINT, value DOUBLE, timestamp BIGINT);
CREATE TABLE metrics_latest(run_id VARCHAR, key VARCHAR, value DOUBLE, step BIGINT);
CREATE TABLE sync_state(experiment_id VARCHAR PRIMARY KEY, last_synced_update_time BIGINT, synced_at TIMESTAMP);
CREATE TABLE experiment_tags(experiment_id VARCHAR, key VARCHAR, value VARCHAR);
"""
T0 = datetime(2026, 3, 1)
ADJ = ["brave", "calm", "eager", "fancy", "gentle", "happy", "jolly", "kind", "lively", "merry", "nice",
       "proud", "silly", "witty", "zany", "bold", "clever", "daring", "fierce", "grand", "honest", "keen"]
ANIMALS = ["owl", "fox", "cat", "elk", "ram", "yak", "eel", "bee", "ant", "doe", "hen", "pig"]


class Mirror:
    def __init__(self, path=":memory:"):
        self.con = duckdb.connect(str(path))
        self.con.execute(SCHEMA)
        self.k = 0
        self.ids: dict[str, str] = {}

    def add(self, key, exp, name, metrics, params=None, status="FINISHED", tags=None, err=None, minutes=5.0):
        """metrics: name -> list of values (index = step) or a float (single final value at step 0)."""
        self.k += 1
        rid = f"{self.k:032x}"
        start = T0 + timedelta(minutes=10 * self.k)
        end = None if status == "RUNNING" else start + timedelta(minutes=minutes)
        ms = int(start.timestamp() * 1000)
        et, em = err or (None, None)
        self.con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                         [rid, exp[0], exp[1], name, status, start, end, ms + int(minutes * 60000), None, None, et, em])
        for k, v in (params or {}).items():
            self.con.execute("INSERT INTO params VALUES (?,?,?)", [rid, k, str(v)])
        for k, v in (tags or {}).items():
            self.con.execute("INSERT INTO tags VALUES (?,?,?)", [rid, k, v])
        for m, vals in metrics.items():
            vals = [vals] if isinstance(vals, (int, float)) else list(vals)
            for s, v in enumerate(vals):
                self.con.execute("INSERT INTO metric_history VALUES (?,?,?,?,?)", [rid, m, s, float(v), ms + 1000 * s])
            self.con.execute("INSERT INTO metrics_latest VALUES (?,?,?,?)", [rid, m, float(vals[-1]), len(vals) - 1])
        self.ids[key] = rid
        return rid


REG = ("10", "house-prices-xgb")
CLS = ("11", "churn-sklearn")
ODD = ("12", "custom-metrics")


def build(path=":memory:") -> Mirror:
    rng = np.random.default_rng(3)
    m = Mirror(path)
    # ---- regression study: parent + 14 XGBoost trials (boosting-round curves) + 1 pruned + 1 crash
    parent = m.add("study", REG, "optuna-study-xgb", {}, params={"n_trials": 16, "sampler": "TPE"})
    names = iter(f"{a}-{b}-{i}" for i, (a, b) in enumerate(zip(ADJ, ANIMALS * 2)))
    for i in range(14):
        lr = float(10 ** rng.uniform(-2.5, -0.5))
        depth = int(rng.integers(2, 10))
        final = 0.30 + 0.25 * abs(np.log10(lr) + 1.3) + rng.normal(0, 0.01)
        n = int(rng.integers(40, 80))  # early stopping: different lengths, all FINISHED
        steps = np.arange(n)
        val = final + 0.8 * np.exp(-steps / 8) + rng.normal(0, 0.003, n)
        tr = val - 0.05 - 0.002 * steps
        m.add(f"t{i}", REG, next(names), {"validation_0-rmse": val, "training_rmse": tr, "val_rmse": float(val[-1]),
                                          "training_r2_score": float(0.9 - final / 3)},
              params={"learning_rate": f"{lr:.4g}", "max_depth": depth, "n_estimators": n},
              tags={"mlflow.parentRunId": parent, "direction": "MINIMIZE", "state": "COMPLETE"})
    m.add("pruned", REG, "silly-yak-99", {"validation_0-rmse": [1.5, 1.4, 1.38], "training_rmse": [1.4, 1.3, 1.2]},
          params={"learning_rate": "0.5", "max_depth": 9, "n_estimators": 3}, status="KILLED",
          tags={"mlflow.parentRunId": parent, "state": "PRUNED"})
    m.add("reg_crash", REG, "zany-eel-7", {}, params={"learning_rate": "0.01", "max_depth": 4},
          status="FAILED", tags={"mlflow.parentRunId": parent})
    m.add("reg_killed", REG, "bold-ant-8", {"validation_0-rmse": [1.2, 1.1]}, params={"learning_rate": "0.02",
                                                                                     "max_depth": 3},
          status="KILLED", tags={"mlflow.parentRunId": parent}, minutes=0.5)
    # ---- classification: sklearn autolog, final values only (step 0), duplicated default run names
    for i in range(10):
        c = float(10 ** rng.uniform(-2, 2))
        acc = 0.80 + 0.04 * np.tanh(np.log10(c)) + rng.normal(0, 0.005)
        name = "clever-cat-1" if i in (0, 1) else f"{ADJ[i]}-{ANIMALS[i]}-{100 + i}"
        m.add(f"c{i}", CLS, name, {"training_score": acc + 0.05, "training_accuracy_score": acc + 0.05,
                                   "training_log_loss": 0.4 - acc / 4, "validation_0-logloss": 0.45 - acc / 4,
                                   "accuracy_score_X_test": acc, "system/cpu_utilization_percentage": 40.0},
              params={"C": f"{c:.3g}", "penalty": "l2" if i % 2 else "l1"})
    m.add("cls_oom", CLS, "keen-hen-5", {}, params={"C": "1", "penalty": "l2"}, status="FAILED",
          tags={"exception": "MemoryError: Unable to allocate 12.0 GiB for an array"})
    # ---- unknown metric names: no direction can be inferred
    for i in range(4):
        m.add(f"u{i}", ODD, f"run-{i}", {"wobble": float(i), "zorp": float(10 - i)}, params={"alpha": i})
    return m
