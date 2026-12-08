"""Small hand-made DuckDB fixture that follows CONTRACT.md (sync + digest tables).

Used by tests/test_server*.py and for quick manual checks:
    uv run python -m mlflow_agent_retrieval.server.fixture /tmp/fixture.duckdb
"""
from __future__ import annotations

import math
import sys
import uuid
from pathlib import Path

import duckdb
import numpy as np

SCHEMA = """
CREATE TABLE runs(run_id VARCHAR PRIMARY KEY, experiment_id VARCHAR, experiment_name VARCHAR,
    run_name VARCHAR, status VARCHAR, start_time TIMESTAMP, end_time TIMESTAMP,
    last_update_time BIGINT, parent_run_id VARCHAR, note VARCHAR, error_type VARCHAR,
    error_message VARCHAR);
CREATE TABLE params(run_id VARCHAR, key VARCHAR, value VARCHAR);
CREATE TABLE tags(run_id VARCHAR, key VARCHAR, value VARCHAR);
CREATE TABLE metric_history(run_id VARCHAR, key VARCHAR, step BIGINT, value DOUBLE, timestamp BIGINT);
CREATE TABLE metrics_latest(run_id VARCHAR, key VARCHAR, value DOUBLE, step BIGINT);
CREATE TABLE sync_state(experiment_id VARCHAR PRIMARY KEY, last_synced_update_time BIGINT,
    synced_at TIMESTAMP);
CREATE TABLE run_aliases(run_id VARCHAR PRIMARY KEY, alias VARCHAR UNIQUE);
CREATE TABLE run_features(run_id VARCHAR, metric VARCHAR, final DOUBLE, best DOUBLE,
    best_step BIGINT, n_steps BIGINT, tail_slope DOUBLE, first_nonfinite_step BIGINT);
CREATE TABLE run_tags_derived(run_id VARCHAR, tag VARCHAR, reason VARCHAR);
CREATE TABLE run_failures(run_id VARCHAR PRIMARY KEY, failure_class VARCHAR, evidence VARCHAR);
CREATE TABLE run_cards(run_id VARCHAR PRIMARY KEY, alias VARCHAR, card VARCHAR, n_tokens INTEGER);
CREATE TABLE experiment_memory(experiment_id VARCHAR PRIMARY KEY, summary VARCHAR,
    n_tokens INTEGER, updated_at TIMESTAMP);
"""

CONSTANT = {
    "imputation_strategy": "mean", "learning_rate_scheduler": "cosine_annealing",
    "loss": "cross_entropy_weighted", "network": "shapedmlpnet",
    "normalization_strategy": "standardize", "optimizer": "sgd",
    "cosine_annealing_T_max": "50", "cosine_annealing_eta_min": "0.0",
    "activation": "relu", "mlp_shape": "funnel",
}

# (experiment, overrides, status, failure_class, evidence/error, n_epochs, note)
EXPERIMENTS = [("1", "lcbench/toyA", 14), ("2", "lcbench/toyB", 6)]
SPECIAL = {
    # index within toyA -> spec
    3: dict(learning_rate=0.0030, batch_size=128, parent=2,
            note="retry of {parent} with the same config to check seed noise"),
    5: dict(learning_rate=0.5, status="FAILED", failure="nan_divergence", nan_at=6,
            error=("FloatingPointError", "loss became NaN at epoch 6")),
    6: dict(learning_rate=0.31, status="FAILED", failure="nan_divergence", nan_at=4,
            error=("FloatingPointError", "loss became NaN at epoch 4"),
            note="trying a much higher lr to speed up convergence (after cfg-1)"),
    8: dict(batch_size=512, max_units=1024, status="FAILED", failure="oom", n=1,
            error=("OutOfMemoryError", "CUDA out of memory: tried to allocate 2.1 GiB")),
    10: dict(status="KILLED", failure="time_limit", n=12,
             error=("TimeoutError", "wall clock limit of 1h exceeded")),
    12: dict(status="RUNNING", failure="stalled", n=8),
}


def _curve(final: float, n: int, rng, nan_at=None) -> list[float]:
    t = np.arange(n)
    y = final * (1 - np.exp(-(t + 1) / 3.0)) + rng.normal(0, 0.3, n)
    y = list(np.round(y, 4))
    if nan_at is not None:
        y = y[:nan_at] + [float("nan")] * (n - nan_at)
    return y


def build_fixture(path: str | Path) -> Path:
    path = Path(path)
    if path.exists():
        path.unlink()
    rng = np.random.default_rng(7)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    alias_n = 0
    uid = lambda: uuid.UUID(int=int(rng.integers(0, 2**63)) << 64 | int(rng.integers(0, 2**63))).hex
    for exp_id, exp_name, n_runs in EXPERIMENTS:
        ids = [uid() for _ in range(n_runs)]
        finals = []
        for i in range(n_runs):
            spec = SPECIAL.get(i, {}) if exp_name == "lcbench/toyA" else {}
            rid = ids[i]
            alias_n += 1
            alias = f"r{alias_n}"
            p = dict(CONSTANT)
            lr = spec.get("learning_rate", float(10 ** rng.uniform(-4, -1.3)))
            p.update(
                batch_size=str(spec.get("batch_size", int(rng.integers(16, 400)))),
                learning_rate=f"{lr:.6g}",
                momentum=f"{rng.uniform(0.1, 0.99):.6g}",
                weight_decay=f"{rng.uniform(1e-5, 0.1):.6g}",
                num_layers=str(int(rng.integers(1, 5))),
                max_units=str(spec.get("max_units", int(rng.integers(64, 1024)))),
                max_dropout=f"{rng.uniform(0, 1):.6g}",
            )
            if i == 3 and exp_name == "lcbench/toyA":  # near-duplicate of run 2
                prev = con.execute("select key, value from params where run_id=?", [ids[2]]).fetchall()
                p = dict(prev)
                lr = float(p["learning_rate"])
            status = spec.get("status", "FINISHED")
            n = spec.get("n", 20)
            # metric depends on lr: best near 3e-3, worse above 3e-2
            final = 92 - 6 * abs(math.log10(lr) + 2.5) - (15 if lr > 0.03 else 0) + rng.normal(0, 0.5)
            curve = _curve(final, n, rng, spec.get("nan_at"))
            parent = ids[spec["parent"]] if "parent" in spec else None
            note = spec.get("note")
            if note:
                note = note.format(parent=parent)
            etype, emsg = spec.get("error", (None, None))
            end = None if status == "RUNNING" else "2026-11-01 11:00:00"
            con.execute(
                "insert into runs values (?,?,?,?,?,?,?,?,?,?,?,?)",
                [rid, exp_id, exp_name, f"cfg-{i}", status, "2026-11-01 10:00:00", end,
                 1_700_000_000_000 + alias_n, parent, note, etype, emsg])
            for k, v in p.items():
                con.execute("insert into params values (?,?,?)", [rid, k, v])
            con.execute("insert into tags values (?,?,?)", [rid, "source.dataset", exp_name.split("/")[1]])
            if parent:
                con.execute("insert into tags values (?,?,?)", [rid, "lineage.parent", parent])
            metrics = {
                "val_accuracy": curve,
                "test_accuracy": [v - 0.4 if not math.isnan(v) else v for v in curve],
                "train_accuracy": [v + 2 if not math.isnan(v) else v for v in curve],
                "val_cross_entropy": [(100 - v) / 40 if not math.isnan(v) else v for v in curve],
                "loss": [(100 - v) / 45 if not math.isnan(v) else v for v in curve],
            }
            tags = []
            for key, vals in metrics.items():
                lower = key in ("val_cross_entropy", "loss")
                for s, v in enumerate(vals):
                    con.execute("insert into metric_history values (?,?,?,?,?)",
                                [rid, key, s, v, 1_700_000_000 + s])
                con.execute("insert into metrics_latest values (?,?,?,?)",
                            [rid, key, vals[-1], len(vals) - 1])
                fin = [(s, v) for s, v in enumerate(vals) if not math.isnan(v)]
                bs, bv = (min if lower else max)(fin, key=lambda t: t[1])
                first_nan = next((s for s, v in enumerate(vals) if math.isnan(v)), None)
                tail = np.array([v for _, v in fin[-5:]])
                slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) > 1 else 0.0
                last = None if math.isnan(vals[-1]) else vals[-1]  # NULL when non-finite
                con.execute("insert into run_features values (?,?,?,?,?,?,?,?)",
                            [rid, key, last, bv, bs, len(vals), slope, first_nan])
            if spec.get("nan_at"):
                tags.append(("diverged", f"val_accuracy NaN from step {spec['nan_at']}"))
            elif status == "RUNNING":
                tags.append(("stalled", f"no update after step {n - 1}"))
            elif n < 20:
                tags.append(("truncated", f"{n}/20 steps"))
            else:
                tags.append(("converged", f"tail slope {slope:.2g}") if abs(slope) < 0.2
                            else ("still_improving", f"tail slope {slope:.2g}"))
                tags.append(("plateau", f"within 0.5 of best from step {bs - 3}"))
            for t, why in tags:
                con.execute("insert into run_tags_derived values (?,?,?)", [rid, t, why])
            tags = [t for t, _ in tags]
            if spec.get("failure"):
                ev = emsg or "no metric update for 6h, no end time"
                con.execute("insert into run_failures values (?,?,?)", [rid, spec["failure"], ev])
            con.execute("insert into run_aliases values (?,?)", [rid, alias])
            fv = curve[-1]
            card = (f"{alias} cfg-{i} {status}: val_accuracy final {fv:.3g}, "
                    f"{n} epochs, lr {lr:.3g}; tags: {', '.join(tags)}.")
            if spec.get("failure"):
                card += f" Failure: {spec['failure']} ({ev})."
            con.execute("insert into run_cards values (?,?,?,?)", [rid, alias, card, len(card) // 4])
            finals.append(fv)
        summary = (f"{exp_name}: {n_runs} runs of an MLP on a toy tabular task. "
                   "learning_rate dominates: best near 3e-3, runs above 3e-2 lose ~15 points or diverge. "
                   "Other params matter little.")
        con.execute("insert into experiment_memory values (?,?,?,now())", [exp_id, summary, len(summary) // 4])
        con.execute("insert into sync_state values (?,?,now())", [exp_id, 1_700_000_000_100])
    con.close()
    return path


if __name__ == "__main__":
    print(build_fixture(sys.argv[1] if len(sys.argv) > 1 else "fixture.duckdb"))
