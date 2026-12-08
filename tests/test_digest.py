"""Digest tests on small hand-built DuckDB fixtures (no dependency on the real dataset)."""
from __future__ import annotations
import re

from datetime import datetime, timedelta, timezone

import duckdb
import numpy as np
import pytest

from mlflow_agent_retrieval.digest import run_digest
from mlflow_agent_retrieval.digest.features import curve_features
from mlflow_agent_retrieval.digest.fmt import n_tokens, sig

SCHEMA = """
CREATE TABLE runs(run_id VARCHAR PRIMARY KEY, experiment_id VARCHAR, experiment_name VARCHAR, run_name VARCHAR,
     status VARCHAR, start_time TIMESTAMP, end_time TIMESTAMP, last_update_time BIGINT,
     parent_run_id VARCHAR, note VARCHAR, error_type VARCHAR, error_message VARCHAR);
CREATE TABLE params(run_id VARCHAR, key VARCHAR, value VARCHAR);
CREATE TABLE tags(run_id VARCHAR, key VARCHAR, value VARCHAR);
CREATE TABLE metric_history(run_id VARCHAR, key VARCHAR, step BIGINT, value DOUBLE, timestamp BIGINT);
CREATE TABLE metrics_latest(run_id VARCHAR, key VARCHAR, value DOUBLE, step BIGINT);
"""

T0 = datetime(2026, 1, 1)
EPOCH_S = 10  # seconds per epoch
N = 52


def _conv(s, rng, top=88.0, tau=6.0, noise=0.15):
    return 50 + (top - 50) * (1 - np.exp(-s / tau)) + rng.normal(0, noise, len(s))


class Builder:
    def __init__(self):
        self.con = duckdb.connect(":memory:")
        self.con.execute(SCHEMA)
        self.k = 0

    def add(self, name, status="FINISHED", n=N, va=None, vce=None, ta=None, loss=None, params=None,
            parent=None, note=None, err=None, start_offset_h=None, exp="e1", running_end=False, tags=None):
        self.k += 1
        rid = f"{name}-{self.k:04d}-uuid"
        start = T0 + timedelta(hours=self.k if start_offset_h is None else start_offset_h)
        s = np.arange(n)
        end = None if status == "RUNNING" else start + timedelta(seconds=EPOCH_S * max(n - 1, 0) + 5)
        last_ms = int((start + timedelta(seconds=EPOCH_S * max(n - 1, 0))).replace(tzinfo=timezone.utc).timestamp() * 1000)
        et, em = err if err else (None, None)
        self.con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                         [rid, exp, f"lcbench/{exp}", name, status, start, end, last_ms, parent, note, et, em])
        p = {"learning_rate": "0.001", "batch_size": "64", "momentum": "0.9", "optimizer": "sgd"}
        p.update(params or {})
        for k, v in p.items():
            self.con.execute("INSERT INTO params VALUES (?,?,?)", [rid, k, str(v)])
        for k, v in (tags or {}).items():
            self.con.execute("INSERT INTO tags VALUES (?,?,?)", [rid, k, v])
        rng = np.random.default_rng(self.k)
        curves = {
            "val_accuracy": va(s, rng) if va else _conv(s, rng),
            "val_cross_entropy": vce(s, rng) if vce else 0.3 + 0.4 * np.exp(-s / 6),
            "train_accuracy": ta(s, rng) if ta else _conv(s, rng, top=89.0),
            "loss": loss(s, rng) if loss else 0.25 + 0.45 * np.exp(-s / 6),
        }
        start_ms = int(start.replace(tzinfo=timezone.utc).timestamp() * 1000)
        rows = []
        for k, v in curves.items():
            for st, val in zip(s, v):
                rows.append((rid, k, int(st), float(val), start_ms + int(st) * EPOCH_S * 1000))
        if rows:
            self.con.executemany("INSERT INTO metric_history VALUES (?,?,?,?,?)", rows)
            for k, v in curves.items():
                self.con.execute("INSERT INTO metrics_latest VALUES (?,?,?,?)", [rid, k, float(v[-1]), int(s[-1])])
        return rid


def build_standard():
    b = Builder()
    ids = {}
    for i, (lr, bs) in enumerate([(0.001, 64), (0.003, 32), (0.01, 128), (0.0003, 64), (0.002, 96),
                                  (0.005, 48), (0.0007, 80), (0.004, 112), (0.0015, 72), (0.006, 56)]):
        ids[f"ok{i}"] = b.add(f"ok{i}", params={"learning_rate": lr, "batch_size": bs, "momentum": 0.9},
                              va=lambda s, r, top=85 + i * 0.5: _conv(s, r, top=top))
    ids["overfit"] = b.add(
        "overfit", params={"learning_rate": 0.02, "batch_size": 64},
        va=lambda s, r: np.where(s < 15, _conv(s, r), 87 - 0.12 * (s - 15)),
        vce=lambda s, r: np.where(s < 15, 0.3 + 0.4 * np.exp(-s / 6), 0.33 + 0.02 * (s - 15)),
        ta=lambda s, r: 50 + 49 * (1 - np.exp(-s / 6)))
    ids["nan"] = b.add(
        "nan", status="FAILED", n=25, params={"learning_rate": 0.09, "batch_size": 64},
        loss=lambda s, r: np.where(s < 20, 0.6 * np.exp(-s / 6) + 0.1 * s / 10, np.nan),
        vce=lambda s, r: np.where(s < 20, 0.3 + 0.4 * np.exp(-s / 6), np.nan))
    ids["killed"] = b.add("killed", status="KILLED", n=30, params={"learning_rate": 0.002, "batch_size": 64})
    ids["stalled"] = b.add("stalled", status="RUNNING", n=12, params={"learning_rate": 0.001, "batch_size": 64},
                           start_offset_h=2.5)
    ids["oom_untagged"] = b.add("oom_untagged", status="FAILED", n=1, params={"learning_rate": 0.001, "batch_size": 512})
    ids["oom_tagged"] = b.add("oom_tagged", status="FAILED", n=3, params={"learning_rate": 0.001, "batch_size": 480},
                              err=("RuntimeError", "CUDA out of memory. Tried to allocate 2.00 GiB"))
    ids["crash"] = b.add("crash", status="FAILED", n=8, params={"learning_rate": 0.001, "batch_size": 64},
                         err=("RuntimeError", "CUDA error: an illegal memory access was encountered"))
    ids["improving"] = b.add("improving", params={"learning_rate": 0.0001, "batch_size": 64},
                             va=lambda s, r: 50 + 0.6 * s + r.normal(0, 0.1, len(s)),
                             ta=lambda s, r: 50 + 0.6 * s)
    ids["unstable"] = b.add("unstable", params={"learning_rate": 0.05, "batch_size": 64},
                            va=lambda s, r: _conv(s, r, noise=4.0))
    ids["minor_child"] = b.add("minor_child", params={"learning_rate": 0.0011, "batch_size": 64, "momentum": 0.9},
                               parent=ids["ok0"], note="tiny lr nudge")
    ids["child"] = b.add("child", params={"learning_rate": 0.0005, "batch_size": 64, "momentum": 0.9},
                         parent=ids["ok0"], note="halving the learning rate to see if the plateau after epoch twenty goes away for good")
    return b.con, ids


@pytest.fixture()
def digested():
    con, ids = build_standard()
    run_digest(con)
    return con, ids


def _tags(con, rid):
    return {t for (t,) in con.execute("SELECT tag FROM run_tags_derived WHERE run_id=?", [rid]).fetchall()}


def _fail(con, rid):
    return con.execute("SELECT failure_class, evidence FROM run_failures WHERE run_id=?", [rid]).fetchone()


def test_features_direction_and_nonfinite():
    s = np.arange(10)
    f = curve_features(s, np.array([1.0, 0.8, 0.5, 0.4, 0.45, 0.5, np.nan, 0.6, 0.6, 0.6]), "val_cross_entropy")
    assert f["best"] == 0.4 and f["best_step"] == 3
    assert f["first_nonfinite_step"] == 6
    assert f["n_steps"] == 10 and f["final"] == 0.6
    g = curve_features(s, np.linspace(0.5, 0.9, 10), "val_accuracy")
    assert g["best"] == pytest.approx(0.9) and g["best_step"] == 9 and g["tail_slope"] > 0
    h = curve_features(s, np.linspace(1, 0, 10), "lr")
    assert h["best"] is None


def test_sig_format():
    assert sig(0.91234) == "0.912"
    assert sig(3e-4) == "3e-4"
    assert sig(0.00012345) == "1.23e-4"
    assert sig(87.456) == "87.5"
    assert sig(512.0) == "512"


def test_shape_tags(digested):
    con, ids = digested
    assert "converged" in _tags(con, ids["ok0"])
    assert "overfit" in _tags(con, ids["overfit"])
    assert "overfit" not in _tags(con, ids["ok0"])
    assert "diverged" in _tags(con, ids["nan"])
    assert "truncated" in _tags(con, ids["killed"])
    assert "stalled" in _tags(con, ids["stalled"])
    assert "still_improving" in _tags(con, ids["improving"])
    assert "converged" not in _tags(con, ids["improving"])
    assert "unstable" in _tags(con, ids["unstable"])
    assert not any("unstable" in _tags(con, ids[f"ok{i}"]) for i in range(10))
    # plateau = flat early AND below the experiment's median; the best flat run is just converged
    assert "plateau" in _tags(con, ids["ok0"])
    assert "plateau" not in _tags(con, ids["ok9"])
    reason = con.execute("SELECT reason FROM run_tags_derived WHERE run_id=? AND tag='plateau'", [ids["ok0"]]).fetchone()[0]
    assert "flat from step" in reason
    vocab = {"converged", "plateau", "diverged", "overfit", "unstable", "still_improving", "truncated",
             "stalled", "no_learning", "nonfinite_loss"}
    assert {t for (t,) in con.execute("SELECT DISTINCT tag FROM run_tags_derived").fetchall()} <= vocab


def test_failures(digested):
    con, ids = digested
    assert _fail(con, ids["nan"])[0] == "nan_divergence"
    # KILLED with no error info after a short time: cause unknown, not a guessed time limit
    assert _fail(con, ids["killed"])[0] == "killed"
    assert _fail(con, ids["stalled"])[0] == "stalled"
    assert _fail(con, ids["oom_untagged"])[0] == "oom"  # no error tags: status + curve + batch size
    assert _fail(con, ids["oom_tagged"])[0] == "oom"
    assert _fail(con, ids["crash"])[0] == "crash"  # "illegal memory access" is not an OOM
    assert _fail(con, ids["ok0"]) is None and _fail(con, ids["overfit"]) is None
    assert "out of memory" in _fail(con, ids["oom_tagged"])[1]


def test_failure_from_error_tags_only():
    b = Builder()
    for i in range(5):
        b.add(f"ok{i}", params={"learning_rate": 0.001 * (i + 1)})
    rid = b.add("t", status="FAILED", n=10, tags={"error.type": "TimeoutError",
                                                    "error.message": "DUE TO TIME LIMIT"})
    run_digest(b.con)
    assert _fail(b.con, rid)[0] == "time_limit"


def test_cards(digested):
    con, ids = digested
    rows = con.execute("SELECT run_id, alias, card, n_tokens FROM run_cards").fetchall()
    assert len(rows) == len(ids)
    for rid, alias, card, nt in rows:
        assert nt == n_tokens(card)
        assert nt <= 76, card
        assert re.match(rf"\S.* \[{alias}\]", card)
        assert "uuid" not in card  # aliases, never raw ids
    toks = [r[3] for r in rows]
    assert 30 <= np.mean(toks) <= 76
    card = dict((r[0], r[2]) for r in rows)
    alias = dict((r[0], r[1]) for r in rows)
    child = card[ids["child"]]
    assert f"parent ok0 [{alias[ids['ok0']]}]" in child and "lr 0.001→5e-4" in child
    assert "bs" not in child.split("\n")[0]  # only changed params in the diff
    assert 'note: "halving' in child and "for good" not in child  # note truncated
    minor = card[ids["minor_child"]].split("\n")[0]
    assert minor.endswith("Δ 1 minor") and "lr" not in minor  # 1.1x lr change is not significant
    assert "…" not in "".join(c.split("note:")[0] for c in card.values())  # no mid-card tag truncation
    assert "nan_divergence" in card[ids["nan"]] and "@ep24" in card[ids["nan"]]
    assert "oom" in card[ids["oom_untagged"]]
    assert "stalled @ep11/51, silent" in card[ids["stalled"]]
    assert "unstable" not in card[ids["stalled"]] and "unstable" not in card[ids["crash"]]
    assert "val_acc" in card[ids["ok0"]]
    assert "vs best" in card[ids["ok3"]]


def test_aliases_stable_and_idempotent():
    con, ids = build_standard()
    run_digest(con)
    a1 = dict(con.execute("SELECT run_id, alias FROM run_aliases").fetchall())
    # start-time order
    order = [r for (r,) in con.execute("SELECT run_id FROM runs ORDER BY start_time, run_id").fetchall()]
    assert [a1[r] for r in order] == [f"r{i + 1}" for i in range(len(order))]
    snap = {t: con.execute(f"SELECT * FROM {t} ORDER BY ALL").fetchall()
            for t in ("run_features", "run_tags_derived", "run_failures", "run_cards")}
    run_digest(con)  # idempotent
    for t, rows in snap.items():
        assert con.execute(f"SELECT * FROM {t} ORDER BY ALL").fetchall() == rows, t
    # add a run that STARTED EARLIER than everything else: existing aliases must not move
    b = Builder()
    b.con = con
    b.k = 100
    new = b.add("late_insert", start_offset_h=-50)
    run_digest(con)
    a2 = dict(con.execute("SELECT run_id, alias FROM run_aliases").fetchall())
    assert all(a2[r] == a for r, a in a1.items())
    assert a2[new] == f"r{len(a1) + 1}"


def test_experiment_memory(digested):
    con, ids = digested
    (summary, nt) = con.execute("SELECT summary, n_tokens FROM experiment_memory").fetchone()
    assert nt <= 300 and nt == n_tokens(summary)
    assert "runs" in summary and "FINISHED" in summary
    assert re.search(r"best \S+ \[r\d+\]", summary)
    assert "importance" in summary
    assert "oom" in summary and "killed" in summary
    assert "lr" in summary


def test_failure_pattern_in_memory():
    b = Builder()
    for i in range(12):
        b.add(f"ok{i}", params={"batch_size": 32 + 16 * i, "learning_rate": 0.001 * (1 + i % 4)})
    for i in range(3):
        b.add(f"oom{i}", status="FAILED", n=1, params={"batch_size": 450 + 20 * i},
              err=("OOM", "CUDA out of memory"))
    run_digest(b.con)
    (summary,) = b.con.execute("SELECT summary FROM experiment_memory").fetchone()
    assert "3 oom" in summary and "all bs >= 450" in summary


def test_empty_db():
    b = Builder()
    stats = run_digest(b.con)
    assert stats["runs"] == 0
    assert b.con.execute("SELECT count(*) FROM run_cards").fetchone()[0] == 0
