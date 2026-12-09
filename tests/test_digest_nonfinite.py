"""Non-finite and huge values (inf, -inf, NaN, sqlite's 1.8e308) in params and metrics never crash the digest,
and one failing optional digest step degrades to a logged warning."""
import logging

import duckdb
import numpy as np
import pytest

from generic_data import Mirror
from runbrief.digest import core
from runbrief.digest.core import run_digest
from runbrief.server import api as T

BAD = ["inf", "-inf", "nan", "1.7976931348623157e308", "-1e308", "Infinity"]
EXP = ("40", "nonfinite")


def build(path):
    rng = np.random.default_rng(2)
    m = Mirror(path)
    for i in range(30):
        lr = 10 ** rng.uniform(-4, -1)
        acc = 0.8 - 0.05 * abs(np.log10(lr) + 2.5) + rng.normal(0, 0.01)
        mets = {"val_acc": [acc - 0.2, acc - 0.1, acc], "val_loss": [1.0, 0.8, 1 - acc]}
        if i % 5 == 0:  # metrics: final value inf / NaN / 1e308
            mets["val_loss"] = [1.0, 0.9, [float("inf"), float("nan"), 1.7976931348623157e308][i % 3]]
        if i % 7 == 0:
            mets["val_acc"] = [0.5, float("nan"), float("-inf")]
        params = {"lr": f"{lr:.3g}", "C": BAD[i % len(BAD)], "tol": BAD[(i + 2) % len(BAD)] if i % 2 else "0.001",
                  "depth": str(i % 4)}
        m.add(f"x{i}", EXP, f"cfg-{'wide' if i % 2 else 'narrow'}-{i}", mets, params=params)
    return m


@pytest.fixture()
def store(tmp_path):
    path = tmp_path / "mirror.duckdb"
    build(path).con.close()
    return path


def test_digest_survives_nonfinite_params_and_metrics(store):
    con = duckdb.connect(str(store))
    stats = run_digest(con)
    tables = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
    con.close()
    assert stats["runs"] == 30 and {"run_wide", "metric_families", "experiment_memory"} <= tables
    for out in (T.analyze("nonfinite", db=store), T.effect("wide", db=store), T.leaderboard("nonfinite", db=store),
                T.what_matters("nonfinite", db=store), T.effect("C", "nonfinite", db=store),
                T.query("select param_C, final_val_loss from run_wide limit 5", db=store)):
        assert "failed:" not in out and "Traceback" not in out, out


def test_failing_optional_step_degrades_with_warning(store, monkeypatch, caplog):
    def boom(con):
        raise ValueError("Input X contains infinity")
    monkeypatch.setattr(core, "write_wide", boom)
    monkeypatch.setattr(core, "importance", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    con = duckdb.connect(str(store))
    with caplog.at_level(logging.WARNING):
        stats = run_digest(con)
    con.close()
    assert stats["runs"] == 30 and stats["wide_columns"] == 0
    assert "wide run table failed" in caplog.text and "importance of experiment" in caplog.text
    # the server computes the wide table on the fly when the digest could not store it
    assert "rows" in T.query("select count(*) as n from run_wide", db=store)


def test_importance_ignores_nonfinite_params_and_targets():
    import pandas as pd
    from runbrief.digest.memory import importance
    rng = np.random.default_rng(0)
    idx = [f"r{i}" for i in range(30)]
    p = pd.DataFrame({"C": [["inf", "1", "1e308", "2"][i % 4] for i in range(30)],
                      "lr": [str(rng.uniform()) for _ in idx]}, index=idx)
    y = pd.Series(rng.uniform(size=30), index=idx)
    y.iloc[0], y.iloc[1], y.iloc[2] = 1.7976931348623157e308, np.inf, np.nan
    assert isinstance(importance(p, y), list)  # used to raise "Input X contains infinity"
