"""effect / analyze / query / metric line on synthetic stores with known answers."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from analysis_data import build
from runbrief.digest import matching as M
from runbrief.digest.core import run_digest
from runbrief.digest.families import build_families, family_of
from runbrief.digest.wide import auto_named, name_attributes, name_tokens
from runbrief.server import api as T
from runbrief.server.format import n_tokens
from runbrief.server.limits import BUDGETS


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("analysis") / "mirror.duckdb"
    mirror = build(path)
    run_digest(mirror.con)
    mirror.con.close()
    return path


@pytest.fixture(scope="module")
def raw_db(tmp_path_factory):
    """Same store, never digested: the server computes the wide table and families on the fly."""
    path = tmp_path_factory.mktemp("analysis-raw") / "mirror.duckdb"
    build(path).con.close()
    return path


# ------------------------------------------------------------------ name attributes
def test_name_tokens_split_separators_camel_and_digits():
    toks, kv = name_tokens("ResNet50-bigBatch_lr1e-4-seed3")
    assert {"res", "net", "net50", "big", "batch"} <= set(toks)
    assert ("lr", "1e-4") in kv and ("seed", "3") in kv
    assert "3" not in toks


def test_auto_names_are_detected_and_ignored():
    gen = [f"{a}-{b}-{i}" for i, (a, b) in enumerate(zip(["brave", "calm", "eager", "fancy", "gentle", "happy"],
                                                          ["owl", "fox", "owl", "cat", "elk", "fox"]))]
    assert auto_named(gen)
    assert not auto_named(["resnet-base-1", "resnet-aug-2", "resnet-base-3", "resnet-aug-4"])
    ids = {f"r{i}": n for i, n in enumerate(gen)}
    a = name_attributes(ids, {r: "e" for r in ids})
    assert a.empty  # "owl", "fox" recur by chance but generated names carry no meaning


def test_attributes_merge_cooccurring_tokens_and_drop_singletons():
    names = {"r1": "base-x", "r2": "base-y", "r3": "fast-mode-x", "r4": "fast-mode-y", "r5": "solo-x"}
    a = name_attributes(names, {r: "e" for r in names})
    attrs = set(a["attr"])
    assert "fast_mode" in attrs and "fast" not in attrs  # always together: one attribute
    assert "solo" not in attrs  # appears once: not an attribute
    assert "x" not in attrs  # single letters are not tokens


def test_autonamed_store_has_no_attributes(db):
    con = duckdb.connect(str(db), read_only=True)
    n = con.execute("select count(*) from run_attributes where experiment_id = '32'").fetchone()[0]
    con.close()
    assert n == 0


# ------------------------------------------------------------------ matching
def _abl_table():
    rng = np.random.default_rng(0)
    rows, y = [], []
    for lr in ("0.1", "0.01"):
        for aug in ("yes", "no"):
            for seed in ("1", "2", "3"):
                rows.append({"lr": lr, "seed": seed, "name:aug": aug, "flag": "True" if aug == "yes" else "False",
                             "dir": f"/d/{len(rows)}"})
                y.append(0.5 + (0.1 if aug == "yes" else 0) + (0.2 if lr == "0.01" else 0) + rng.normal(0, 0.01))
    X = pd.DataFrame(rows, index=[f"r{i}" for i in range(len(rows))])
    return X, pd.Series(y, index=X.index)


def test_matched_groups_ignore_seeds_ids_and_derived():
    X, y = _abl_table()
    eff = M.effect(X, y, "name:aug", +1)
    assert eff.exact and eff.ignored_replicates == ["seed"] and eff.ignored_ids == ["dir"]
    assert eff.ignored_derived == ["flag"]
    assert len(eff.deltas) == 2  # one matched group per lr, replicates averaged
    assert all(abs(d - 0.1) < 0.03 for d in eff.deltas)
    assert eff.noise is not None and eff.noise < 0.03
    assert M.verdict(eff.deltas, eff.sigmas)[0] == "helps"


def test_seed_detected_from_data_without_a_seed_name():
    X, y = _abl_table()
    X = X.rename(columns={"seed": "k"})
    assert M.replicates(X.drop(columns=["dir"]), y, skip=["name:aug"]) == ["k"]
    # a real factor with a consistent effect is not a replicate
    assert "lr" not in M.replicates(X.drop(columns=["dir"]), y)


def test_confounder_is_not_matched_away():
    X = pd.DataFrame({"name:big": ["no", "no", "yes", "yes"], "lr": ["0.01", "0.01", "0.1", "0.1"],
                      "depth": ["2", "3", "2", "3"]}, index=list("abcd"))
    y = pd.Series([0.6, 0.61, 0.7, 0.71], index=X.index)
    eff = M.effect(X, y, "name:big", +1)
    assert not eff.exact and "lr" not in eff.ignored_derived
    assert eff.contrasts and all(any(c == "lr" for c, _, _ in p[4]) for p in eff.contrasts[0].pairs)


def test_textual_and_presence_encodings_are_derived():
    X = pd.DataFrame({"name:jax": ["no", "yes", "no", "yes"],
                      "exp": ["algo_a", "algo_a_jax", "algo_b", "algo_b_jax"],
                      "torch_only": ["1", M.MISSING, "1", M.MISSING],
                      "algo": ["a", "a", "b", "b"]}, index=list("abcd"))
    assert sorted(M.derived(X, "name:jax", ["exp", "torch_only", "algo"])) == ["exp", "torch_only"]


def test_verdicts():
    assert M.verdict([], [])[0] == "insufficient evidence"
    v, q = M.verdict([0.1], [float("nan")])
    assert v == "helps" and "weak evidence" in q
    assert M.verdict([0.1, -0.1, 0.05, -0.02], [float("nan")] * 4)[0] == "no clear effect"
    assert M.verdict([0.001, 0.002], [0.05, 0.05])[0] == "no clear effect"
    assert M.verdict([-0.1] * 6, [0.01] * 6)[0] == "hurts"


# ------------------------------------------------------------------ metric families
def test_family_grouping_by_name_structure():
    fams = {m: family_of(m, {"train", "eval", "losses"}) for m in
            ["eval/loss", "train/loss", "train/train_loss", "val_rmse", "validation_0-rmse", "eval_wer", "eval/wer"]}
    assert fams["eval/loss"].family == fams["train/loss"].family == fams["train/train_loss"].family == "loss"
    assert fams["eval/loss"].split == "val" and fams["train/loss"].split == "train"
    assert fams["val_rmse"].family == fams["validation_0-rmse"].family == "rmse"
    assert fams["eval_wer"].family == fams["eval/wer"].family == "wer"


def test_families_aliases_comovement_and_candidates():
    rng = np.random.default_rng(1)
    f1 = rng.uniform(0.3, 0.9, 10)
    idx = [f"r{i}" for i in range(10)]
    fin = pd.DataFrame({"val_f1": f1, "val_loss": rng.uniform(0.1, 1, 10), "zeta_val": 3 * f1 + 1,
                        "eval/wer": [1 - x if i % 2 else np.nan for i, x in enumerate(f1)],
                        "eval_wer": [1 - x if not i % 2 else np.nan for i, x in enumerate(f1)]}, index=idx)
    sem = pd.DataFrame({"direction": ["up", "down", "unknown", "down", "down"],
                        "role": ["validation"] * 5, "reason": ["name"] * 5},
                       index=["val_f1", "val_loss", "zeta_val", "eval/wer", "eval_wer"])
    out = build_families(sem, fin, primary="val_loss").set_index("metric")
    assert out.at["zeta_val", "direction"] == 1 and "co-moves with val_f1" in out.at["zeta_val", "direction_source"]
    assert out.at["eval/wer", "aliases"] == "eval_wer"
    cands = out["candidate"].dropna().sort_values().index.tolist()
    assert cands[0] == "val_loss" and "val_f1" in cands and "zeta_val" not in cands


def test_metric_line_flags_disagreeing_main_metrics(db):
    out = T.leaderboard("metrics2", db=db)
    line = next(l for l in out.splitlines() if l.startswith("metric: "))
    assert "alternatives:" in line and "best differs: yes" in line and line.count("\n") == 0
    assert "best run changes with the metric choice in: metrics2" in T.list_experiments(db=db)
    for tool in (T.what_matters("sweep", db=db), T.analyze("sweep", db=db), T.overview("sweep", db=db),
                 T.effect("aug", "ablation", db=db)):
        assert sum(l.startswith("metric: ") for l in tool.splitlines()) == 1
    assert "alternatives: none" in T.leaderboard("ablation", db=db)


# ------------------------------------------------------------------ tools
def test_effect_finds_the_known_helpful_token(db):
    out = T.effect("aug", db=db)
    assert "1 experiment" in out and "4 matched pairs" in out
    assert "verdict yes vs no: helps" in out and "replicate noise sd" in out
    assert "seed" in out and "(replicates)" in out and "use_aug" in out and "per-run id" in out
    assert n_tokens(out) <= BUDGETS["effect"]
    assert "helps" in T.effect("use_aug=True", "ablation", db=db)


def test_effect_reports_confounded_leftovers_next_to_exact_pairs():
    X = pd.DataFrame({"name:jax": ["no", "yes", "no", "yes"], "algo": ["a", "a", "b", "b"],
                      "steps": ["1", "1", "1", "5"]}, index=list("abcd"))
    y = pd.Series([1.0, 1.0, 2.0, 3.0], index=X.index)
    eff = M.effect(X, y, "name:jax", +1)
    assert eff.exact and len(eff.deltas) == 1
    assert len(eff.near) == 1 and eff.near[0][4] == [("steps", "1", "5")]


def test_effect_param_and_nearest_fallback(db):
    out = T.effect("lr", "ablation", db=db)
    assert "0.001 → 0.01" in out and "hurts" in out  # higher lr is worse
    out = T.effect("big", db=db)
    assert "NO exact matches" in out and "lr 0.01→0.1" in out and "confounded" in out


def test_effect_unknown_attribute_suggests(db):
    out = T.effect("augg", db=db)
    assert "not a varying param" in out and "aug" in out


def test_analyze_importance_finds_the_important_param(db):
    out = T.analyze("sweep", db=db)
    assert "importance" in out and "fANOVA" in out
    rows = [l.split() for l in out.splitlines() if l.startswith("  ") and len(l.split()) >= 2]
    assert rows[1][0] == "lr"  # first row after the header
    top = out.split("PED-ANOVA")[1].splitlines()[2]
    assert top.split()[0] == "lr"
    assert n_tokens(out) <= BUDGETS["analyze"]


def test_analyze_small_and_failures(db):
    out = T.analyze("confounded", db=db)
    assert "matched-pair effect per factor" in out
    out = T.analyze("ablation", db=db)
    assert "failures 1: " in out and "importance" in out
    assert "seed" in out and "replicates" in out


def test_tools_work_without_digest_tables(raw_db):
    assert "metric: " in T.effect("aug", "ablation", db=raw_db)
    out = T.query("select count(*) as n from run_wide where experiment = 'ablation'", db=raw_db)
    assert "25" in out


# ------------------------------------------------------------------ query
def test_query_reads_wide_table(db):
    out = T.query("select attr_aug, round(avg(final_val_acc), 3) as acc from run_wide "
                  "where experiment = 'ablation' and status = 'FINISHED' group by 1 order by 1", db=db)
    assert out.splitlines()[0] == "2 rows" and "yes" in out
    out = T.query("select alias, run_id from run_wide limit 3", db=db)
    assert not any(len(w) == 32 for w in out.split())  # run ids are shown as run identities


@pytest.mark.parametrize("sql", [
    "insert into runs select * from runs", "delete from runs", "drop table runs", "update runs set status = 'x'",
    "attach ':memory:' as x", "copy runs to 'out.csv'", "pragma database_list", "set threads = 1",
    "create table t as select 1", "install httpfs", "load httpfs", "call pragma_version()",
    "select 1; delete from runs", "export database 'x'", "checkpoint",
])
def test_query_rejects_writes(db, sql):
    out = T.query(sql, db=db)
    assert out.startswith(("Read-only", "One statement", "SQL")), out


@pytest.mark.parametrize("sql", [
    "select * from read_csv('/etc/passwd')", "select * from read_text('/etc/hostname')",
    "select * from '/etc/passwd'", "select * from glob('/*')",
])
def test_query_blocks_file_access(db, sql):
    out = T.query(sql, db=db)
    assert out.startswith("SQL error") and "passwd" not in out.split("error")[-1][:0]
    assert "root:" not in out


def test_query_caps_rows_and_tokens(db):
    out = T.query("select * from range(5000) t(i)", db=db)
    assert "more rows" in out and n_tokens(out) <= BUDGETS["query"]
    out = T.query("select i from range(3000) t(i)", db=db)
    assert "2000+ rows" in out


def test_query_timeout(db, monkeypatch):
    from runbrief.server.queries import sql as Q
    monkeypatch.setattr(Q, "TIMEOUT_S", 0.5)
    out = T.query("select count(*) from range(100000000000) a", db=db)
    assert "stopped after" in out


def test_query_unknown_column_hint(db):
    out = T.query("select final_val_accc from run_wide", db=db)
    assert "SQL error" in out and "final_val_acc" in out


def test_query_too_wide_lists_columns(db):
    cols = ", ".join(f"final_val_acc as final_x{i}" for i in range(150))
    out = T.query(f"select run_id, {cols} from run_wide", db=db)
    assert "too wide to print" in out and "final_* (150)" in out and n_tokens(out) <= BUDGETS["query"]


def test_query_keeps_long_names_whole():
    from runbrief.server.queries.sql import _cell
    name = "someone/a-rather-long-model-name-finetuned-on-a-dataset-v2"
    assert _cell(name) == name
    long = "x" * 300
    assert _cell(long).startswith("x" * 200) and "(+100 chars, cut)" in _cell(long)
