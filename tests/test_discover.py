"""schema / find, the key catalog and the concept index, on synthetic stores with awkward shapes."""
from __future__ import annotations

import re

import pandas as pd
import pytest
from generic_data import Mirror

from runbrief.digest.catalog import build_catalog
from runbrief.digest.concepts import build_concepts, query_tokens, tokenize, trigrams
from runbrief.digest.core import run_digest
from runbrief.server import api as T
from runbrief.server.format import n_tokens
from runbrief.server.limits import BUDGETS
from runbrief.server.queries.discover import namespaces

A = ("1", "alpha/vision")
B = ("2", "beta-text")
C = ("3", "gamma")
D = ("4", "dup [4]")  # runs.experiment_name holds the display name (sync)
E = ("5", "dup [5]")
EMPTY = ("6", "nothing-here")


def _bulk(con, table, rows):
    df = pd.DataFrame(rows)
    con.register("_rows", df)
    con.execute(f"INSERT INTO {table} SELECT * FROM _rows")
    con.unregister("_rows")


def _store(path):
    m = Mirror(path)
    con = m.con
    con.execute("CREATE TABLE experiments(experiment_id VARCHAR PRIMARY KEY, name VARCHAR, display_name VARCHAR)")
    for eid, name, disp in [(A[0], A[1], A[1]), (B[0], B[1], B[1]), (C[0], C[1], C[1]),
                            (D[0], "dup", "dup [4]"), (E[0], "dup", "dup [5]"), (EMPTY[0], EMPTY[1], EMPTY[1])]:
        con.execute("INSERT INTO experiments VALUES (?,?,?)", [eid, name, disp])
    # alpha: varying and constant params, namespaced metrics, a param value with the concept
    for i in range(12):
        m.add(f"a{i}", A, f"zebraNet-{i}", {"train/loss": [1.0, 0.5 - i * 0.01], "val/acc": [0.5, 0.6 + i * 0.01],
                                             "val/zebra_score": 0.1 * i},
              params={"lr": 10 ** -(1 + i % 3), "optimizer.name": ["adam", "sgd"][i % 2],
                      "loss_type": "count_dice" if i < 4 else "cross_entropy", "seed_base": 7,
                      **({"extra_flag": "yes"} if i < 3 else {})},
              tags={"team": "vision", "mlflow.source.name": "train.py", "mlflow.runName": f"zebraNet-{i}"})
    # beta: the concept only in a note and a tag value; unicode keys
    for i in range(5):
        m.add(f"b{i}", B, f"run-{i}", {"métrique/précision": 0.8, "日本/損失": 1.0 - i / 10},
              params={"modèle": "réseau", "batch": 32 * (i + 1)},
              tags={"dataset": "giraffes-v2" if i == 0 else "lions"})
    m.con.execute("UPDATE runs SET note = 'tried dice loss on the zebra subset' WHERE run_id = ?", [m.ids["b1"]])
    # gamma: thousands of keys with many separators
    g0 = m.add("g0", C, "wide", {}, tags={"animal": "lion"})
    _bulk(con, "metric_history", [(g0, f"layer{j // 100}/block_{j % 10}.grad-norm/{j}", 0, float(j), 0)
                                  for j in range(1500)])
    con.execute("INSERT INTO metrics_latest SELECT run_id, key, value, step FROM metric_history WHERE run_id = ?", [g0])
    _bulk(con, "params", [(g0, f"cfg.section_{j % 7}.sub-key_{j}", f"v{j}") for j in range(1200)])
    # duplicate experiment names
    m.add("d0", D, "same", {"loss": 1.0}, params={"p": "x"})
    m.add("e0", E, "same", {"loss": 2.0}, params={"p": "y"})
    return m


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("discover") / "mirror.duckdb"
    m = _store(path)
    run_digest(m.con)
    m.con.close()
    return path


@pytest.fixture(scope="module")
def raw_db(tmp_path_factory):
    """Same store, never digested: tools build catalog and index in memory."""
    path = tmp_path_factory.mktemp("discover-raw") / "mirror.duckdb"
    _store(path).con.close()
    return path


# --------------------------------------------------------------------------- tokeniser
def test_tokenize_separators_camel_digits_unicode():
    toks = tokenize("lossType/count_dice-v2")
    for t in ("loss", "type", "count", "dice", "v", "2", "count_dice-v2", "losstype/count_dice-v2"):
        assert t in toks
    assert tokenize("HTTPServer") == ["http", "server", "httpserver"]
    assert {"res", "net", "50", "resnet", "resnet50"} <= set(tokenize("ResNet50"))
    assert "reseau" in tokenize("Réseau")  # accents folded
    assert "日本" in tokenize("日本/損失")
    assert tokenize("") == [] and tokenize(None) == []
    assert not any(len(t) >= 32 for t in tokenize("a3f9c2e1b4d5a3f9c2e1b4d5a3f9c2e1"))  # hashes dropped


def test_query_tokens_and_trigrams():
    assert query_tokens("count_dice") == (["count", "dice"], ["count_dice"])
    assert query_tokens("Dice  Loss")[0] == ["dice", "loss"]
    assert trigrams("ab") == {"  a", " ab", "ab "}


def test_namespaces_generic_and_recursive():
    groups = dict(namespaces(["train/loss", "train/acc", "val/acc", "lr", "x_a", "x_b"]))
    assert groups["train/"] == ["train/acc", "train/loss"]
    assert groups["x_"] == ["x_a", "x_b"]
    assert sorted(groups[""]) == ["lr", "val/acc"]  # a one-key segment is no namespace
    big = [f"a/{i % 3}/k{i}" for i in range(200)]
    ns = namespaces(big)
    assert len(ns) == 3 and all(p.startswith("a/") for p, _ in ns)
    assert sum(len(k) for _, k in ns) == 200


# --------------------------------------------------------------------------- catalog
def test_catalog_counts(db):
    import duckdb
    con = duckdb.connect(str(db), read_only=True)
    rows = {(k, key): r for k, key, *r in con.execute(
        "select kind, key, n_runs, n_distinct, vmin, vmax, max_points, top_values, system "
        "from key_catalog where experiment_id = '1'").fetchall()}
    assert rows[("param", "lr")][:2] == [12, 3]
    assert rows[("param", "seed_base")][1] == 1
    assert rows[("param", "extra_flag")][0] == 3
    assert rows[("param", "optimizer.name")][5][:2] in (["adam", "sgd"], ["sgd", "adam"])
    assert rows[("metric", "train/loss")][4] == 2 and rows[("metric", "val/zebra_score")][4] == 1
    assert rows[("tag", "mlflow.source.name")][6] is True
    n = con.execute("select count(*) from key_catalog where experiment_id = '3'").fetchone()[0]
    assert n == 2701  # 1500 metrics, 1200 params, 1 tag
    con.close()


def test_digest_is_idempotent(tmp_path):
    m = _store(tmp_path / "m.duckdb")
    a = (build_catalog(m.con), build_concepts(m.con))
    b = (build_catalog(m.con), build_concepts(m.con))
    assert a == b
    m.con.close()


# --------------------------------------------------------------------------- schema
def test_schema_lists_every_key_by_section(db):
    out = T.schema("alpha/vision", db=db)
    assert "12 runs" in out and "3 metrics" in out and "5 params (3 varying, 2 constant)" in out
    m, v, c = out.index("METRICS"), out.index("VARYING PARAMS"), out.index("CONSTANT PARAMS")
    assert m < v < c
    assert re.search(r"lr 12 3 0\.001\.\.0\.1", out)
    assert "seed_base = 7" in out
    assert "extra_flag = yes (3)" in out
    assert "loss_type 12 2" in out
    assert "SYSTEM TAGS" in out and "mlflow.source.name" in out
    assert "page" not in out.splitlines()[-1]  # one page, no footer


def test_schema_by_id_short_name_and_prefix(db):
    assert T.schema("1", db=db).startswith("alpha/vision")
    assert T.schema("vision", db=db).startswith("alpha/vision")
    out = T.schema("alpha/vision", prefix="val/", db=db)
    assert "val/acc" in out and "train/loss" not in out and "lr" not in out.split("\n", 1)[1]
    bad = T.schema("alpha/vision", prefix="vall", db=db)
    assert "no key starts with" in bad and "val/" in bad


def test_schema_duplicate_and_empty_experiments(db):
    assert "candidates" in T.schema("dup", db=db) or "shared by 2" in T.schema("dup", db=db)
    assert T.schema("dup [5]", db=db).startswith("dup [5]")
    assert "0 runs, nothing logged" in T.schema("nothing-here", db=db)
    assert "not found" in T.schema("no-such-exp", db=db)


def test_schema_unicode_keys(db):
    out = T.schema("beta-text", db=db)
    assert "métrique/précision" in out and "日本/損失" in out and "modèle = réseau" in out


def test_schema_paginates_thousands_of_keys_without_loss(db):
    first = T.schema("gamma", db=db)
    m = re.search(r"page 1/(\d+)\. Next: schema\(\"gamma\", page=2\)", first)
    assert m, first[-300:]
    pages = int(m[1])
    assert pages > 10
    seen = set()
    for p in range(1, pages + 1):
        out = T.schema("gamma", page=p, db=db)
        assert n_tokens(out) <= BUDGETS["schema"]
        assert f"page {p}/{pages}" in out
        seen |= {ln.split()[0] for ln in out.splitlines() if ln.startswith("  ")}
    want = {f"layer{j // 100}/block_{j % 10}.grad-norm/{j}" for j in range(1500)}
    want |= {f"cfg.section_{j % 7}.sub-key_{j}" for j in range(1200)}
    assert want <= seen  # every key on some page, none silently dropped
    assert "does not exist" in T.schema("gamma", page=pages + 1, db=db)
    assert "(cont.)" in T.schema("gamma", page=2, db=db)


def test_schema_without_experiment_lists_all(db):
    out = T.schema(db=db)
    assert out.startswith("6 experiments")
    for name in ("alpha/vision", "beta-text", "gamma", "dup [4]", "dup [5]", "nothing-here"):
        assert name in out
    assert re.search(r"gamma +1 +1500 +1200 +0 +1", out)


def test_schema_list_paginates(tmp_path):
    m = Mirror(tmp_path / "many.duckdb")
    for i in range(150):
        m.add(f"r{i}", (str(100 + i), f"project-with-a-long-name/experiment-number-{i:04d}"), "r",
              {"m": 1.0}, params={"p": i})
    m.con.close()
    out = T.schema(db=tmp_path / "many.duckdb")
    assert "page 1/" in out and "schema(page=2)" in out
    names = set()
    p = 1
    while True:
        out = T.schema(page=p, db=tmp_path / "many.duckdb")
        assert n_tokens(out) <= BUDGETS["schema"]
        names |= set(re.findall(r"experiment-number-\d{4}", out))
        if "(last)" in out:
            break
        p += 1
    assert len(names) == 150


# --------------------------------------------------------------------------- find
def test_find_everywhere_the_word_occurs(db):
    out = T.find("zebra", db=db)
    assert out.startswith('find "zebra": found in 2 experiments')
    assert "alpha/vision" in out and "beta-text" in out
    assert "run names (12/12 runs)" in out
    assert "val/zebra_score" in out
    assert "notes (1/5 runs)" in out and "[r" in out
    assert out.splitlines()[1].startswith("alpha/vision")  # names and keys outrank one note (BM25F)


def test_find_param_values_with_counts(db):
    out = T.find("dice", db=db)
    assert "param loss_type=count_dice (4/12 runs)" in out
    assert "beta-text" in out  # in a note


def test_find_exact_before_fuzzy_and_marked(db):
    out = T.find("giraffe", db=db)
    assert "fuzzy" in out and "~" in out and "beta-text" in out
    out = T.find("zebras", db=db)  # plural -> zebra
    assert "~" in out and "alpha/vision" in out
    typo = T.find("zebar", db=db)
    assert "no match" in typo or "~" in typo


def test_find_ranks_exact_experiments_before_fuzzy(db):
    out = T.find("lion", db=db)
    assert "found in 2 experiments (1 exact, 1 fuzzy)" in out
    lines = out.splitlines()
    g, b = next(i for i, l in enumerate(lines) if l.startswith("gamma")), \
        next(i for i, l in enumerate(lines) if l.startswith("beta-text"))
    assert g < b and "~fuzzy" in lines[b] and "lion~lions" in out


def test_find_scoped_to_duplicate_name(db):
    out = T.find("p", experiment="dup [5]", db=db)
    assert "dup [5]" in out and "(key name)" in out
    assert "dup [4]" not in out


def test_find_multiword_joint_and_partial(db):
    out = T.find("count dice", db=db)
    assert out.startswith('find "count dice": found in')
    first = out.splitlines()[1]
    assert first.startswith("alpha/vision")
    assert "only some words" in out and "missing: count" in out  # beta has dice but not count


def test_find_identifier_query(db):
    out = T.find("count_dice", db=db)
    assert "alpha/vision" in out.splitlines()[1] and "count_dice" in out


def test_find_unicode_and_accents(db):
    assert "beta-text" in T.find("reseau", db=db)
    assert "beta-text" in T.find("損失", db=db)


def test_find_scoped_is_exhaustive_and_paginated(db):
    out = T.find("cfg", experiment="gamma", db=db)
    m = re.search(r"page 1/(\d+)\. Next: find\(\"cfg\", experiment=\"gamma\", page=2\)", out)
    assert m
    n = int(m[1])
    keys = set()
    for p in range(1, n + 1):
        o = T.find("cfg", experiment="gamma", page=p, db=db)
        assert n_tokens(o) <= BUDGETS["find"]
        keys |= set(re.findall(r"cfg\.section_\d\.sub-key_\d+", o))
    assert len(keys) == 1200


def test_find_overview_points_to_scoped_call(db):
    out = T.find("block", db=db)
    assert 'find("block", experiment="gamma")' in out or "metric keys (1500)" in out


def test_find_no_match_and_bad_input(db):
    assert "no match" in T.find("xylophone", db=db)
    assert "Give a word" in T.find("  ", db=db)
    assert "page must be a number" in T.find("zebra", page="x", db=db)


def test_tools_work_without_digest(raw_db):
    assert "lr 12 3" in T.schema("alpha/vision", db=raw_db)
    assert "count_dice" in T.find("dice", db=raw_db)


def test_mlflow_store_is_not_written_and_server_reads_only(raw_db):
    import duckdb
    T.find("dice", db=raw_db)
    con = duckdb.connect(str(raw_db), read_only=True)
    tables = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
    con.close()
    assert not any(t.startswith("concept_") or t == "key_catalog" for t in tables)
