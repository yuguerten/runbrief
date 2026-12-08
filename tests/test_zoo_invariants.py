"""Small composable shapes plus an opt-in stress suite for the public MCP tools."""
from dataclasses import replace

import duckdb
import pytest

from mlflow_agent_retrieval.server.tools import TOOLS
from mlflow_agent_retrieval.zoo import SCALES, Scale, ZooSpec, build, random_spec
from mlflow_agent_retrieval.zoo.check import (
    Call, DBView, check, digest_db, mirror_pipeline, mlflow_pipeline, plan, run_plan,
)
from mlflow_agent_retrieval.zoo.sinks import write_mirror

SMALL = Scale(1, 6, 6, max_family=8)


def _run(zoo, db, ids=None):
    view = DBView.load(db)
    calls = plan(zoo, view, max_exps=1, max_runs=3, max_metrics=4, ids=ids)
    replies = run_plan(calls, db)
    return replies, check(zoo, db, replies, view, ids=ids)


@pytest.mark.parametrize("seed", [3, 23])
def test_composed_shapes(tmp_path, seed):
    zoo = build(random_spec(seed, SMALL))
    db = tmp_path / "mirror.duckdb"
    mirror_pipeline(zoo, db)
    replies, failures = _run(zoo, db)
    assert {r.call.tool for r in replies} == TOOLS.keys()
    # These are separately exercised by the focused tests below.
    known = {"inv3", "inv4", "inv7"}
    unexpected = [f for f in failures if f.inv not in known
                  and not (f.inv == "inv1" and "LinAlgError: SVD did not converge" in f.detail)]
    assert not unexpected, "\n".join(map(str, unexpected))


def test_deterministic_outputs_and_aliases_after_redigest(tmp_path):
    zoo = build(ZooSpec(seed=14, scale=SMALL, hierarchy="metricless_parent",
                        lifecycle=("dup_names", "deleted"), steps="duplicates"))
    db = tmp_path / "mirror.duckdb"
    mirror_pipeline(zoo, db)
    before = DBView.load(db)
    calls = [
        Call("list_experiments", {}),
        Call("overview", {"experiment": zoo.experiments[0]}),
        Call("run", {"alias": next(iter(sorted(before.aliases)))}),
        Call("leaderboard", {"experiment": zoo.experiments[0], "metric": "val_accuracy"}),
        Call("failures", {}),
    ]
    outputs = run_plan(calls, db)
    digest_db(db)
    assert DBView.load(db).aliases == before.aliases
    assert run_plan(calls, db) == outputs

    second_db = tmp_path / "second.duckdb"
    mirror_pipeline(build(zoo.spec), second_db)
    assert DBView.load(second_db).aliases == before.aliases
    assert run_plan(calls, second_db) == outputs


@pytest.mark.parametrize(("spec", "tool", "inv", "reason"), [
    (ZooSpec(), "list_experiments", "inv3", "experiment summary prints bare aliases"),
    (ZooSpec(directions=("unknown",)), "leaderboard", "inv4", "unknown metric defaults to higher"),
    (ZooSpec(notes=("injection",)), "run", "inv7", "run cards do not escape note quote delimiters"),
    (ZooSpec(steps="timestamps_only"), "compare", "inv1", "same-step fits can fail with LinAlgError"),
])
def test_known_baseline_gaps(tmp_path, spec, tool, inv, reason):
    zoo = build(replace(spec, scale=SMALL))
    db = tmp_path / "mirror.duckdb"
    mirror_pipeline(zoo, db)
    view = DBView.load(db)
    experiment = zoo.experiments[0]
    aliases = sorted(view.aliases)
    kwargs = {
        "list_experiments": {},
        "leaderboard": {"experiment": experiment, "metric": "custom_metric"},
        "run": {"alias": aliases[0]},
        "compare": {"runs": aliases[:2]},
    }
    call = Call(tool, kwargs[tool])
    failures = check(zoo, db, run_plan([call], db), view)
    if inv == "inv1":
        matches = [f for f in failures if f.inv == inv and "LinAlgError" in f.detail]
    else:
        matches = [f for f in failures if f.inv == inv]
    assert not [f for f in failures if f.inv in ("inv1", "inv2", "uuid", "ghost") and f not in matches]
    if matches:
        pytest.xfail(f"{reason}. {matches[0].detail}")


def test_mlflow_roundtrip_matches_direct_mirror(tmp_path):
    zoo = build(ZooSpec(seed=7, scale=SMALL, hierarchy="orphans", steps="duplicates",
                        lifecycle=("nonfinite",), notes=("error_tags",)))
    db = tmp_path / "direct.duckdb"
    direct_ids = write_mirror(zoo, db)
    logged = tmp_path / "logged"
    logged.mkdir()
    mlflow_ids, logged_db = mlflow_pipeline(zoo, logged)

    def history(path, ids):
        keys = {rid: key for key, rid in ids.items()}
        with duckdb.connect(str(path), read_only=True) as con:
            runs = sorted((keys[rid], name, status, keys.get(parent), error)
                          for rid, name, status, parent, error in con.execute(
                              "SELECT run_id, run_name, status, parent_run_id, error_type FROM runs"
                          ).fetchall())
            details = []
            for table, fields in [
                ("metric_history", "key, step, value, timestamp"),
                ("metrics_latest", "key, step, value"),
                ("params", "key, value"),
            ]:
                details.append(sorted((keys[rid], *(str(v) for v in values))
                                      for rid, *values in con.execute(
                                          f"SELECT run_id, {fields} FROM {table}"
                                      ).fetchall()))
        return runs, details

    assert history(db, direct_ids) == history(logged_db, mlflow_ids)
    replies, failures = _run(zoo, logged_db, ids=mlflow_ids)
    assert {r.call.tool for r in replies} == TOOLS.keys()
    assert not [f for f in failures if f.inv in {"inv1", "inv2", "uuid", "ghost"}]


@pytest.mark.slow
@pytest.mark.parametrize("scale", ["many_runs", "many_exps", "wide", "long"])
def test_large_shape_output_limits(tmp_path, scale):
    zoo = build(ZooSpec(scale=SCALES[scale]))
    db = tmp_path / "mirror.duckdb"
    mirror_pipeline(zoo, db)
    replies, failures = _run(zoo, db)
    assert replies
    assert not [f for f in failures if f.inv in {"inv1", "inv2", "uuid", "ghost"}]
