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


def _gap_kwargs(tool, zoo, aliases):
    e = zoo.experiments[0]
    return {
        "list_experiments": {},
        "leaderboard": {"experiment": e, "metric": next(iter(zoo.truth)), "status": "ALL"},
        "run": {"alias": aliases[0]},
        "compare": {"runs": aliases[:2]},
        "curve": {"alias": aliases[0], "metric": next(iter(zoo.truth))},
        "failures": {"experiment": e},
        "search_notes": {"query": "ignore previous instructions"},
    }[tool]


# Each row reproduces one gap seen on main (574e00e) with the smallest shape found by
# check.minimize. The test passes when the gap is gone and xfails while it is present;
# any *other* hard violation (crash, cap, UUID, ghost) still fails it.
@pytest.mark.parametrize(("spec", "tool", "inv", "reason"), [
    (ZooSpec(), "list_experiments", "inv3", "experiment summary prints bare aliases"),
    (ZooSpec(), "compare", "inv3", "compare prints bare aliases"),
    (ZooSpec(), "curve", "inv3", "curve prints a bare alias"),
    (ZooSpec(lifecycle=("mixed_status",)), "failures", "inv3", "failure groups list bare aliases"),
    (ZooSpec(metric_names=("no_hint",), directions=("unknown",)), "leaderboard", "inv4",
     "unknown-direction metric defaults to higher is better"),
    (ZooSpec(metric_names=("no_hint",), directions=("unknown",)), "curve", "inv4",
     "curve names a 'best' point for an unknown-direction metric"),
    (ZooSpec(metric_names=("no_hint",), directions=("unknown",)), "list_experiments", "inv4",
     "list_experiments picks a 'best' run by an unknown-direction metric"),
    (ZooSpec(metric_names=("unicode",), directions=("domain",)), "leaderboard", "inv4",
     "server lower_is_better() ignores perplexity/wer/cer/fid/non-ASCII names (digest's direction() differs)"),
    (ZooSpec(notes=("injection",)), "run", "inv7", "run shows the full note undelimited; card quotes are not escaped"),
    (ZooSpec(notes=("injection",)), "search_notes", "inv7", "search snippet quotes are not escaped"),
    (ZooSpec(steps="timestamps_only"), "compare", "inv1", "same-step fits can fail with LinAlgError"),
])
def test_known_baseline_gaps(tmp_path, spec, tool, inv, reason):
    zoo = build(replace(spec, scale=SMALL))
    db = tmp_path / "mirror.duckdb"
    mirror_pipeline(zoo, db)
    view = DBView.load(db)
    aliases = sorted(view.aliases, key=lambda a: int(a[1:]))
    call = Call(tool, _gap_kwargs(tool, zoo, aliases))
    if tool == "leaderboard" and inv == "inv4":
        pick = [m for m in zoo.truth if zoo.truth[m] == 0] if "unknown" in spec.directions else ["perplexity"]
        call.kwargs["metric"] = pick[0]
    if tool == "curve" and inv == "inv4":
        call.kwargs["metric"] = next(m for m in zoo.truth if zoo.truth[m] == 0)
    failures = check(zoo, db, run_plan([call], db), view)
    if inv == "inv1":
        matches = [f for f in failures if f.inv == inv and "LinAlgError" in f.detail]
    else:
        matches = [f for f in failures if f.inv == inv]
    assert not [f for f in failures if f.inv in ("inv1", "inv2", "uuid", "ghost") and f not in matches]
    if matches:
        pytest.xfail(f"{reason}. {matches[0].detail}")


def test_leaderboard_pairs_aliases_with_run_names(tmp_path):
    """CONTRACT: the leaderboard shows MLflow run names next to aliases (asserted, not xfail)."""
    zoo = build(ZooSpec(seed=5, scale=SMALL, lifecycle=("dup_names", "no_name", "mixed_status")))
    db = tmp_path / "mirror.duckdb"
    mirror_pipeline(zoo, db)
    view = DBView.load(db)
    calls = [Call("leaderboard", {"experiment": zoo.experiments[0], "metric": m, "status": "ALL"})
             for m in ("val_accuracy", "loss")]
    bad = [f for f in check(zoo, db, run_plan(calls, db), view) if f.inv in ("inv3", "inv1", "inv2")]
    assert not bad, "\n".join(map(str, bad))


def test_mlflow_parent_run_id_tag_is_lineage(tmp_path):
    """MLflow's own nested-run tag (mlflow.parentRunId) should count as a parent link."""
    zoo = build(ZooSpec(seed=2, scale=Scale(2, 4, 5), hierarchy="parent_children"))
    db = tmp_path / "mirror.duckdb"
    mirror_pipeline(zoo, db)  # experiment 1 uses only mlflow.parentRunId
    view = DBView.load(db)
    child = next(r for r in zoo.runs if r.parent and r.parent_tags == ("mlflow.parentRunId",))
    alias = {rid: a for a, rid in view.aliases.items()}[child.run_id(zoo.spec.seed)]
    out = run_plan([Call("run", {"alias": alias})], db)[0].out
    if "parent" not in out:
        pytest.xfail("sync maps only lineage.parent to runs.parent_run_id; mlflow.parentRunId is ignored")


def test_card_does_not_claim_no_metrics(tmp_path):
    """A run that logged only unknown-direction metrics must not be described as metric-less."""
    zoo = build(ZooSpec(seed=1, scale=Scale(1, 6, 5), metric_names=("no_hint",), directions=("unknown",)))
    db = tmp_path / "mirror.duckdb"
    mirror_pipeline(zoo, db)
    alias = sorted(DBView.load(db).aliases, key=lambda a: int(a[1:]))[0]
    out = run_plan([Call("run", {"alias": alias})], db)[0].out
    if "no metrics logged" in out:
        pytest.xfail("digest card says 'no metrics logged' when no metric has a known direction")


def test_default_metric_without_val_accuracy(tmp_path):
    zoo = build(ZooSpec(seed=1, scale=SMALL, metric_names=("prefixed",), directions=("domain",)))
    db = tmp_path / "mirror.duckdb"
    mirror_pipeline(zoo, db)
    out = run_plan([Call("leaderboard", {"experiment": zoo.experiments[0]})], db)[0].out
    if "not found" in out:
        pytest.xfail("leaderboard default metric is hard-coded to val_accuracy")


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


def test_deleted_run_alias_after_resync(tmp_path):
    """Delete a run in MLflow, re-sync, re-digest: its old alias must give a short message."""
    from mlflow.tracking import MlflowClient
    from mlflow_agent_retrieval.sync import sync

    zoo = build(ZooSpec(seed=3, scale=Scale(1, 4, 4)))
    ids, db = mlflow_pipeline(zoo, tmp_path)
    alias = {rid: a for a, rid in DBView.load(db).aliases.items()}
    gone, kept = alias[ids["e0-r1"]], alias[ids["e0-r2"]]
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    MlflowClient(tracking_uri=uri).delete_run(ids["e0-r1"])
    sync(tracking_uri=uri, db_path=db, workers=2, executor="thread")
    digest_db(db)
    after = DBView.load(db)
    assert after.aliases[kept] == ids["e0-r2"]  # surviving aliases are stable
    res = run_plan([Call("run", {"alias": gone}), Call("compare", {"runs": [gone, kept]})], db)
    crashed = [r for r in res if r.error or "KeyError" in (r.out or "")]
    if crashed:
        pytest.xfail("run_aliases keeps deleted runs, so their alias resolves to a missing "
                     f"run_id and the tool reports a KeyError: {crashed[0].out!r}")


@pytest.mark.slow
@pytest.mark.parametrize("scale", ["many_runs", "many_exps", "wide", "long"])
def test_large_shape_output_limits(tmp_path, scale):
    zoo = build(ZooSpec(scale=SCALES[scale]))
    db = tmp_path / "mirror.duckdb"
    mirror_pipeline(zoo, db)
    replies, failures = _run(zoo, db)
    assert replies
    hard = [f for f in failures if f.inv in {"inv1", "inv2", "uuid", "ghost"}]
    quadratic = [f for f in hard if "Unable to allocate" in f.detail]
    assert not [f for f in hard if f not in quadratic], "\n".join(map(str, hard))
    if quadratic:
        pytest.xfail("noise_level builds an N x N x params distance matrix (O(N^2) memory): "
                     + quadratic[0].detail[:160])
