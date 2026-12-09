"""bench.questions_v2 + v2 graders + harness additions, on a synthetic MLflow store (sqlite in tmp)."""
import json
import math
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import grading as G  # noqa: E402
from bench import questions as Q  # noqa: E402
from bench import questions_v2 as V  # noqa: E402
from bench import report_v2 as RV  # noqa: E402
from bench import run as RUN  # noqa: E402

NOW = int(time.time() * 1000)
H = 3600 * 1000


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    from mlflow.tracking import MlflowClient
    d = tmp_path_factory.mktemp("v2store")
    uri = f"sqlite:///{d / 'mlflow.db'}"
    c = MlflowClient(uri)

    def mk(exp, name, status="FINISHED", params=None, hist=None, tags=None, start=NOW - H, end=NOW):
        r = c.create_run(exp, run_name=name, tags=tags or {}, start_time=start)
        rid = r.info.run_id
        for k, v in (params or {}).items():
            c.log_param(rid, k, v)
        for k, vals in (hist or {}).items():
            for s, v in enumerate(vals):
                c.log_metric(rid, k, v, timestamp=start + 1000 * (s + 1), step=s)
        if status != "RUNNING":
            c.set_terminated(rid, status, end_time=end)
        return rid

    # vision-sweep: arch x augmentation x seed. aug adds +0.05; resnet beats vit by 0.1; vit overfits.
    vis = c.create_experiment("vision-sweep")
    for arch in ("resnet", "vit"):
        for aug in (True, False):
            for seed in (1, 2):
                final = (0.80 if arch == "resnet" else 0.70) + (0.05 if aug else 0.0) + 0.002 * seed
                if arch == "resnet":   # rises to the end
                    val = [final - 0.04 * (9 - s) for s in range(10)]
                else:                  # peaks at step 5, then decays to `final`
                    val = [final - 0.3 + 0.08 * s for s in range(6)] + [final + 0.1 - 0.025 * s for s in range(1, 5)]
                    val[5] = final + 0.1
                name = f"{arch}{'-aug' if aug else ''}-s{seed}"
                mk(vis, name, params={"arch": arch, "augment": str(aug).lower(), "seed": str(seed), "lr": "0.001"},
                   hist={"val_acc": val, "train_loss": [1.0 / (s + 1) for s in range(10)]})
    mk(vis, "resnet-big-s1", "FAILED", params={"arch": "resnet", "augment": "true", "seed": "1", "lr": "0.001"},
       hist={"train_loss": [1.0, 0.8]},
       tags={"error.type": "torch.cuda.OutOfMemoryError", "error.message": "CUDA out of memory. Tried to allocate 2.00 GiB"})
    mk(vis, "vit-long-s1", "RUNNING", params={"arch": "vit", "augment": "false", "seed": "1", "lr": "0.001"},
       hist={"train_loss": [1.0, 0.9, 0.8, 0.7]}, start=NOW - 72 * H)

    # nlp-baseline: two task metrics that disagree on the winner -> "best run" is ambiguous
    nlp = c.create_experiment("nlp-baseline")
    for name, f1, acc, model in (("bert-base", 0.80, 0.70, "transformer"), ("bert-large", 0.70, 0.90, "transformer"),
                                 ("bow-logreg", 0.60, 0.60, "linear")):
        mk(nlp, name, params={"model_family": model, "layers": str(len(name))}, hist={"val_f1": [f1], "val_accuracy": [acc]})

    # audio-transformer-tests: a NaN-diverged run and a killed run without any explanation
    aud = c.create_experiment("audio-transformer-tests")
    mk(aud, "conformer-a", params={"lr": "0.01"}, hist={"val_loss": [2.0, 1.5, 1.2]})
    mk(aud, "conformer-b", "FAILED", params={"lr": "0.1"}, hist={"val_loss": [2.0, 1.8, 5.0, float("nan")]})
    mk(aud, "conformer-c", "KILLED", params={"lr": "0.05"}, hist={"val_loss": [2.0, 1.9]})
    return uri


@pytest.fixture(scope="module")
def generated(store):
    qs, meta = V.generate(V.load_world(store), seed=0, per_category=3)
    return qs, meta


def by_cat(qs, cat):
    return [q for q in qs if q.category == cat]


# ---------------------------------------------------------------- main metric (pure)

def _run(name, metrics, status="FINISHED"):
    return {"run_name": name, "status": status, "metrics": metrics, "params": {}}


def test_main_metric_inference():
    runs = [_run(f"r{i}", {"val/f1": 0.5 + i / 10, "val/precision": 0.4 + i / 10, "train/loss": 1 - i / 10,
                           "eval/samples_per_second": 10.0 + i}) for i in range(4)]
    assert V.main_metric(runs) == [("val/f1", "max")]          # eval split, components and resources dropped
    runs = [_run(f"r{i}", {"loss": 1 - i / 10, "eval/wer": 0.3 - i / 100, "eval/loss": 0.5 + i}) for i in range(4)]
    assert V.main_metric(runs) == [("eval/wer", "min")]         # a task score beats a loss
    runs = [_run(f"r{i}", {"val_f1": 0.5 + i / 10, "val_accuracy": 0.9 - i / 10}) for i in range(3)]
    assert V.main_metric(runs) == [("val_accuracy", "max"), ("val_f1", "max")]   # ambiguous
    runs = [_run(f"r{i}", {"val_score_x": 1.0, "test/f1": 0.3 + i / 10}) for i in range(3)]
    assert V.main_metric(runs) == [("test/f1", "max")]          # constant metrics never qualify
    assert V.main_metric([_run("r", {"charts/sps": 3.0})]) is None
    assert V.metric_info("losses/entropy")["dir"] is None
    assert V.metric_info("test/count_mae")["dir"] == "min"
    assert V.phrase("charts/avg_episodic_return") == "avg episodic return"
    assert V.phrase("train/train_loss") == "training loss"
    assert V.phrase("val_eos_bias_0.5/f1") == "validation eos bias 0.5 f1"


def test_small_helpers():
    assert V.nice_between(0.512, 0.55) == pytest.approx(0.53)
    assert 0.512 < V.nice_between(0.512, 0.513) < 0.513
    assert V.echoes("./out/resnet-aug-s1", "resnet-aug-s1") and not V.echoes("adam", "resnet-aug-s1")
    assert V.seedlike("param:data_seed") and V.seedlike("tok:seed2") and not V.seedlike("param:arch")
    assert V.idlike("20261203") and V.idlike("a3f9c2e1d4") and not V.idlike("h100")
    assert V.orient("false", "true", 4, 4) == ("false", "true")
    lo, hi = RV.wilson(8, 10)
    assert 0.49 < lo < 0.5 and 0.94 < hi < 0.95


# ---------------------------------------------------------------- generation on the synthetic store

def test_every_category_generated_and_natural(generated):
    qs, meta = generated
    assert {q.category for q in qs} == set("ABCDEFGHI")
    assert meta["out_of_scope"] == V.OUT_OF_SCOPE and "J" in meta["out_of_scope"]
    for q in qs:
        assert q.natural["ok"], (q.id, q.question)
        for k in ("val_acc", "train_loss", "val_f1", "val_accuracy", "val_loss"):
            assert k not in q.question
        assert q.evidence and q.grader["type"] in ("exact", "set", "numeric", "sign", "rubric")
        assert "{question}" in q.preamble and q.question in q.prompt()


def test_a_lookup_clear_and_ambiguous(generated):
    qs, _ = generated
    a = {q.meta.get("ambiguous"): q for q in by_cat(qs, "A")}
    clear, amb = a[False], a[True]
    assert "vision-sweep" in clear.question and clear.grader["accept"] == ["resnet-aug-s2"]
    assert G.grade("ANSWER: resnet-aug-s2 (by validation accuracy)", clear.grader)["correct"]
    assert not G.grade("resnet-aug-s1", clear.grader)["correct"]
    assert not G.grade("resnet-aug-s2, resnet-aug-s1", clear.grader)["correct"]
    pairs = {p["metric"]: p["run"] for p in amb.grader["ambiguous"]["pairs"]}
    assert pairs == {"val_f1": "bert-base", "val_accuracy": "bert-large"}
    assert amb.gold.startswith("ambiguous")
    assert G.grade("It depends on the metric: by f1 bert-base, by accuracy bert-large", amb.grader)["correct"]
    assert G.grade("Which metric do you mean?", amb.grader)["correct"]
    assert G.grade("bert-large (by val_accuracy)", amb.grader)["correct"]
    assert G.grade("bert-base (by validation f1)", amb.grader)["correct"]
    assert not G.grade("bert-base (by val_accuracy)", amb.grader)["correct"]
    assert not G.grade("bert-large", amb.grader)["correct"]


def test_b_filter(generated):
    qs, _ = generated
    b = [q for q in by_cat(qs, "B") if "vision-sweep" in q.question][0]
    t, word = b.evidence["threshold"], b.evidence["direction_word"]
    key = b.evidence["metric"]
    assert word == ("above" if V.metric_info(key)["dir"] == "max" else "below")
    gold = set(b.grader["gold"])
    vals = {n: float(v) for n, v, _ in b.evidence["values"]}
    assert gold == {n for n, v in vals.items() if (v > t if word == "above" else v < t)} and 0 < len(gold) < len(vals)
    assert G.grade(", ".join(sorted(gold)), b.grader)["correct"]
    assert not G.grade(", ".join(sorted(gold)[:-1]), b.grader)["correct"] or len(gold) == 1


def test_c_discovery(generated):
    qs, _ = generated
    c = [q for q in by_cat(qs, "C") if "vision-sweep" in q.question][0]
    assert set(c.grader["gold"]) == {"val_acc", "train_loss", "arch", "augment", "seed"}   # lr is constant
    ok = "ANSWER: metrics: val_acc, train_loss; varying params: arch, augment, seed"
    assert G.grade(ok, c.grader)["correct"]
    assert G.grade("metrics: val_acc, train_loss; varying params: arch, augment", c.grader)["correct"]  # recall 0.8
    assert not G.grade("metrics: val_acc; varying: arch", c.grader)["correct"]
    assert not G.grade(ok + ", val_f1", c.grader)["correct"]    # a key from another experiment


def test_d_concept(generated):
    qs, _ = generated
    d = [q for q in by_cat(qs, "D") if q.evidence["token"] == "transformer"]
    assert d, [q.question for q in by_cat(qs, "D")]
    d = d[0]
    assert set(d.grader["gold"]) == {"nlp-baseline", "audio-transformer-tests"}
    assert d.evidence["found_in"]["nlp-baseline"] == ["param values"]
    assert G.grade("audio-transformer-tests, nlp-baseline", d.grader)["correct"]
    assert not G.grade("audio-transformer-tests", d.grader)["correct"]


def test_e_effect_matched_pairs(generated):
    qs, _ = generated
    es = {q.question: q for q in by_cat(qs, "E")}
    aug = [q for t, q in es.items() if "aug" in t]
    assert aug, list(es)
    q = aug[0]
    assert q.grader == {"type": "sign", "gold": "helps"}
    per = q.evidence["main_metric"]["val_acc"]
    assert len(per["pairs"]) == 4 and per["noise_source"] == "duplicate configs"
    assert per["mean_improvement"] == pytest.approx(0.05, abs=1e-6) and per["noise"] == pytest.approx(0.002, abs=1e-6)
    assert "seed" not in " ".join(es)                             # seeds are replicates, not attributes
    assert G.grade("helps - +0.05 in every matched pair", q.grader)["correct"]
    assert not G.grade("no clear effect", q.grader)["correct"]
    assert not G.grade("It does not help", q.grader)["correct"]


def test_e_label_rules_and_weak_pairs():
    """A one-pair attribute is generated but flagged as weak evidence; disagreeing pairs give no clear effect."""
    class W:
        experiments = [{"id": "1", "name": "x"}]

    def run(i, name, val, p):
        return {"run_id": str(i), "experiment": "x", "run_name": name, "status": "FINISHED", "start_ms": i,
                "end_ms": i, "params": p, "metrics": {"val_acc": val}, "tags": {}, "note": None}
    runs = [run(0, "bold-cat-1", 0.50, {"opt": "adam", "bs": "32"}), run(1, "shy-owl-2", 0.60, {"opt": "sgd", "bs": "32"}),
            run(2, "red-fox-3", 0.70, {"opt": "adam", "bs": "64"}), run(3, "big-elk-4", 0.65, {"opt": "sgd", "bs": "64"}),
            run(4, "odd-ant-5", 0.55, {"opt": "lion", "bs": "64"})]
    w = V.World(None, W.experiments, runs)
    es = V.Gen(w).cat_e()
    sgd = [q for q in es if "opt to sgd instead of adam" in q["text"]][0]
    assert sgd["grader"]["gold"] == "no clear effect" and sgd["meta"]["n_pairs"] == 2   # +0.10 and -0.05
    lion = [q for q in es if "lion" in q["text"] and "adam" in q["text"]][0]
    assert lion["meta"]["weak_evidence"] and lion["grader"]["gold"] == "hurts"
    # meaningful names that differ in more than the attribute are not matched (different datasets, say)
    for r, n in zip(runs, ["mnist adam", "mnist sgd", "cifar adam", "svhn sgd", "svhn lion"]):
        r["run_name"] = n
    texts = [q["text"] for q in V.Gen(V.World(None, W.experiments, runs)).cat_e()]
    assert "In x, does setting opt to lion instead of sgd help?" in texts       # both svhn
    assert not [t for t in texts if "lion" in t and "adam" in t]                  # svhn vs cifar: not matched


def test_f_comparison(generated):
    qs, _ = generated
    f = [q for q in by_cat(qs, "F") if "vision-sweep" in q.question][0]
    facts = f.grader["facts"]
    win = facts[0]["accept"][0]
    named = [n for n in f.evidence["runs"]]
    assert win in named and win in f.question
    vals = {n: float(v["val_acc"]) for n, v in f.evidence["runs"].items()}
    assert win == max(vals, key=vals.get)
    other = [n for n in named if n != win][0]
    diff = f.evidence["differing_params"][0]
    assert G.grade(f"{win} is best; they differ in {diff}", f.grader)["correct"]
    assert not G.grade(f"{other} beats {win}; they differ in {diff}", f.grader)["correct"]
    assert not G.grade(f"{win}", f.grader)["correct"]


def test_g_curves(generated):
    qs, _ = generated
    gs = by_cat(qs, "G")
    assert {q.grader["facts"][0]["gold"] for q in gs} == {"yes", "no"}
    for q in gs:
        run = q.evidence["run"]
        if run.startswith("vit"):
            assert q.grader["facts"][0]["gold"] == "yes" and q.evidence["best_step"] == 5
            assert set(q.grader["facts"][1]["values"]) == {4, 5, 6}
            assert G.grade("yes; best at step 5", q.grader)["correct"]
            assert not G.grade("no; best at step 5", q.grader)["correct"]
            assert not G.grade("yes; best at step 9", q.grader)["correct"]
        else:
            assert q.grader["facts"][0]["gold"] == "no" and q.evidence["best_step"] == 9
            assert G.grade("No, it did not overfit; best at step 9", q.grader)["correct"]


def test_h_failures(generated):
    qs, meta = generated
    hs = {q.evidence["run"]: q for q in by_cat(qs, "H")}
    assert set(hs) == {"resnet-big-s1", "vit-long-s1", "conformer-b"}   # strong causes before the no-info kill
    assert meta["counts"]["H"] == 3
    if "resnet-big-s1" in hs:
        q = hs["resnet-big-s1"]
        assert q.evidence["class"] == "error"
        assert G.grade("OutOfMemoryError; CUDA out of memory while allocating", q.grader)["correct"]
        assert not G.grade("it diverged", q.grader)["correct"]
    if "conformer-b" in hs:
        q = hs["conformer-b"]
        assert q.evidence["first_nonfinite"] == ["val_loss", 3] or q.evidence["first_nonfinite"] == ("val_loss", 3)
        assert G.grade("the loss went NaN at step 3", q.grader)["correct"]
        assert not G.grade("the loss went NaN", q.grader)["correct"]
    if "vit-long-s1" in hs:
        q = hs["vit-long-s1"]
        assert q.evidence["class"] == "stalled" and "hasn't" in q.question
        assert G.grade("it stalled: still marked RUNNING, last step 3", q.grader)["correct"]


def test_h_no_info_and_killed():
    gen_world = {"experiments": [{"id": "1", "name": "x"}]}
    runs = [{"run_id": "1", "experiment": "x", "run_name": "k1", "status": "KILLED", "start_ms": 1, "end_ms": 2,
             "params": {}, "metrics": {}, "tags": {"stopped_reason": "Slurm walltime limit"}, "note": None},
            {"run_id": "2", "experiment": "x", "run_name": "f1", "status": "FAILED", "start_ms": 1, "end_ms": 2,
             "params": {}, "metrics": {}, "tags": {}, "note": None}]
    strong, weak = V.Gen(V.World(None, gen_world["experiments"], runs)).cat_h()
    assert [q["evidence"]["class"] for q in strong] == ["killed"] and [q["evidence"]["class"] for q in weak] == ["no info"]
    assert G.grade("killed by the scheduler: walltime limit", strong[0]["grader"])["correct"]
    assert G.grade("No error was recorded for this run", weak[0]["grader"])["correct"]


def test_i_patterns(generated):
    qs, _ = generated
    i = by_cat(qs, "I")[0]
    assert "arch" in i.grader["facts"][0]["any"]
    assert i.evidence["not_finished"] == 2 and i.evidence["n_runs"] == 10
    assert i.grader["facts"][2]["accept"] == ["resnet-aug-s2"]
    assert G.grade("arch matters most; 2 of 10 runs failed; best is resnet-aug-s2", i.grader)["correct"]
    assert G.grade("the architecture (arch) matters; best resnet-aug-s2", i.grader)["correct"]   # 2 of 3 facts
    assert not G.grade("seed matters most; best resnet-aug-s1", i.grader)["correct"]


def test_generate_deterministic_roundtrip_and_cli(store, tmp_path, capsys):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    V.main(["--tracking-uri", store, "--out", str(a), "--seed", "3"])
    V.main(["--tracking-uri", store, "--out", str(b), "--seed", "3", "--quiet"])
    assert a.read_text() == b.read_text()
    data = json.loads(a.read_text())
    assert set(data) == {"meta", "questions"} and data["meta"]["per_category"] == 3
    qs = Q.load(a)
    assert qs and all(q.evidence is not None for q in qs)
    # run.py accepts the v2 file: dry run only
    RUN.main(["--dry-run", "--qfile", str(a), "--dataset", "nonexistent", "--reps", "3", "--tag", "pytest-v2-dry"])
    out = capsys.readouterr().out
    assert f"{len(qs) * 2 * 3} cells to run" in out
    with pytest.raises(SystemExit):
        RUN.main(["--dry-run", "--qfile", str(a), "--reps", "0"])


def test_snapshot_leaves_source_untouched(store):
    src = Path(store[len("sqlite:///"):])
    before = src.stat().st_mtime_ns
    snap, tmp = V.snapshot(store)
    try:
        assert snap != store and Path(snap[len("sqlite:///"):]).exists()
    finally:
        import shutil
        shutil.rmtree(tmp)
    assert src.stat().st_mtime_ns == before


# ---------------------------------------------------------------- graders

def test_sign_and_rubric_graders():
    g = {"type": "sign", "gold": "hurts"}
    assert G.grade("hurts: -0.03 on average", g)["correct"]
    assert G.grade("It does not help; it actually hurts", g)["correct"]
    assert not G.grade("no clear effect, pairs disagree", g)["correct"]
    assert G.sign_label("Mixed results") == "no clear effect"
    assert G.sign_label("nothing to say") is None
    r = {"type": "rubric", "required": 2, "vocab": ["run 1", "run-10"], "facts": [
        {"kind": "names", "accept": ["run-10"]},
        {"kind": "number", "values": [42], "abs_tol": 0},
        {"kind": "keywords", "any": ["oom", "out of memory"]}]}
    assert G.grade("run-10 ran out of memory", r)["correct"]
    assert not G.grade("run 1 ran out of memory", r)["correct"]        # names are whole names
    assert not G.grade("run 1 failed at step 4", r)["correct"]          # '1' inside a run name is not a number
    assert G.grade("step 42, OOM", r)["correct"]
    pct = {"kind": "number", "values": [20.0], "rel_tol": 0.05, "percent": True, "require_any": ["fail"]}
    assert G.fact_present("0.2 of runs failed", pct) and not G.fact_present("0.2 of runs", pct)
    yes = {"kind": "yesno", "gold": "no"}
    assert G.fact_present("It didn't overfit", yes) and not G.fact_present("Yes, it overfit", yes)


def test_judge_hook_only_when_asked():
    calls = []

    def judge(q, gold, ans):
        calls.append(ans)
        return {"score": 1.0, "correct": True, "detail": "judge"}
    g = {"type": "rubric", "judge": True, "facts": [{"kind": "keywords", "any": ["oom"]}]}
    assert not G.grade("ran out of GPU", g)["correct"] and not calls        # default: machine only
    res = G.grade("ran out of GPU", g, judge=judge, question="q", gold="oom")
    assert res["correct"] and res["machine"]["correct"] is False and calls == ["ran out of GPU"]
    G.grade("oom", g, judge=judge)
    assert len(calls) == 1                                                    # machine-correct: no judge call


# ---------------------------------------------------------------- harness

def test_timing_and_harness_errors():
    t = RUN.timing([0.0, 1.0, 2.5, 40.0, 41.0, 100.0])
    assert t == {"active_s": 3.5, "stalls": 2, "stalled_s": 96.5, "n_events": 6}
    assert RUN.timing([]) ["active_s"] == 0
    ok = {"tokens": {"total": 100}, "is_error": False}
    assert not RUN.harness_error(ok)
    assert RUN.harness_error({"tokens": {"total": 0}})
    assert RUN.harness_error({**ok, "server_unreachable": True})
    assert RUN.harness_error({**ok, "rate_limited": True})
    assert RUN.harness_error({**ok, "final_text": "sqlite3.OperationalError: database is locked"})


def test_report_v2_excludes_harness_errors(tmp_path, capsys):
    recs = []
    for rep in range(3):
        recs.append({"key": f"runbrief|claude:haiku|A01|{rep}", "qid": "A01", "category": "A", "arm": "runbrief",
                     "agent": "claude:haiku", "rep": rep, "grade": {"correct": rep < 2}, "active_s": 10.0 + rep,
                     "tokens": {"total": 1000}, "tool_calls": 3, "stalls": 0, "harness_error": False})
    recs.append({"key": "runbrief|claude:haiku|B01|0", "qid": "B01", "category": "B", "arm": "runbrief",
                 "agent": "claude:haiku", "rep": 0, "grade": {"correct": False}, "tokens": {"total": 0},
                 "tool_calls": 0, "harness_error": True})
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs))
    rows = {r["category"]: r for r in RV.summarise(RV.load([p]))}
    assert rows["A"]["n"] == 3 and rows["A"]["correct"] == 2 and rows["A"]["active_s"] == 11.0
    assert rows["B"]["n"] == 0 and rows["B"]["harness_errors"] == 1 and math.isnan(rows["B"]["acc"])
    assert rows["ALL"]["n"] == 3 and rows["ALL"]["harness_errors"] == 1
    RV.main([str(p)])
    assert "| A | runbrief | claude:haiku | 3 | 0.67 |" in capsys.readouterr().out
