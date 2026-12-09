"""Benchmark questions with machine-checkable gold answers.

Gold answers are computed from what a user could see in MLflow (run names, status, params, latest
metrics, tags) plus `data/ground_truth/injections.parquet` (the benchmark is the only reader).

    uv run python -m bench.questions                # writes bench/questions.json and prints a summary
    uv run python -m bench.questions --seed 1 --out other.json

Generation is split in two: `load_world()` (I/O: MLflow + ground truth) and `generate(world)` (pure),
so tests can run `generate` on a small synthetic world.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "bench" / "questions.json"
NUMERIC_HPS = ["learning_rate", "batch_size", "weight_decay", "momentum", "max_units", "num_layers", "max_dropout"]
METRICS = ["val_accuracy", "test_accuracy", "train_accuracy", "val_cross_entropy", "loss"]

PREAMBLE = (
    "You have access to an MLflow tracking server through the tools available to you. It holds "
    "hyperparameter-sweep experiments named lcbench/<dataset>, one run per config, run names like cfg-123. "
    "Accuracies are in percent (0-100). Use the tools to find the answer; do not guess.\n\n"
    "Question: {question}\n\n"
    "End your reply with exactly one final line of the form:\nANSWER: <answer>\n{fmt}"
)


@dataclass
class Question:
    id: str
    category: str
    question: str
    fmt: str                 # answer-format instruction shown to the agent
    grader: dict
    gold: str                # human-readable gold answer (for reports and the LLM judge)
    meta: dict = field(default_factory=dict)
    preamble: str | None = None   # dataset-specific prompt template; None = the LCBench PREAMBLE
    evidence: dict | None = None  # v2: facts the gold was computed from (for hand checking)
    natural: dict | None = None   # v2: phrasing checks (no metric key / direction words in the question)

    def prompt(self) -> str:
        return (self.preamble or PREAMBLE).format(question=self.question, fmt=self.fmt)


# ---------------------------------------------------------------- world loading (I/O)

def load_world(tracking_uri: str | None = None, ground_truth: Path | None = None) -> dict:
    """Read every run of every lcbench/* experiment via MlflowClient, plus the injection ground truth."""
    from mlflow.entities import ViewType
    from mlflow.tracking import MlflowClient

    sys.path.insert(0, str(ROOT / "src"))
    from runbrief import config

    client = MlflowClient(tracking_uri or config.tracking_uri())
    gt_path = ground_truth or config.DATA / "ground_truth" / "injections.parquet"
    exps = [e for e in client.search_experiments(view_type=ViewType.ALL) if e.name.startswith("lcbench/")]
    rows = []
    for e in exps:
        token = None
        while True:
            page = client.search_runs([e.experiment_id], run_view_type=ViewType.ALL, max_results=1000, page_token=token)
            for r in page:
                t, p, m = r.data.tags, r.data.params, r.data.metrics
                row = dict(run_id=r.info.run_id, experiment=e.name, dataset=e.name.split("/", 1)[1],
                           run_name=r.info.run_name or t.get("mlflow.runName"), status=r.info.status,
                           start_ms=r.info.start_time, end_ms=r.info.end_time,
                           note=t.get("mlflow.note.content"), error_type=t.get("error.type"),
                           error_message=t.get("error.message"), parent_run_id=t.get("lineage.parent"),
                           config_id=int(t["source.config_id"]) if "source.config_id" in t else None)
                for h in NUMERIC_HPS:
                    row[h] = float(p[h]) if h in p else np.nan
                for k in METRICS:
                    row[k] = m.get(k, np.nan)
                rows.append(row)
            token = page.token
            if not token:
                break
    runs = pd.DataFrame(rows)
    inj = pd.read_parquet(gt_path) if Path(gt_path).exists() else pd.DataFrame(
        columns=["run_id", "experiment_name", "dataset", "config_id", "kind", "epoch", "details"])
    return {"runs": runs, "injections": inj}


# ---------------------------------------------------------------- helpers

def _fmt(x: float) -> str:
    return f"{x:.4g}"


def _finished(runs: pd.DataFrame, exp: str | None = None, metric: str = "val_accuracy",
              exclude: set | None = None) -> pd.DataFrame:
    df = runs[(runs.status == "FINISHED") & np.isfinite(runs[metric].astype(float))]
    if exclude:
        df = df[~df.run_id.isin(exclude)]
    return df if exp is None else df[df.experiment == exp]


def _is_oom(et) -> bool:
    return isinstance(et, str) and "outofmemory" in et.lower().replace(" ", "")


def _spearman(x: pd.Series, y: pd.Series) -> float:
    if x.nunique() < 3:
        return 0.0
    r = x.rank().corr(y.rank())
    return 0.0 if r is None or math.isnan(r) else float(r)


CRASH_KEYWORDS = [
    ("No space left", [["no space", "disk full", "disk space", "space left", "out of disk"]]),
    ("DataLoader worker", [["dataloader", "data loader"], ["killed", "sigkill", "signal", "oom killer", "memory"]]),
    ("Expected input batch_size", [["batch size", "batch_size", "batch"], ["mismatch", "match", "expected"]]),
    ("'scheduler'", [["scheduler"]]),
    ("illegal memory access", [["illegal memory", "cuda error"]]),
    ("Connection reset", [["connection reset", "connection", "network"]]),
]
KIND_KEYWORDS = {
    "oom": [["out of memory", "oom", "outofmemory", "out-of-memory"]],
    "nan_divergence": [["nan", "diverg"]],
    "time_limit": [["time limit", "timelimit", "timeout", "timed out", "wall", "slurm"]],
}
OOM_NOTE_RE = re.compile(r"\boom\b|oom'd|out of (?:gpu )?memory|ran out of gpu memory|fit in memory", re.I)
OVERFIT_NOTE_RE = re.compile(r"overfit", re.I)


# ---------------------------------------------------------------- generation (pure)

def generate(world: dict, seed: int = 0) -> list[Question]:
    runs: pd.DataFrame = world["runs"].copy()
    inj: pd.DataFrame = world["injections"]
    rng = np.random.default_rng(seed)
    name = dict(zip(runs.run_id, runs.run_name))
    real_div = set(inj.loc[inj.kind == "real_divergence", "run_id"]) if len(inj) else set()
    exps = sorted(runs.experiment.unique())
    qs: list[Question] = []

    def add(cat, text, fmt, grader, gold, **meta):
        qs.append(Question(f"q{len(qs) + 1:02d}", cat, text, fmt, grader, str(gold), meta))

    def pick(seq):
        seq = list(seq)
        return seq[int(rng.integers(len(seq)))] if seq else None

    def ranked(exp, metric="val_accuracy"):
        return _finished(runs, exp, metric, real_div).sort_values(metric, ascending=False)

    def clear_best(metric="val_accuracy", gap=0.05):
        """Experiments whose top run beats the runner-up by `gap` points (unambiguous top-1)."""
        out = []
        for e in exps:
            r = ranked(e, metric)
            if len(r) >= 2 and r[metric].iloc[0] - r[metric].iloc[1] >= gap:
                out.append(e)
        return out

    # ---- best run / config ------------------------------------------------
    used = []
    e = pick(clear_best()) or exps[0]
    used.append(e)
    top = ranked(e).iloc[0]
    add("best", f"In experiment {e}, which finished run has the highest final val_accuracy?",
        "Give the run name only, e.g. `ANSWER: cfg-42`.",
        {"type": "exact", "accept": [top.run_name, top.run_id]}, top.run_name, experiment=e)

    e = pick([x for x in exps if x not in used]) or exps[0]
    used.append(e)
    r = ranked(e, "test_accuracy")
    k3 = r.head(3)
    add("best", f"In experiment {e}, list the 3 finished runs with the highest final test_accuracy.",
        "Give a comma-separated list of run names, e.g. `ANSWER: cfg-1, cfg-2, cfg-3`.",
        {"type": "set", "gold": k3.run_name.tolist(), "kind": "run", "mode": "f1", "threshold": 1.0},
        ", ".join(k3.run_name), experiment=e)

    e = pick([x for x in exps if x not in used]) or exps[0]
    used.append(e)
    v = ranked(e).val_accuracy.iloc[0]
    add("best", f"What is the best final val_accuracy reached by any finished run in experiment {e}?",
        "Give the number in percent with 2 decimals, e.g. `ANSWER: 87.12`.",
        {"type": "numeric", "value": float(v), "abs_tol": 0.06}, f"{v:.3f}", experiment=e)

    e = pick([x for x in clear_best() if x not in used]) or pick(exps)
    used.append(e)
    top = ranked(e).iloc[0]
    add("best", f"What learning_rate does the finished run with the highest final val_accuracy in {e} use?",
        "Give the number only, e.g. `ANSWER: 0.0123`.",
        {"type": "numeric", "value": float(top.learning_rate), "rel_tol": 0.02},
        f"{_fmt(top.learning_rate)} ({top.run_name})", experiment=e)

    # ---- hyperparameter importance / direction ----------------------------
    cand = []
    for e in exps:
        f = _finished(runs, e, exclude=real_div)
        rhos = {h: _spearman(f[h], f.val_accuracy) for h in NUMERIC_HPS if h in f}
        srt = sorted(rhos, key=lambda h: -abs(rhos[h]))
        if len(srt) >= 2 and abs(rhos[srt[0]]) >= 1.5 * abs(rhos[srt[1]]) and abs(rhos[srt[0]]) > 0.3:
            cand.append((e, srt[0], rhos[srt[0]]))
    if cand:
        e, h, rho = cand[int(rng.integers(len(cand)))]
        add("importance", f"In experiment {e}, which hyperparameter has the strongest influence on final "
            f"val_accuracy (among finished runs)? Candidates: {', '.join(NUMERIC_HPS)}.",
            "Give the hyperparameter name only, e.g. `ANSWER: momentum`.",
            {"type": "choice", "options": NUMERIC_HPS, "gold": h}, f"{h} (spearman {rho:+.2f})", experiment=e)
    dcand = []
    for e in exps:
        f = _finished(runs, e, exclude=real_div)
        for h in NUMERIC_HPS:
            rho = _spearman(f[h], f.val_accuracy)
            if abs(rho) > 0.4:
                dcand.append((e, h, rho))
    if dcand:
        e, h, rho = dcand[int(rng.integers(len(dcand)))]
        gold = "higher" if rho > 0 else "lower"
        add("importance", f"In experiment {e}, do higher or lower values of {h} tend to give better final "
            "val_accuracy among finished runs?", "Answer `higher` or `lower`.",
            {"type": "choice", "options": ["higher", "lower"], "gold": gold}, f"{gold} (spearman {rho:+.2f})",
            experiment=e)

    # ---- failures -----------------------------------------------------------
    runs["is_oom"] = runs.error_type.map(_is_oom)
    oom_by_exp = runs[runs.is_oom].groupby("experiment").size()
    e = pick(oom_by_exp.index) or exps[0]
    n = int(oom_by_exp.get(e, 0))
    add("failures", f"How many runs in experiment {e} failed with a CUDA out-of-memory error?",
        "Give an integer.", {"type": "numeric", "value": n, "abs_tol": 0}, n, experiment=e)

    okx = [x for x in oom_by_exp.index if 2 <= oom_by_exp[x] <= 10 and x != e] or list(oom_by_exp.index)
    if okx:
        e2 = pick(okx)
        bs = sorted({int(b) for b in runs[(runs.experiment == e2) & runs.is_oom].batch_size})
        add("failures", f"In experiment {e2}, which batch_size values were used by the runs that ran out of "
            "GPU memory?", "Give a comma-separated list of distinct integers, e.g. `ANSWER: 64, 128`.",
            {"type": "set", "gold": bs, "kind": "number", "mode": "f1", "threshold": 0.8},
            ", ".join(map(str, bs)), experiment=e2)

    nan_n = int((runs.error_type == "FloatingPointError").sum())
    add("failures", "Across all lcbench experiments, how many runs failed because the loss became NaN?",
        "Give an integer.", {"type": "numeric", "value": nan_n, "abs_tol": 0}, nan_n)

    fail = runs[runs.error_type.notna() & (runs.status != "FINISHED")]
    mc = []
    for x in exps:
        c = fail[fail.experiment == x].error_type.value_counts()
        if len(c) >= 2 and c.iloc[0] > c.iloc[1]:
            mc.append((x, c.index[0], int(c.iloc[0])))
    if mc:
        x, et, cnt = mc[int(rng.integers(len(mc)))]
        opts = sorted(fail.error_type.unique())
        kind_word = {"torch.cuda.OutOfMemoryError": ["out of memory", "oom", "outofmemory"],
                     "FloatingPointError": ["nan", "floatingpointerror"],
                     "SlurmTimeLimit": ["time limit", "timelimit", "timeout", "slurm"]}.get(et, [et.lower()])
        add("failures", f"What is the most common failure type (error type) among failed or killed runs in "
            f"experiment {x}?", "Name the error type, e.g. `ANSWER: ValueError`.",
            {"type": "keywords", "groups": [kind_word + [et.lower()]]}, f"{et} ({cnt} runs)", experiment=x,
            options=opts)

    tl = runs[runs.error_type == "SlurmTimeLimit"].groupby("experiment").size()
    e = pick(tl.index) or exps[0]
    n = int(((runs.experiment == e) & (runs.status == "KILLED")).sum())
    add("failures", f"How many runs in experiment {e} were killed (status KILLED)?", "Give an integer.",
        {"type": "numeric", "value": n, "abs_tol": 0}, n, experiment=e)

    # ---- diagnose one run ---------------------------------------------------
    crashes = inj[inj.kind == "crash"] if len(inj) else inj
    if len(crashes):
        row = crashes.iloc[int(rng.integers(len(crashes)))]
        rr = runs[runs.run_id == row.run_id].iloc[0]
        groups = next((g for pat, g in CRASH_KEYWORDS if pat in (rr.error_message or "")),
                      [[str(rr.error_type).lower()]])
        add("diagnose", f"Why did run {rr.run_name} in experiment {rr.experiment} fail? Give the root cause.",
            "Give a one-sentence root cause.", {"type": "keywords", "groups": groups, "judge": True},
            str(rr.error_message).splitlines()[-1][:160], experiment=rr.experiment,
            run=rr.run_name)
        add("diagnose", f"What was the last epoch (metric step) that run {rr.run_name} in {rr.experiment} logged "
            "before it crashed?", "Give an integer step number.",
            {"type": "numeric", "value": int(row.epoch) - 1, "abs_tol": 0}, int(row.epoch) - 1,
            experiment=rr.experiment, run=rr.run_name)
    ooms = inj[inj.kind == "oom"] if len(inj) else inj
    if len(ooms):
        row = ooms.iloc[int(rng.integers(len(ooms)))]
        rr = runs[runs.run_id == row.run_id].iloc[0]
        add("diagnose", f"Run {rr.run_name} in {rr.experiment} did not finish. What went wrong, and which of its "
            "hyperparameters most likely caused it?", "Give a short sentence naming the cause and the hyperparameter(s).",
            {"type": "keywords", "groups": KIND_KEYWORDS["oom"] + [["batch", "max_units", "units", "width"]],
             "judge": True},
            f"CUDA OOM; batch_size={int(rr.batch_size)}, max_units={int(rr.max_units)}", experiment=rr.experiment,
            run=rr.run_name)
    nans = inj[inj.kind == "nan_divergence"] if len(inj) else inj
    if len(nans):
        row = nans.iloc[int(rng.integers(len(nans)))]
        rr = runs[runs.run_id == row.run_id].iloc[0]
        add("diagnose", f"At which epoch did the training loss of run {rr.run_name} in {rr.experiment} first "
            "become NaN?", "Give an integer epoch (metric step).",
            {"type": "numeric", "value": int(row.epoch), "abs_tol": 0}, int(row.epoch), experiment=rr.experiment,
            run=rr.run_name)

    # ---- stalled / zombie ---------------------------------------------------
    zomb = runs[runs.status == "RUNNING"]
    zc = zomb.groupby("experiment").size()
    e = pick(zc.index) or exps[0]
    gold = sorted(zomb[zomb.experiment == e].run_name)
    add("stalled", f"In experiment {e}, which runs look stalled: still marked as running but no longer making "
        "progress?", "Give a comma-separated list of run names (or `none`).",
        {"type": "set", "gold": gold, "kind": "run", "mode": "f1", "threshold": 1.0}, ", ".join(gold) or "none",
        experiment=e)
    add("stalled", "Across all lcbench experiments, how many runs are zombies (status RUNNING, never finished)?",
        "Give an integer.", {"type": "numeric", "value": len(zomb), "abs_tol": 0}, len(zomb))

    # ---- compare two runs ---------------------------------------------------
    e = pick(exps)
    f = _finished(runs, e, "test_accuracy", real_div)
    for _ in range(50):
        a, b = f.sample(2, random_state=int(rng.integers(1 << 31))).itertuples()
        if abs(a.test_accuracy - b.test_accuracy) > 1.0:
            break
    win = a if a.test_accuracy > b.test_accuracy else b
    add("compare", f"Compare runs {a.run_name} and {b.run_name} in experiment {e}: which one has the higher "
        "final test_accuracy?", "Give the run name only.",
        {"type": "choice", "options": [a.run_name, b.run_name], "gold": win.run_name},
        f"{win.run_name} ({a.run_name}={a.test_accuracy:.2f}, {b.run_name}={b.test_accuracy:.2f})", experiment=e)

    fin = _finished(runs, None, "val_accuracy", real_div)
    kids = fin[fin.parent_run_id.isin(set(fin.run_id))]
    if len(kids):
        kid = kids.iloc[int(rng.integers(len(kids)))]
        par = runs[runs.run_id == kid.parent_run_id].iloc[0]
        d = float(kid.val_accuracy - par.val_accuracy)
        add("compare", f"Run {kid.run_name} in {kid.experiment} was derived from a parent run. By how many "
            "percentage points does its final val_accuracy differ from its parent's (child minus parent)?",
            "Give a signed number with 2 decimals, e.g. `ANSWER: -1.25`.",
            {"type": "numeric", "value": d, "abs_tol": 0.06}, f"{d:+.3f} (parent {par.run_name})",
            experiment=kid.experiment, run=kid.run_name)
        kid2 = runs[runs.parent_run_id.notna() & (runs.run_id != kid.run_id)]
        kid2 = kid2.iloc[int(rng.integers(len(kid2)))]
        add("compare", f"Which run is the parent (lineage) of run {kid2.run_name} in {kid2.experiment}?",
            "Give the parent's run name.",
            {"type": "exact", "accept": [name[kid2.parent_run_id], kid2.parent_run_id]}, name[kid2.parent_run_id],
            experiment=kid2.experiment, run=kid2.run_name)

    # ---- have we tried X (notes, params) ------------------------------------
    noted = runs[runs.note.notna()]
    oomn = noted[noted.note.str.contains(OOM_NOTE_RE)]
    if len(oomn):
        e = pick(oomn.experiment.unique())
        gold = sorted(oomn[oomn.experiment == e].run_name)
        add("tried", f"In experiment {e}, have we already tried a follow-up run motivated by an out-of-memory "
            "failure? Name such a run.", "Give one or more run names, or `none`.",
            {"type": "set", "gold": gold, "kind": "run", "mode": "any"}, ", ".join(gold), experiment=e)
    ovn = noted[noted.note.str.contains(OVERFIT_NOTE_RE)]
    if len(ovn):
        e = pick(ovn.experiment.unique())
        gold = sorted(ovn[ovn.experiment == e].run_name)
        add("tried", f"Has anyone in experiment {e} launched a run to address overfitting? Name such a run.",
            "Give one or more run names, or `none`.",
            {"type": "set", "gold": gold, "kind": "run", "mode": "any"}, ", ".join(gold), experiment=e)
    e = pick(exps)
    n = int(((runs.experiment == e) & (runs.learning_rate > 0.05)).sum())
    add("tried", f"How many runs in experiment {e} (any status) used a learning_rate above 0.05?", "Give an integer.",
        {"type": "numeric", "value": n, "abs_tol": 0}, n, experiment=e)
    e = pick(exps)
    mx = runs[runs.experiment == e].batch_size.max()
    thr = 512 if mx <= 512 else int(mx) + 1
    yes = bool((runs[runs.experiment == e].batch_size > thr).any())
    add("tried", f"Have we ever trained with a batch_size larger than {thr} in experiment {e}?",
        "Answer `yes` or `no`.", {"type": "choice", "options": ["yes", "no"], "gold": "yes" if yes else "no"},
        f"{'yes' if yes else 'no'} (max batch_size {int(mx)})", experiment=e)

    # ---- cross-experiment ---------------------------------------------------
    best = _finished(runs, None, "val_accuracy", real_div).groupby("experiment").val_accuracy.max().sort_values()
    if len(best) >= 2:
        add("cross", "Which lcbench experiment is the hardest, i.e. its best finished run has the lowest final "
            "val_accuracy?", "Give the experiment name, e.g. `ANSWER: lcbench/foo`.",
            {"type": "exact", "accept": [best.index[0], best.index[0].split("/", 1)[1]]},
            f"{best.index[0]} ({best.iloc[0]:.2f})")
    fc = runs[runs.status == "FAILED"].groupby("experiment").size().sort_values(ascending=False)
    if len(fc) >= 2 and fc.iloc[0] > fc.iloc[1]:
        add("cross", "Which lcbench experiment has the most runs with status FAILED?",
            "Give the experiment name.",
            {"type": "exact", "accept": [fc.index[0], fc.index[0].split("/", 1)[1]]}, f"{fc.index[0]} ({fc.iloc[0]})")
    k = int((runs.status == "KILLED").sum())
    add("cross", "Across all lcbench experiments, how many runs have status KILLED?", "Give an integer.",
        {"type": "numeric", "value": k, "abs_tol": 0}, k)

    # ---- case study 001: the question a user asked the real MLflow Assistant -----------------
    if "lcbench/adult" in exps:
        bad = runs[(runs.experiment == "lcbench/adult") & (runs.status != "FINISHED")]
        gold = sorted(bad.run_name)
        add("failures", "Which runs failed in lcbench/adult and why?",
            "List every run that did not finish (failed, killed or stalled) as `cfg-N (cause)`, comma-separated.",
            {"type": "set", "gold": gold, "kind": "run", "mode": "f1", "threshold": 0.9},
            ", ".join(f"{r.run_name} ({r.error_type if isinstance(r.error_type, str) else r.status})" for r in bad.sort_values("run_name").itertuples()),
            experiment="lcbench/adult", case_study="docs/case-studies/001-assistant-failures-adult.md")
    return qs


def save(qs: list[Question], path: Path) -> None:
    path.write_text(json.dumps([asdict(q) for q in qs], indent=1, default=str))


def load(path: Path = DEFAULT_OUT) -> list[Question]:
    """v1 files are a list of questions; v2 files are {"meta": ..., "questions": [...]}."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data["questions"]
    return [Question(**d) for d in data]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tracking-uri", default=None)
    a = ap.parse_args(argv)
    qs = generate(load_world(a.tracking_uri), a.seed)
    save(qs, a.out)
    cats = pd.Series([q.category for q in qs]).value_counts()
    print(f"{len(qs)} questions -> {a.out}\n{cats.to_string()}")
    for q in qs:
        print(f"{q.id} [{q.category}] {q.question}\n     gold: {q.gold}")


if __name__ == "__main__":
    main()
