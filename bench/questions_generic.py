"""Dataset-agnostic benchmark questions with gold answers, from ANY MLflow tracking URI.

Gold answers come only from the public MLflow client (what any user could see: run names, status,
params, latest metrics, tags, notes, nesting) plus, optionally, a dataset's ground-truth file.
They never come from runbrief's own DuckDB tables (that would be circular).

    uv run python -m bench.questions_generic --dataset sklearn_optuna
    uv run python -m bench.questions_generic --tracking-uri sqlite:///x.db --out q.json

Every question names its metric and direction explicitly ("lowest `val_rmse`, lower is better"),
so neither arm is helped or hurt by guessing which metric matters. Answers use MLflow run names.

Categories (target counts, topped up with `best`/`compare` when a dataset lacks one):
  best (2), topk (1), nonfinished (1), diagnose (2), compare (1), count_status (1),
  optuna_best (1), optuna_pruned (1), notes (1), param_effect (1)

Like bench/questions.py, generation is split into `load_world()` (I/O) and `generate(world)` (pure,
deterministic for a given seed).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.questions import Question, save  # noqa: E402

DATASETS_DIR = ROOT / "bench" / "datasets"
TARGET = 12

PREAMBLE = (
    "You have access to an MLflow tracking server through the tools available to you. It holds "
    "machine-learning experiments; some runs may be nested under a parent run (for example "
    "hyperparameter-search trials). Refer to runs by their MLflow run names. Use the tools to find the "
    "answer; do not guess.\n\n"
    "Question: {question}\n\n"
    "End your reply with exactly one final line of the form:\nANSWER: <answer>\n{fmt}"
)

INF = 1e300   # MLflow's sqlite store saves +inf as ~1.797e308
LOWER_RE = re.compile(r"loss|rmse|mse|mae|mape|error|deviance|brier|perplexity", re.I)
HIGHER_RE = re.compile(r"acc|f1|auc|r2|precision|recall|score|roc|ndcg|\bap\b|map\b", re.I)
SKIP_METRIC_RE = re.compile(r"time|duration|epoch|step|^lr$|learning_rate|^n_|num_|count|iteration|memory|"
                            r"^neg_|size|seed", re.I)
EVAL_RE = re.compile(r"val|valid|test|eval|holdout|cv", re.I)
TRAIN_RE = re.compile(r"train", re.I)
ERR_KEY_RE = re.compile(r"error|exception|traceback|failure|fail_reason|crash", re.I)
EXC_RE = re.compile(r"\b((?:[A-Za-z_][\w]*\.)*[A-Z]\w*(?:Error|Exception|Interrupt|Exit|Warning|Timeout|Killed))\b")
PRUNED_RE = re.compile(r"\bpruned\b", re.I)
STOP = set("""about above after again against also because been before being below between both could did does
doing down during each from further have having here into itself just more most other over same should some
such than that their them then there these they this those through under until very were what when where which
while with would your into only maybe might still lets let's want wanted trying tried try see seems seemed
check run runs value values using used use was were is are got gets looks look looked like need needs
again next time first last also just well good bad since because though although probably better worse much many same seed note""".split())
TRY_RE = re.compile(r"\b(?:try|tries|trying|tried|test|testing|tested|switch(?:ed|ing)? to|added|adding|use|using)\s+"
                    r"(?:a |an |the |out |with )?([a-z][\w.\-]*(?: [a-z][\w.\-]*)?)", re.I)


# ---------------------------------------------------------------- world loading (I/O)

def load_world(tracking_uri: str, ground_truth: Path | None = None) -> dict:
    """Every active run of every active experiment via MlflowClient (+ optional ground truth table)."""
    from mlflow.entities import ViewType
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri)
    rows = []
    for e in client.search_experiments(view_type=ViewType.ACTIVE_ONLY):
        token = None
        while True:
            page = client.search_runs([e.experiment_id], run_view_type=ViewType.ACTIVE_ONLY,
                                      max_results=1000, page_token=token)
            for r in page:
                t = dict(r.data.tags)
                rows.append(dict(run_id=r.info.run_id, experiment=e.name, run_name=r.info.run_name or
                                 t.get("mlflow.runName") or r.info.run_id, status=r.info.status,
                                 start_ms=r.info.start_time, end_ms=r.info.end_time,
                                 parent_run_id=t.get("mlflow.parentRunId"), note=t.get("mlflow.note.content"),
                                 params=dict(r.data.params), metrics=dict(r.data.metrics), tags=t))
            token = page.token
            if not token:
                break
    gt = None
    if ground_truth and Path(ground_truth).exists():
        gt = pd.read_parquet(ground_truth)
    return {"runs": rows, "ground_truth": gt}


# ---------------------------------------------------------------- helpers (pure)

def direction(metric: str) -> str | None:
    """'min' / 'max' from the metric name, or None when it is not a quality metric / ambiguous."""
    if SKIP_METRIC_RE.search(metric):
        return None
    if LOWER_RE.search(metric):
        return "min"
    if HIGHER_RE.search(metric):
        return "max"
    return None


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x) and abs(x) < INF


def fmt_num(x: float) -> str:
    return f"{x:.4g}"


def dir_words(d: str) -> tuple[str, str]:
    """(superlative, explanation) for a direction."""
    return ("lowest", "lower is better") if d == "min" else ("highest", "higher is better")


def error_info(run: dict, gt_row: dict | None = None) -> tuple[str | None, str | None]:
    """(exception type, message) visible in the run's tags / note. Ground truth only fills in a
    message when its exception type is itself visible in MLflow (otherwise no agent could know it)."""
    t = run["tags"]
    typ, msg = t.get("error.type"), t.get("error.message")
    visible = []
    for k, v in sorted(t.items()):
        if ERR_KEY_RE.search(k) and not k.startswith("mlflow.") and v:
            visible.append(str(v))
    if run.get("note") and ERR_KEY_RE.search(run["note"]):
        visible.append(run["note"])
    blob = "\n".join(visible)
    if not typ:
        m = EXC_RE.search(blob)
        typ = m.group(1) if m else None
    if msg and "Traceback" in msg:   # keep the exception line, not the stack
        msg = last_exception_line(msg)
    if msg and typ and re.match(r"(?:[\w.]*\.)?" + re.escape(typ.split(".")[-1]) + ":", msg):
        msg = msg.split(":", 1)[1].strip()
    if not msg and blob:
        msg = last_exception_line(blob) if "Traceback" in blob else blob
        if typ and typ in msg:   # "ValueError: Input contains NaN" -> message after the type
            msg = msg.split(typ, 1)[1].lstrip(": ").strip() or msg
    if gt_row and not typ:
        for c in ("error_type", "exception_type", "exception"):
            v = gt_row.get(c)
            if isinstance(v, str) and v and v.split(".")[-1] in blob:
                typ = v
    return typ, (msg[:300] if msg else None)


def last_exception_line(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    hits = [ln for ln in lines if EXC_RE.match(ln)]
    return hits[-1] if hits else lines[-1]


def is_pruned(run: dict) -> bool:
    for k, v in run["tags"].items():
        if k.startswith("mlflow."):
            continue
        if PRUNED_RE.search(str(v)) and re.search(r"state|status|pruned|optuna", k, re.I):
            return True
        if re.search(r"pruned", k, re.I) and str(v).lower() in ("true", "1", "yes"):
            return True
    return False


GT_STRUCTURAL = {"run", "structure", "experiment", "parent", "child", "fold", "trial", "none", "ok", "event"}
GT_NOT_FAILURE_ROWS = {"structure", "experiment", "event"}   # rows that describe something else than why a run stopped


def gt_kind(row: dict | None) -> str | None:
    """Failure kind from a ground-truth row (`failure_kind`, else `kind` unless it only describes the
    row's structure, e.g. "run" / "structure"), lower-case."""
    row = row or {}
    for c in ("failure_kind", "kind"):
        v = row.get(c)
        if isinstance(v, str) and v and v.lower() not in GT_STRUCTURAL:
            return v.lower()
    k, c = str(row.get("kind") or "").lower(), row.get("cause")
    if k not in GT_NOT_FAILURE_ROWS and isinstance(c, str) and re.fullmatch(r"[a-z][a-z0-9_]*", c.strip()):
        return c.strip()   # e.g. kind="run", cause="preempted"
    return None


def gt_cause(row: dict | None) -> str | None:
    """Human-readable failure cause from a ground-truth row, if any."""
    row = row or {}
    t, m = row.get("exception_type"), row.get("exception_message")
    if isinstance(t, str) and t:
        return f"{t}: {m}" if isinstance(m, str) and m else t
    c = row.get("cause")
    return c if isinstance(c, str) and c and " " in c.strip() or (isinstance(c, str) and ":" in c) else None


def is_preempted(run: dict, gt_row: dict | None = None) -> bool:
    """Ground truth says preempted AND MLflow shows it (a tag value or the note mentions it), so an
    agent can know; otherwise the gold must not require the word."""
    visible = any("preempt" in str(v).lower() for v in run["tags"].values()) or "preempt" in str(run.get("note")).lower()
    return "preempt" in (gt_kind(gt_row) or "") and visible


def looks_like_study(parent: dict, children: list[dict]) -> bool:
    """An Optuna-style study (vs. e.g. cross-validation folds): optuna tags/params or pruned trials."""
    def opt(r):
        return any("optuna" in k.lower() or "optuna" in str(v).lower()
                   for k, v in list(r["tags"].items()) + list(r["params"].items()) if not k.startswith("mlflow."))
    return opt(parent) or any(opt(c) or is_pruned(c) for c in children)


def message_keywords(msg: str, exclude: str = "") -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z_]{3,}", msg or "")
    out = []
    for w in words:
        lw = w.lower()
        # only the type's own name is excluded: words inside it ("exceeded" in TrialTimeBudgetExceeded)
        # are legitimate ways to restate the message
        if lw in STOP or lw == exclude.split(".")[-1].lower() or lw in out:
            continue
        out.append(lw)
    return out[:8]


def is_numberish(v: str) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------- generation (pure)

def generate(world: dict, seed: int = 0, target: int = TARGET) -> list[Question]:
    runs: list[dict] = sorted(world["runs"], key=lambda r: (r["experiment"], r["run_name"], r["run_id"]))
    gt = world.get("ground_truth")
    gt_by_run = {}
    if gt is not None and len(gt) and "run_id" in gt.columns:
        def rank(r):   # several rows per run: keep the one that explains why it stopped
            failure_row = str(r.get("kind") or "").lower() not in GT_NOT_FAILURE_ROWS
            return 2 * failure_row + bool(gt_cause(r) or gt_kind(r))
        for r in gt.to_dict("records"):
            rid = r.get("run_id")
            if isinstance(rid, str) and (rid not in gt_by_run or rank(r) > rank(gt_by_run[rid])):
                gt_by_run[rid] = r
    rng = np.random.default_rng(seed)
    by_id = {r["run_id"]: r for r in runs}
    exps = sorted({r["experiment"] for r in runs})
    in_exp = {e: [r for r in runs if r["experiment"] == e] for e in exps}
    name_count = {e: Counter(r["run_name"] for r in in_exp[e]) for e in exps}
    # Fresh Runbrief mirrors assign aliases in start-time order, with run id as a tie-breaker.
    alias_order = sorted(runs, key=lambda r: (r.get("start_ms") is None, r.get("start_ms") or 0, r["run_id"]))
    alias_to_name = {f"r{i}": r["run_name"] for i, r in enumerate(alias_order, 1)}
    children: dict[str, list[dict]] = {}
    for r in runs:
        if r["parent_run_id"] in by_id:
            children.setdefault(r["parent_run_id"], []).append(r)
    qs: list[Question] = []
    used: set = set()   # (category, experiment, metric) combos already asked

    def vocab(e: str | None = None) -> list[str]:
        return sorted({r["run_name"] for r in (in_exp[e] if e else runs)})

    def names_grader(gold, names, **kwargs):
        names = sorted(set(names))
        aliases = {a: name for a, name in alias_to_name.items() if name in names}
        return {"type": "names", "gold": gold, "vocab": names, "aliases": aliases, **kwargs}

    def unique(e: str, name: str) -> bool:
        return name_count[e][name] == 1

    def add(cat, text, fmt, grader, gold, **meta):
        qs.append(Question(f"q{len(qs) + 1:02d}", cat, text, fmt, grader, str(gold), meta, PREAMBLE))

    def pick(seq):
        seq = list(seq)
        return seq[int(rng.integers(len(seq)))] if seq else None

    def scored(pool: list[dict], metric: str) -> list[tuple[float, dict]]:
        return [(r["metrics"][metric], r) for r in pool
                if r["status"] == "FINISHED" and finite(r["metrics"].get(metric))]

    def exp_metrics(e: str, pool: list[dict] | None = None, min_cov: float = 0.6) -> list[tuple[str, str]]:
        """(metric, direction) pairs with a known direction that most finished runs logged, best first."""
        pool = pool if pool is not None else in_exp[e]
        fin = [r for r in pool if r["status"] == "FINISHED"]
        if len(fin) < 3:
            return []
        cov = Counter(k for r in fin for k, v in r["metrics"].items() if finite(v))
        out = []
        for m, n in cov.items():
            d = direction(m)
            if d and n >= max(3, min_cov * len(fin)):
                pref = 0 if EVAL_RE.search(m) else (2 if TRAIN_RE.search(m) else 1)
                out.append((pref, -n, m, d))
        return [(m, d) for _, _, m, d in sorted(out)]

    def ranked(pool, metric, d):
        s = scored(pool, metric)
        return sorted(s, key=lambda x: (x[0] if d == "min" else -x[0], x[1]["run_name"]))

    def clear_top(rk, k=1, e=None):
        """Top-k is unambiguous: a strict gap after position k and unique names."""
        if len(rk) <= k:
            return False
        a, b = rk[k - 1][0], rk[k][0]
        gap = abs(a - b) / max(abs(a), abs(b), 1e-12)
        names_ok = e is None or all(unique(e, r["run_name"]) for _, r in rk[:k])
        top_ok = len({v for v, _ in rk[:k]}) == k
        return gap > 1e-4 and names_ok and top_ok

    # ---------------- generators, one question per call (None when the dataset can't support it)

    def q_best():
        cands = [(e, m, d) for e in exps for m, d in exp_metrics(e)[:3] if ("best", e, m) not in used]
        cands = [c for c in cands if not any(q.meta.get("experiment") == c[0] and q.meta.get("metric") == c[1]
                                             for q in qs)]
        cands = [c for c in cands if clear_top(ranked(in_exp[c[0]], c[1], c[2]), 1, c[0])]
        # prefer experiments not used yet
        fresh = [c for c in cands if not any(u[1] == c[0] for u in used if u[0] == "best")]
        c = pick(fresh or cands)
        if not c:
            return None
        e, m, d = c
        used.add(("best", e, m))
        sup, why = dir_words(d)
        rk = ranked(in_exp[e], m, d)
        v, r = rk[0]
        add("best", f"In experiment `{e}`, which FINISHED run has the {sup} value of metric `{m}` ({why})? "
                    f"Consider every finished run that logged `{m}`, nested runs included.",
            "Give the run name only, e.g. `ANSWER: bold-cat-123`.",
            names_grader([r["run_name"]], vocab(e), mode="f1", threshold=1.0),
            r["run_name"], experiment=e, metric=m, direction=d, value=v)
        return True

    def q_topk(k=3):
        cands = [(e, m, d) for e in exps for m, d in exp_metrics(e)[:3] if ("topk", e, m) not in used]
        cands = [c for c in cands if clear_top(ranked(in_exp[c[0]], c[1], c[2]), k, c[0])]
        fresh = [c for c in cands if ("best", c[0], c[1]) not in used]
        c = pick(fresh or cands)
        if not c:
            return None
        e, m, d = c
        used.add(("topk", e, m))
        sup, why = dir_words(d)
        rk = ranked(in_exp[e], m, d)[:k]
        gold = [r["run_name"] for _, r in rk]
        add("topk", f"In experiment `{e}`, list the {k} FINISHED runs with the {sup} values of metric `{m}` "
                    f"({why}). Consider every finished run that logged `{m}`, nested runs included.",
            f"Give a comma-separated list of {k} run names, best first.",
            names_grader(gold, vocab(e), mode="f1", threshold=1.0),
            ", ".join(gold), experiment=e, metric=m, direction=d, values=[v for v, _ in rk])
        return True

    def q_nonfinished(max_n=10):
        cands = []
        for e in exps:
            bad = [r for r in in_exp[e] if r["status"] != "FINISHED"]
            if 1 <= len(bad) <= max_n and all(unique(e, r["run_name"]) for r in bad):
                cands.append((e, bad))
        if any(c.category == "nonfinished" for c in qs):
            return None
        scope = "whose status is not FINISHED (failed, killed, still running, ...)"
        if not cands:   # too many failures per experiment: narrow to one status
            for e in exps:
                for st in ("FAILED", "KILLED", "RUNNING"):
                    bad = [r for r in in_exp[e] if r["status"] == st]
                    if 1 <= len(bad) <= max_n and all(unique(e, r["run_name"]) for r in bad):
                        cands.append((e, bad))
            if not cands:
                return None
            e, bad = max(cands, key=lambda c: (len(c[1]), c[0]))
            scope = f"whose status is {bad[0]['status']}"
        else:   # the experiment with the most non-finished runs that still fits (most informative)
            e, bad = max(cands, key=lambda c: (len(c[1]), c[0]))
        items, preempted = [], []
        for r in bad:
            g = gt_by_run.get(r["run_id"]) or {}
            typ, msg = error_info(r, g)
            cause = typ or (msg[:60] if msg else ("pruned" if is_pruned(r) else None))
            if not cause and gt_cause(g):   # ground truth, for the human-readable gold only
                cause = f"{gt_cause(g)[:80]} (not in tags; ground truth)"
            cause = cause or "no error recorded"
            kind = gt_kind(g)
            if kind:   # ground-truth kind leads the cause (e.g. "preempted", "pruned", "divergence")
                cause = f"{kind}: {cause}" if kind.lower() not in cause.lower() else cause
            if is_preempted(r, g):
                preempted.append(r["run_name"])
            items.append(f"{r['run_name']} [{r['status']}: {cause}]")
        add("nonfinished", f"In experiment `{e}`, list every run {scope}, nested runs included, "
                           "with the cause of each (say `preempted` for a run whose job was preempted).",
            "Give one item per run, separated by semicolons, as `run name: cause`, e.g. "
            "`ANSWER: bold-cat-123: ValueError (NaN in input); calm-dog-7: killed`.",
            names_grader([r["run_name"] for r in bad], vocab(e), mode="f1", threshold=1.0,
                         **({"require": [["preempt"]]} if preempted else {})),
            "; ".join(items), experiment=e, n=len(bad), preempted=preempted)
        return True

    def q_diagnose():
        asked = {q.meta.get("run_id") for q in qs if q.category == "diagnose"}
        asked_types = {q.meta.get("error_type") for q in qs if q.category == "diagnose"}
        cands = []
        for r in runs:
            if r["status"] not in ("FAILED", "KILLED") or r["run_id"] in asked:
                continue
            if not unique(r["experiment"], r["run_name"]):
                continue
            typ, msg = error_info(r, gt_by_run.get(r["run_id"]))
            if typ:
                cands.append((r, typ, msg))
        fresh = [c for c in cands if c[1] not in asked_types]   # vary the exception type
        c = pick(fresh or cands)
        if not c:
            return None
        r, typ, msg = c
        short = typ.split(".")[-1]
        spaced = re.sub(r"(?<!^)(?=[A-Z])", " ", short).lower()            # "out of memory error"
        bare = re.sub(r" ?(error|exception)$", "", spaced).strip()         # "out of memory"
        groups = [sorted({short, typ, spaced} | ({bare} if len(bare) >= 4 else set()))]
        kws = message_keywords(msg or "", exclude=typ)
        if is_preempted(r, gt_by_run.get(r["run_id"])):
            groups.append(["preempt"])
        elif kws:
            groups.append(kws)
        add("diagnose", f"Run `{r['run_name']}` in experiment `{r['experiment']}` has status {r['status']}. "
                        "Why did it fail? Name the exception type and the key part of the error message.",
            "Give the exception type followed by a short reason, e.g. "
            "`ANSWER: ValueError: input contains NaN`.",
            {"type": "keywords", "groups": groups, "judge": True},
            f"{typ}: {msg or ''}".strip(), experiment=r["experiment"], run_id=r["run_id"], error_type=typ)
        return True

    def q_compare():
        cands = []
        for e in exps:
            for m, d in exp_metrics(e)[:3]:
                s = [(v, r) for v, r in scored(in_exp[e], m) if unique(e, r["run_name"])]
                if len(s) >= 4:
                    cands.append((e, m, d, s))
        if not cands:
            return None
        for _ in range(20):
            e, m, d, s = pick(cands)
            i, j = rng.choice(len(s), 2, replace=False)
            (va, a), (vb, b) = s[int(i)], s[int(j)]
            if ("compare", a["run_id"], b["run_id"]) in used:
                continue
            if abs(va - vb) / max(abs(va), abs(vb), 1e-12) < 0.02:
                continue
            used.add(("compare", a["run_id"], b["run_id"]))
            win = a if (va < vb) == (d == "min") else b
            sup, why = dir_words(d)
            add("compare", f"In experiment `{e}`, compare runs `{a['run_name']}` and `{b['run_name']}` on metric "
                           f"`{m}` ({why}). Which of the two is better?",
                "Give the run name of the better run only.",
                names_grader([win["run_name"]], [a["run_name"], b["run_name"]], mode="f1", threshold=1.0),
                f"{win['run_name']} ({a['run_name']}={fmt_num(va)}, {b['run_name']}={fmt_num(vb)})",
                experiment=e, metric=m, direction=d)
            return True
        return None

    def q_count_status():
        if any(q.category == "count_status" for q in qs):
            return None
        st = Counter(r["status"] for r in runs)
        status = next((s for s in ("FAILED", "KILLED", "RUNNING") if st.get(s)), None)
        if not status or len(exps) < 2:
            return None
        add("count_status", f"Across ALL experiments on this tracking server, how many runs have status {status}? "
                            "Count nested (child) runs too.",
            "Give the number only, e.g. `ANSWER: 17`.",
            {"type": "numeric", "value": st[status], "abs_tol": 0},
            st[status], status=status, by_experiment={e: sum(r["status"] == status for r in in_exp[e]) for e in exps})
        return True

    def studies(min_children=3):
        out = []
        for pid, ch in sorted(children.items()):
            p = by_id[pid]
            if len(ch) >= min_children and unique(p["experiment"], p["run_name"]):
                out.append((p, ch))
        return out

    def q_optuna_best():
        if any(q.category in ("optuna_best", "nested_best") for q in qs):
            return None
        cands = []
        for p, ch in studies():
            for m, d in exp_metrics(p["experiment"], ch, min_cov=0.8)[:2]:
                rk = ranked(ch, m, d)
                names_ok = Counter(r["run_name"] for r in ch)[rk[0][1]["run_name"]] == 1 if rk else False
                if names_ok and clear_top(rk, 1):
                    cands.append((p, ch, m, d, rk))
        c = pick([c for c in cands if looks_like_study(c[0], c[1])] or cands)   # Optuna studies first
        if not c:
            return None
        p, ch, m, d, rk = c
        sup, why = dir_words(d)
        v, r = rk[0]
        study = looks_like_study(p, ch)
        what = ("is a hyperparameter study whose trials are logged as nested child runs" if study else
                f"has {len(ch)} nested child runs")
        add("optuna_best" if study else "nested_best",
            f"In experiment `{p['experiment']}`, run `{p['run_name']}` {what}. Among its FINISHED child runs, "
            f"which one has the {sup} `{m}` ({why})?",
            "Give the child run name only.",
            names_grader([r["run_name"]], [x["run_name"] for x in ch], mode="f1", threshold=1.0),
            f"{r['run_name']} ({m}={fmt_num(v)})", experiment=p["experiment"], parent=p["run_name"], metric=m,
            direction=d, n_children=len(ch))
        return True

    def q_optuna_pruned():
        if any(q.category == "optuna_pruned" for q in qs):
            return None
        if not any(is_pruned(r) for r in runs):   # no visible pruning marker anywhere: not answerable
            return None
        st = [(p, ch) for p, ch in studies() if looks_like_study(p, ch)]
        with_pruned = [(p, ch) for p, ch in st if any(is_pruned(r) for r in ch)]
        c = pick(with_pruned or st)
        if not c:
            return None
        p, ch = c
        n = sum(is_pruned(r) for r in ch)
        add("optuna_pruned", f"In experiment `{p['experiment']}`, run `{p['run_name']}` is a hyperparameter study "
                             f"whose trials are logged as nested child runs. How many of its trials were pruned?",
            "Give the number only, e.g. `ANSWER: 4`.",
            {"type": "numeric", "value": n, "abs_tol": 0},
            n, experiment=p["experiment"], parent=p["run_name"], n_children=len(ch),
            statuses=dict(Counter(r["status"] for r in ch)))
        return True

    def q_notes():
        if any(q.category == "notes" for q in qs):
            return None
        noted = [r for r in runs if r.get("note") and unique(r["experiment"], r["run_name"])]
        if not noted:
            return None
        phrase_runs: dict[str, set] = {}
        tried_runs: dict[str, set] = {}
        for r in noted:
            note = r["note"].lower()
            for m in TRY_RE.finditer(note):   # "trying label smoothing" -> "label smoothing"
                ws = [w.strip(".,;:") for w in m.group(1).split()]
                while ws and (ws[-1] in STOP or len(ws[-1]) < 3):
                    ws.pop()
                if ws and ws[0] not in STOP and len(" ".join(ws)) >= 5:
                    tried_runs.setdefault(" ".join(ws), set()).add(r["run_id"])
            ws = re.findall(r"[a-z][a-z0-9_\-]+", note)
            for i in range(len(ws) - 1):
                if ws[i] not in STOP and ws[i + 1] not in STOP and len(ws[i]) >= 4 and len(ws[i + 1]) >= 4:
                    phrase_runs.setdefault(f"{ws[i]} {ws[i + 1]}", set()).add(r["run_id"])
        # a phrase must point at exactly one run in the whole store (substring match over all notes)
        def single(cands):
            return sorted(g for g in cands if sum(g in r["note"].lower() for r in noted) == 1)
        once = single(tried_runs) or single(phrase_runs)
        g = pick(once)
        if not g:
            return None
        r = by_id[next(iter(phrase_runs[g]))]
        add("notes", f"Has anyone tried \"{g}\"? Look in the free-text run notes. If so, which run?",
            "Give the run name(s), comma-separated, or `none`.",
            names_grader([r["run_name"]], vocab(), mode="f1", threshold=1.0),
            r["run_name"], experiment=r["experiment"], phrase=g, note=r["note"][:200])
        return True

    def q_param_effect(min_per_value=4, p_max=0.01):
        if any(q.category == "param_effect" for q in qs):
            return None
        from scipy import stats
        cands = []
        for e in exps:
            for m, d in exp_metrics(e)[:3]:
                s = scored(in_exp[e], m)
                keys = sorted({k for _, r in s for k in r["params"]})
                for k in keys:
                    vals = [(r["params"].get(k), v) for v, r in s if r["params"].get(k) is not None]
                    if len(vals) < 0.8 * len(s):
                        continue
                    groups: dict[str, list[float]] = {}
                    for pv, v in vals:
                        groups.setdefault(pv, []).append(v)
                    if not 2 <= len(groups) <= 6 or all(is_numberish(x) for x in groups):
                        continue
                    if any(len(g) < min_per_value for g in groups.values()):
                        continue
                    means = sorted(((np.mean(g), pv) for pv, g in groups.items()), reverse=(d == "max"))
                    (m1, b1), (m2, b2) = means[0], means[1]
                    p = stats.ttest_ind(groups[b1], groups[b2], equal_var=False).pvalue
                    if p < p_max and abs(m1 - m2) / max(abs(m1), abs(m2), 1e-12) > 0.01:
                        cands.append((p, e, m, d, k, b1, means))
        if not cands:
            return None
        p, e, m, d, k, best, means = min(cands, key=lambda c: (c[0], c[1], c[2], c[4]))
        sup, why = dir_words(d)
        opts = sorted(pv for _, pv in means)
        add("param_effect", f"In experiment `{e}`, looking at FINISHED runs, which value of the parameter `{k}` gives "
                            f"the best (i.e. {sup}) mean `{m}` ({why})? The values used are: {', '.join(opts)}.",
            "Give the parameter value only, written exactly as listed in the question.",
            {"type": "choice", "options": opts, "gold": best},
            f"{best} (means: " + ", ".join(f"{pv}={fmt_num(mv)}" for mv, pv in means) + ")",
            experiment=e, metric=m, direction=d, param=k, p_value=float(p))
        return True

    plan = [q_best, q_best, q_topk, q_nonfinished, q_diagnose, q_diagnose, q_compare, q_count_status,
            q_optuna_best, q_optuna_pruned, q_notes, q_param_effect]
    for fn in plan:
        fn()
    fillers = [q_best, q_compare, q_topk, q_diagnose]
    tries = 0
    while len(qs) < target and tries < 40:
        fillers[tries % len(fillers)]()
        tries += 1
    return qs[:target]


# ---------------------------------------------------------------- CLI

def dataset_paths(name: str, data_root: Path) -> dict:
    d = data_root / "data" / "datasets" / name
    gt = d / "ground_truth.parquet"
    return {"tracking_uri": f"sqlite:///{d / 'mlflow.db'}", "ground_truth": gt if gt.exists() else None,
            "out": DATASETS_DIR / name / "questions.json"}


def main(argv=None):
    from bench.run import DATA_ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None, help="name under data/datasets/ (sets the URI, ground truth, output)")
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--ground-truth", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-n", type=int, default=TARGET, help="number of questions")
    a = ap.parse_args(argv)
    p = dataset_paths(a.dataset, DATA_ROOT) if a.dataset else {}
    uri = a.tracking_uri or p.get("tracking_uri") or os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        sys.exit("give --dataset or --tracking-uri")
    out = a.out or p.get("out") or Path("questions.json")
    qs = generate(load_world(uri, a.ground_truth or p.get("ground_truth")), a.seed, a.n)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(qs, out)
    print(f"{len(qs)} questions -> {out}\n{pd.Series([q.category for q in qs]).value_counts().to_string()}")
    for q in qs:
        print(f"{q.id} [{q.category}] {q.question}\n     gold: {q.gold[:200]}")


if __name__ == "__main__":
    main()
