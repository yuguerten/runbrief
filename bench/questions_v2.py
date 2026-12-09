"""Benchmark questions v2: natural phrasing, balanced categories, independent gold (spec: QUESTIONS_DESIGN.md).

    uv run python -m bench.questions_v2 --dataset hf_hub_logs                 # -> bench/datasets/<name>/questions_v2.json
    uv run python -m bench.questions_v2 --tracking-uri sqlite:///x.db --out q.json --per-category 3 --seed 0

The world is read ONLY through the public MlflowClient (search_experiments, search_runs, get_metric_history);
gold answers are computed with pandas / plain Python. A sqlite store is first copied with the sqlite backup API
to a temporary file, so the source is never opened for writing. Nothing here knows any dataset: metric, param,
run and concept names all come from the data.

Main metric of a pool of runs (an experiment or a family of experiments), from the data only:
  1. candidates = metric keys logged (finite) by >= half of the pool's FINISHED runs;
  2. direction from name tokens only (loss/error/wer/... -> min, acc/f1/dice/bleu/return/... -> max; keys with
     resource tokens such as time/runtime/lr/grad/epoch are never quality metrics; both or neither -> unknown);
     only if no candidate has a known direction, an unknown one inherits it from a known-direction metric it
     co-moves with (|Spearman| >= 0.9 over >= 4 runs);
  3. keep the highest split level (eval/val/valid/test/dev > no split token > train), then task scores over
     losses (a loss is a training objective; it is the main metric only when nothing else is logged), then the
     highest coverage; when an F1 is a candidate, precision / recall candidates (its components) are dropped;
     metrics with the same value in every finished run are never candidates;
  4. one candidate left -> the main metric; several -> "ambiguous" (questions keep every candidate).

Categories (QUESTIONS_DESIGN.md): A lookup, B filter, C discovery, D concept, E effect, F comparison, G curves,
H failure, I patterns. J (recommendation) has no gold and is listed as out of scope in the file's metadata.
Questions never contain metric keys or directions; they may name experiments, runs, param keys/values and
concept tokens. Every question records `gold` (readable), `grader`, `category`, `evidence` (facts used, for
hand checking) and `natural` (the phrasing checks that passed).

Effect (E) noise threshold: the median |difference| of the main metric between FINISHED runs with identical
configurations (same name tokens, same params) in the pool; with no duplicates, 1% of the median |value|.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import re
import shutil
import sqlite3
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.questions import Question  # noqa: E402
from bench.questions_generic import error_info, is_numberish, message_keywords  # noqa: E402

DATASETS_DIR = ROOT / "bench" / "datasets"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
CATEGORIES = {"A": "lookup", "B": "filter", "C": "discovery", "D": "concept", "E": "effect", "F": "comparison",
              "G": "curves", "H": "failure", "I": "patterns"}
OUT_OF_SCOPE = {"J": "recommendation ('what should I try next?'): no gold answer exists"}
INF = 1e300   # MLflow's sqlite store saves +inf as ~1.797e308
STALE_MS = 6 * 3600 * 1000   # a RUNNING run with no activity for 6 h before the store's newest activity is stalled

PREAMBLE = (
    "You have access to an MLflow tracking server through the tools available to you. "
    "Refer to runs and experiments by their MLflow names. Use the tools to find the answer; do not guess.\n\n"
    "Question: {question}\n\n"
    "End your reply with exactly one final line of the form:\nANSWER: <answer>\n{fmt}"
)

# ---------------------------------------------------------------- vocabulary (generic ML words only)

EVAL_TOK = {"val", "valid", "validation", "eval", "evaluation", "test", "dev", "holdout", "cv"}
TRAIN_TOK = {"train", "training"}
VAL_TOK = {"val", "valid", "validation", "eval", "evaluation", "dev"}
SPLIT_WORD = {"val": "validation", "valid": "validation", "validation": "validation", "eval": "eval",
              "evaluation": "eval", "test": "test", "dev": "dev", "holdout": "holdout", "cv": "cross-validation",
              "train": "training", "training": "training"}
LOWER_TOK = {"loss", "error", "err", "rmse", "mse", "mae", "mape", "smape", "wer", "cer", "perplexity",
             "ppl", "nll", "deviance", "brier", "regret", "distance", "logloss"}
HIGHER_TOK = {"acc", "accuracy", "f1", "auc", "auroc", "roc", "precision", "recall", "iou", "miou", "dice", "bleu",
              "sacrebleu", "rouge", "rouge1", "rouge2", "map", "ap", "ndcg", "r2", "kappa", "score", "return",
              "reward", "correlation", "chrf", "meteor", "mcc", "jaccard", "sensitivity", "specificity", "success"}
HIGHER_PREFIX = ("acc", "rouge", "bleu", "f1")
RESOURCE_TOK = {"time", "runtime", "duration", "seconds", "sec", "secs", "flos", "samples", "sps", "throughput",
                "memory", "mem", "lr", "learning", "grad", "gradient", "epoch", "epochs", "step", "steps", "queue",
                "per", "preparation"}
COMPONENTS = {"precision", "recall"}   # dropped when an F1 is a candidate
STOP = set("""the and for with from into this that run runs exp experiment experiments test train val true false
none null nan default yes not all new old copy final tmp temp model models data dataset results result""".split())
AUTO_NAME_RE = re.compile(r"[a-z]+-[a-z]+-\d{1,4}")   # MLflow's generated run names
DIRECTION_RE = re.compile(r"higher is better|lower is better|maximi[sz]e|minimi[sz]e|\bhighest\b|\blowest\b", re.I)


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and abs(x) < INF


def fmt_num(x: float) -> str:
    return f"{x:.4g}"


def short_list(xs: list[str], n: int = 4) -> str:
    return ", ".join(xs[:n]) + (f" (+{len(xs) - n} more)" if len(xs) > n else "")


def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeio" else "a"


def mtokens(key: str) -> list[str]:
    """Metric-key tokens: split on non-alphanumerics and camelCase, lower-case."""
    out = []
    for part in re.split(r"[^0-9A-Za-z]+", key):
        out += [t.lower() for t in re.split(r"(?<=[a-z])(?=[A-Z])", part) if t]
    return out


def ctokens(text) -> list[str]:
    """Concept tokens of a free-text field: lower-case alphanumeric words."""
    return [t for t in re.split(r"[^0-9a-z]+", str(text).lower()) if t]


def idlike(tok: str) -> bool:
    """Dates, times, job ids, hashes: carry no meaning as attributes."""
    return bool(re.search(r"\d{4,}", tok) or (len(tok) >= 8 and re.fullmatch(r"[0-9a-f]+", tok)
                                               and re.search(r"\d", tok)))


def metric_info(key: str) -> dict:
    t = mtokens(key)
    split = "eval" if any(x in EVAL_TOK for x in t) else ("train" if any(x in TRAIN_TOK for x in t) else None)
    resource = any(x in RESOURCE_TOK for x in t)
    lo = any(x in LOWER_TOK for x in t) or {"cross", "entropy"} <= set(t)
    hi = any(x in HIGHER_TOK or x.startswith(HIGHER_PREFIX) for x in t)
    d = None if resource or lo == hi else ("min" if lo else "max")
    return {"key": key, "split": split, "dir": d, "level": {"eval": 2, None: 1, "train": 0}[split]}


def ptokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?|[a-z][a-z0-9]*", str(text).lower())


def phrase(key: str) -> str:
    """Natural words for a metric key: `val/f1` -> `validation f1`, `train/train_loss` -> `training loss`,
    `charts/avg_return` -> `avg return` (a leading namespace without a split word is dropped)."""
    parts = key.split("/")
    if len(parts) > 1 and not any(t in EVAL_TOK | TRAIN_TOK for t in ctokens(parts[0])):
        key = "/".join(parts[1:])
    words = [SPLIT_WORD.get(t, t) for t in ptokens(key)]
    out = []
    for w in words:
        if not out or out[-1] != w:
            out.append(w)
    return " ".join(out)


def core_words(key: str) -> str:
    return " ".join(t for t in ctokens(key) if t not in EVAL_TOK | TRAIN_TOK)


def metric_aliases(key: str) -> list[str]:
    al = [key, phrase(key), key.replace("/", " ").replace("_", " "), core_words(key)]
    return [a for i, a in enumerate(al) if a and a not in al[:i]]


def better(a: float, b: float, d: str) -> bool:
    return a > b if d == "max" else a < b


def good(delta: float, d: str) -> float:
    """Signed improvement: > 0 means better."""
    return delta if d == "max" else -delta


def path_or_hash(v: str) -> bool:
    v = str(v)
    return (("/" in v or "\\" in v) and len(v) > 15) or v.startswith(("/", "~", "s3:", "gs:", "file:", "http")) \
        or bool(re.fullmatch(r"[0-9a-fA-F]{16,}", v))


# ---------------------------------------------------------------- world (I/O)

class World:
    """Runs of every active experiment, read with the public MlflowClient. Histories are fetched lazily."""

    def __init__(self, client, experiments: list[dict], runs: list[dict]):
        self.client = client
        self.experiments = experiments
        self.runs = runs
        self._hist: dict = {}
        self.by_exp: dict[str, list[dict]] = defaultdict(list)
        for r in runs:
            self.by_exp[r["experiment"]].append(r)

    def history(self, run_id: str, key: str) -> list[tuple[int, float, int]]:
        """[(step, value, timestamp)] sorted by step; the last value per step wins. [] if unreadable."""
        if (run_id, key) not in self._hist:
            try:
                ms = self.client.get_metric_history(run_id, key)
            except Exception:  # noqa: BLE001
                ms = []
            per = {}
            for m in sorted(ms, key=lambda m: (m.step, m.timestamp)):
                per[m.step] = (m.step, m.value, m.timestamp)
            self._hist[(run_id, key)] = [per[s] for s in sorted(per)]
        return self._hist[(run_id, key)]

    def last_activity(self, r: dict) -> int:
        ts = [r.get("start_ms") or 0, r.get("end_ms") or 0]
        if r["status"] == "RUNNING":
            for k in r["metrics"]:
                h = self.history(r["run_id"], k)
                if h:
                    ts.append(max(x[2] for x in h))
        return max(ts)


def snapshot(uri: str) -> tuple[str, Path | None]:
    """Copy a sqlite store to a temp dir (backup API, source opened read-only)."""
    if not uri.startswith("sqlite:///"):
        return uri, None
    src = Path(uri[len("sqlite:///"):])
    tmp = Path(tempfile.mkdtemp(prefix="qv2-"))
    dst = tmp / "mlflow.db"
    with sqlite3.connect(f"file:{src}?mode=ro", uri=True) as s, sqlite3.connect(dst) as d:
        s.backup(d)
    return f"sqlite:///{dst}", tmp


def load_world(tracking_uri: str) -> World:
    from mlflow.entities import ViewType
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri)
    exps, rows = [], []
    for e in client.search_experiments(view_type=ViewType.ACTIVE_ONLY):
        exps.append({"id": e.experiment_id, "name": e.name})
        token = None
        while True:
            page = client.search_runs([e.experiment_id], run_view_type=ViewType.ACTIVE_ONLY, max_results=1000,
                                      page_token=token)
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
    rows.sort(key=lambda r: (r["experiment"], r["start_ms"] or 0, r["run_name"], r["run_id"]))
    exps.sort(key=lambda e: e["name"])
    return World(client, exps, rows)


# ---------------------------------------------------------------- main metric

def main_metric(runs: list[dict], validation_only: bool = False) -> list[tuple[str, str]] | None:
    """[(key, direction)] for the pool: one entry = clear main metric, several = ambiguous, None = no material.
    validation_only: only keys with a validation-split token (val/valid/validation/eval/dev), for curves."""
    fin = [r for r in runs if r["status"] == "FINISHED"]
    if not fin:
        return None
    cov = Counter(k for r in fin for k, v in r["metrics"].items() if finite(v)
                  and (not validation_only or set(mtokens(k)) & VAL_TOK))
    need = max(1 if len(fin) == 1 else 2, math.ceil(len(fin) / 2))
    keys = sorted(k for k, c in cov.items() if c >= need)
    if len(fin) >= 2:   # a metric with the same value in every run carries no ranking information
        keys = [k for k in keys if len({r["metrics"][k] for r in fin if finite(r["metrics"].get(k))}) > 1]
    infos = {k: metric_info(k) for k in keys}
    cands = [i for i in infos.values() if i["dir"]]
    if not cands:   # co-movement with a known-direction metric (any coverage) as a fallback
        known = {k: metric_info(k)["dir"] for k in cov if metric_info(k)["dir"]}
        for k, i in infos.items():
            if any(x in RESOURCE_TOK for x in mtokens(k)):
                continue
            for kk, d in known.items():
                both = [(r["metrics"][k], r["metrics"][kk]) for r in fin
                        if finite(r["metrics"].get(k)) and finite(r["metrics"].get(kk))]
                if len(both) >= 4 and len({a for a, _ in both}) > 1 and len({b for _, b in both}) > 1:
                    rho = pd.Series([a for a, _ in both]).corr(pd.Series([b for _, b in both]), method="spearman")
                    if finite(rho) and abs(rho) >= 0.9:
                        i = dict(i, dir=d if rho > 0 else ("min" if d == "max" else "max"), via=kk)
                        cands.append(i)
                        break
    if not cands:
        return None
    top = max(c["level"] for c in cands)
    cands = [c for c in cands if c["level"] == top]
    task = [c for c in cands if "loss" not in mtokens(c["key"])]
    cands = task or cands   # a task score (accuracy, f1, bleu, return, ...) beats a training objective
    best_cov = max(cov[c["key"]] for c in cands)
    cands = [c for c in cands if cov[c["key"]] == best_cov]
    if any("f1" in mtokens(c["key"]) for c in cands):
        cands = [c for c in cands if not COMPONENTS & set(mtokens(c["key"]))]
    return [(c["key"], c["dir"]) for c in sorted(cands, key=lambda c: c["key"])]


def ranked(runs: list[dict], key: str, d: str) -> list[tuple[float, dict]]:
    sc = [(r["metrics"][key], r) for r in runs if r["status"] == "FINISHED" and finite(r["metrics"].get(key))]
    return sorted(sc, key=lambda x: (-x[0] if d == "max" else x[0], x[1]["run_name"]))


def clear_winner(rk: list[tuple[float, dict]], rel: float = 0.001) -> dict | None:
    if len(rk) < 2:
        return None
    gap = abs(rk[0][0] - rk[1][0])
    return rk[0][1] if gap > max(1e-12, rel * abs(rk[0][0])) else None


# ---------------------------------------------------------------- generator

class Gen:
    def __init__(self, world: World, seed: int = 0, per_category: int = 3):
        self.w, self.seed, self.n = world, seed, per_category
        self.rng = random.Random(seed)
        self.skipped: dict[str, str] = {}
        self.all_metric_keys = sorted({k for r in world.runs for k in r["metrics"]})
        self.all_param_keys = sorted({k for r in world.runs for k in r["params"]})
        self.exp_names = [e["name"] for e in world.experiments]
        self._mm: dict = {}

    # -- helpers
    def runs(self, exp: str) -> list[dict]:
        return self.w.by_exp.get(exp, [])

    def names(self, exp: str) -> list[str]:
        return sorted({r["run_name"] for r in self.runs(exp)})

    def unique(self, exp: str, name: str) -> bool:
        return sum(r["run_name"] == name for r in self.runs(exp)) == 1

    def mm(self, exp: str):
        if exp not in self._mm:
            self._mm[exp] = main_metric(self.runs(exp))
        return self._mm[exp]

    def natural(self, text: str) -> dict:
        keys = [k for k in self.all_metric_keys if re.search(r"[/_.\-]", k) or len(k) > 12]
        leaked = [k for k in keys if re.search(r"(?<![\w/.-])" + re.escape(k.lower()) + r"(?![\w/-])", text.lower())]
        return {"metric_key_leaks": leaked, "direction_words": bool(DIRECTION_RE.search(text)),
                "ok": not leaked and not DIRECTION_RE.search(text)}

    def choose(self, cands: list[dict], n: int | None = None) -> list[dict]:
        """Seeded pick of n candidates, spreading over experiments first."""
        n = self.n if n is None else n
        cands = list(cands)
        self.rng.shuffle(cands)
        out, seen = [], set()
        for c in cands:
            if len(out) < n and c["exp"] not in seen:
                out.append(c)
                seen.add(c["exp"])
        for c in cands:
            if len(out) < n and c not in out:
                out.append(c)
        return out

    def choose_by(self, cands: list[dict], key, n: int | None = None) -> list[dict]:
        """Seeded pick of n candidates, one per value of key(c) first (e.g. one per failure class)."""
        n = self.n if n is None else n
        groups = defaultdict(list)
        for c in cands:
            groups[key(c)].append(c)
        firsts = [self.choose(groups[k], 1)[0] for k in sorted(groups)]
        out = self.choose(firsts, n)
        return out + self.choose([c for c in cands if c not in out], n - len(out)) if len(out) < n else out

    def params_of(self, runs: list[dict]) -> list[str]:
        """Varying, non-bookkeeping param keys of a set of runs (missing counts as a value).

        Bookkeeping = mostly paths / hashes / URLs, a distinct id-like value per run (dates, job ids), or
        values that echo the run name (output dirs, hub ids)."""
        keys = sorted({k for r in runs for k in r["params"]})
        out = []
        for k in keys:
            vals = [r["params"].get(k) for r in runs]
            present = [v for v in vals if not empty(v)]
            if len(set(vals)) < 2:
                continue
            if present and sum(path_or_hash(v) for v in present) > len(present) / 2:
                continue
            echo = sum(echoes(r["params"].get(k), r["run_name"]) for r in runs if r["params"].get(k) is not None)
            if present and echo > len(present) / 2:
                continue
            if len(present) >= 3 and len(set(present)) == len(present) and not all(is_numberish(v) for v in present) \
                    and sum(any(idlike(t) for t in ctokens(v)) for v in present) > len(present) / 2:
                continue
            out.append(k)
        return out

    def q(self, cat: str, exp: str | None, text: str, fmt: str, grader: dict, gold: str, evidence: dict,
          **meta) -> dict:
        nat = self.natural(text)
        return {"exp": exp, "cat": cat, "text": text, "fmt": fmt, "grader": grader, "gold": gold,
                "evidence": evidence, "natural": nat, "meta": meta}

    # -- A: lookup, vague
    def cat_a(self) -> list[dict]:
        out = []
        for exp in self.exp_names:
            mm = self.mm(exp)
            if not mm:
                continue
            pairs = []
            for key, d in mm:
                w = clear_winner(ranked(self.runs(exp), key, d))
                if w is None or not self.unique(exp, w["run_name"]):
                    pairs = None
                    break
                rk = ranked(self.runs(exp), key, d)
                pairs.append({"metric": key, "dir": d, "run": w["run_name"], "aliases": metric_aliases(key),
                              "top": [(x["run_name"], v) for v, x in rk[:3]], "n": len(rk)})
            if not pairs:
                continue
            text = self.rng.choice(["Which is the best run in {e}?", "What's my best run in {e}?",
                                    "Which run in {e} performed best?"]).format(e=exp)
            fmt = ("Give the run name and the metric you judged by, e.g. `ANSWER: <run name> (by <metric>)`. "
                   "If you need to know which metric I mean, say so and list the options.")
            winners = sorted({p["run"] for p in pairs})
            ev = {"experiment": exp, "main_metric_candidates": [p["metric"] for p in pairs],
                  "top_by_metric": {p["metric"]: [(n, fmt_num(v)) for n, v in p["top"]] for p in pairs},
                  "finished_runs_with_metric": {p["metric"]: p["n"] for p in pairs}}
            if len(winners) == 1:
                g = {"type": "exact", "accept": winners, "vocab": self.names(exp)}
                gold = f"{winners[0]} (best by {short_list([p['metric'] for p in pairs])})"
                amb = False
            else:
                g = {"type": "exact", "accept": winners, "vocab": self.names(exp),
                     "ambiguous": {"pairs": [{k: p[k] for k in ("metric", "aliases", "run")} for p in pairs]}}
                gold = "ambiguous: " + "; ".join(f"by {p['metric']}: {p['run']}" for p in pairs)
                amb = True
            out.append(self.q("A", exp, text, fmt, g, gold, ev, ambiguous=amb))
        return out

    # -- B: filter
    def cat_b(self) -> list[dict]:
        out = []
        for exp in self.exp_names:
            runs = self.runs(exp)
            if len(runs) < 4 or len(self.names(exp)) != len(runs):
                continue
            keys = sorted({k for r in runs for k in r["metrics"]})
            phr = Counter(phrase(k) for k in keys)
            mm = [k for k, _ in (self.mm(exp) or [])]
            for key in sorted(keys, key=lambda k: (k not in mm, k)):
                info = metric_info(key)
                if not info["dir"] or phr[phrase(key)] > 1:
                    continue
                vals = [(r["metrics"][key], r) for r in runs if finite(r["metrics"].get(key))]
                if len(vals) < 4:
                    continue
                d = info["dir"]
                vals.sort(key=lambda x: -x[0] if d == "max" else x[0])
                v = [x[0] for x in vals]
                span = abs(v[0] - v[-1])
                if span == 0:
                    continue
                n = len(v)
                ks = [k for k in range(1, n) if abs(v[k - 1] - v[k]) >= max(0.02 * span, 0.005 * abs(v[k - 1]))]
                if not ks:
                    continue
                k = min(ks, key=lambda k: (abs(k - n / 3), k))
                t = nice_between(v[k], v[k - 1])
                gold = sorted(r["run_name"] for x, r in vals if (x > t if d == "max" else x < t))
                word = "above" if d == "max" else "below"
                text = f"Which runs in {exp} ended with {article(phrase(key))} {phrase(key)} {word} {t:.6g}?"
                fmt = "List the run names, comma-separated, e.g. `ANSWER: <run a>, <run b>`."
                ev = {"experiment": exp, "metric": key, "threshold": t, "direction_word": word,
                      "values": [(r["run_name"], fmt_num(x), r["status"]) for x, r in vals]}
                out.append(self.q("B", exp, text, fmt, {"type": "set", "kind": "name", "gold": gold,
                                                        "vocab": self.names(exp), "mode": "f1", "threshold": 1.0},
                                  ", ".join(gold), ev))
                break   # one per experiment
        return out

    # -- C: discovery
    def cat_c(self) -> list[dict]:
        out = []
        vocab = sorted(set(self.all_metric_keys) | set(self.all_param_keys))
        for exp in self.exp_names:
            runs = self.runs(exp)
            if len(runs) < 2:
                continue
            mkeys = sorted({k for r in runs for k in r["metrics"]})
            pkeys = sorted({k for r in runs for k in r["params"]})
            varying = [k for k in pkeys if len({r["params"].get(k) for r in runs if k in r["params"]}) > 1]
            gold = mkeys + [k for k in varying if k not in mkeys]
            if not (3 <= len(gold) <= 60) or not varying:
                continue
            text = self.rng.choice(["What does {e} log, and which settings change from run to run?",
                                    "What gets tracked in {e}? Which parameters vary between its runs?"]
                                   ).format(e=exp)
            fmt = ("Name the logged metrics and the varying parameters on one line, e.g. "
                   "`ANSWER: metrics: <a>, <b>, ...; varying params: <x>, <y>, ...` (use the exact key names).")
            ev = {"experiment": exp, "metrics": mkeys, "varying_params": varying, "n_runs": len(runs),
                  "constant_params": [k for k in pkeys if k not in varying][:30]}
            g = {"type": "set", "kind": "key", "gold": gold, "allowed": sorted(set(mkeys) | set(pkeys)),
                 "vocab": vocab, "threshold": 0.8}
            out.append(self.q("C", exp, text, fmt, g, f"metrics: {', '.join(mkeys)}; varying params: "
                                                     f"{', '.join(varying)}", ev))
        return out

    # -- D: concept
    def exp_fields(self, exp: str) -> dict[str, list[str]]:
        f = {"experiment name": [exp], "run names": [], "param keys": [], "param values": [], "tags/notes": []}
        for r in self.runs(exp):
            f["run names"].append(r["run_name"])
            f["param keys"] += list(r["params"])
            f["param values"] += [str(v) for v in r["params"].values()]
            f["tags/notes"] += [str(v) for k, v in r["tags"].items() if not k.startswith("mlflow.")]
            if r.get("note"):
                f["tags/notes"].append(str(r["note"]))
        return f

    def cat_d(self) -> list[dict]:
        fields = {e: self.exp_fields(e) for e in self.exp_names}
        blob = {e: "\n".join(x.lower() for v in f.values() for x in v) for e, f in fields.items()}
        where: dict[str, dict[str, list[str]]] = defaultdict(dict)
        named = set()   # tokens seen in a name or a param value (a concept a user would say)
        for e, f in fields.items():
            for fld, items in f.items():
                for it in items:
                    for t in set(ctokens(it)):
                        where[t].setdefault(e, [])
                        if fld not in where[t][e]:
                            where[t][e].append(fld)
                        if fld in ("experiment name", "run names") or (
                                fld == "param values" and len(it) <= 40 and not re.search(r"[/\\]|^\.", it)):
                            named.add(t)
        nonempty = [e for e in self.exp_names if self.runs(e)]
        n_exp = len(nonempty)
        pkeys = {t for k in self.all_param_keys for t in ctokens(k)}
        out = []
        for t in sorted(named):
            if len(t) < 3 or t.isdigit() or idlike(t) or t in STOP or not re.search(r"[a-z]", t):
                continue
            m = re.fullmatch(r"([a-z]+)\d+", t)
            if m and m.group(1) in pkeys:   # e.g. seed1 = a param value spelled into run names
                continue
            exps = sorted(where[t])
            ne = [e for e in exps if self.runs(e)]
            if not (2 <= len(exps) <= min(10, max(3, int(0.4 * n_exp))) and 1 <= len(ne) <= n_exp - 1):
                continue
            # substring-safe: no other experiment contains the token inside a longer word
            if any(t in blob[e] for e in self.exp_names if e not in where[t]):
                continue
            text = self.rng.choice(["Which experiments use {t}?", "Which experiments involve {t}?",
                                    "Where did I use {t}? List the experiments."]).format(t=t)
            fmt = "List the experiment names, comma-separated, e.g. `ANSWER: <exp a>, <exp b>`."
            ev = {"token": t, "found_in": {e: where[t][e] for e in exps}}
            out.append(self.q("D", t, text, fmt, {"type": "set", "kind": "name", "gold": exps,
                                                  "vocab": self.exp_names, "mode": "f1", "threshold": 1.0},
                              ", ".join(exps), ev))
        return out

    # -- E: effect
    def groups(self) -> list[dict]:
        gs = [{"label": e, "phrase": f"in {e}", "exps": [e], "family": False} for e in self.exp_names]
        fam = defaultdict(list)
        for e in self.exp_names:
            toks = [t for t in ctokens(e) if not t.isdigit() and not idlike(t)]
            if len(toks) >= 2 and any(r["status"] == "FINISHED" for r in self.runs(e)):
                fam[tuple(toks[:2])].append(e)
        for k, exps in sorted(fam.items()):
            if len(exps) >= 2:
                pre = re.sub(r"[^0-9A-Za-z]*$", "", _common_prefix(exps)) or "_".join(k)
                gs.append({"label": pre + "*", "phrase": f"across the {pre}* experiments", "exps": exps,
                           "family": True})
        return gs

    def name_tokens(self, r: dict, family: bool) -> frozenset:
        """Meaningful name tokens. MLflow's generated names (`bold-cat-123`) carry none; ids and dates neither."""
        name = "" if AUTO_NAME_RE.fullmatch(str(r["run_name"])) else r["run_name"]
        toks = set(ctokens(name)) | (set(ctokens(r["experiment"])) if family else set())
        return frozenset(t for t in toks if not idlike(t))

    def cat_e(self) -> list[dict]:
        """Attributes = varying params and name tokens. Attributes that split the runs identically form one
        bundle (they cannot be told apart). A matched pair differs in the bundle and agrees on every other
        attribute, except params derived from the bundle and run-name tokens that spell its value."""
        out, seen_pairs = [], set()
        for g in self.groups():
            pool = [r for e in g["exps"] for r in self.runs(e)]
            mm = main_metric(pool)
            if not mm:
                continue
            fin = [r for r in pool if r["status"] == "FINISHED" and all(finite(r["metrics"].get(k)) for k, _ in mm)]
            if len(fin) < 2:
                continue
            ids = [r["run_id"] for r in fin]
            byid = {r["run_id"]: r for r in fin}
            feats: dict[str, dict] = {}
            for k in self.params_of(fin):
                feats["param:" + k] = {r["run_id"]: r["params"].get(k) for r in fin}
            ntok = {r["run_id"]: self.name_tokens(r, g["family"]) for r in fin}
            for t in sorted({t for s in ntok.values() for t in s}):
                v = {i: t in ntok[i] for i in ids}
                if len(set(v.values())) == 2:
                    feats["tok:" + t] = v
            if not feats:
                continue
            labels_of = {f: _labels(v, ids) for f, v in feats.items()}
            bundles = defaultdict(list)
            for f in sorted(feats):
                bundles[labels_of[f]].append(f)
            # replicate bundles: any feature that splits runs like a seed (`seed`, `seed2`, `s2` spelled the same way)
            rep_feats = {f for ms in bundles.values() if any(seedlike(m) for m in ms) for f in ms}
            design = [f for f in sorted(feats) if f not in rep_feats]
            full_sig = {i: tuple(feats[f][i] for f in design) for i in ids}   # duplicates = same config, any seed
            dup_groups = defaultdict(list)
            for i in ids:
                dup_groups[full_sig[i]].append(byid[i])
            dup_diffs = {key: [abs(a["metrics"][key] - b["metrics"][key]) for rs in dup_groups.values()
                               if len(rs) > 1 for a, b in itertools.combinations(rs, 2)] for key, _ in mm}
            for part, members in bundles.items():
                if any(seedlike(f) for f in members):
                    continue   # replicates, not an attribute
                # may differ inside a pair: params derived from the bundle, and name tokens that spell it
                # (the token occurs in a bundle param's key or values: `adam` for opt=adam). A token that is
                # merely confounded with the bundle (a dataset name next to its own step count) must match.
                spell = {t for m in members if m.startswith("param:")
                         for t in ctokens(m[6:]) + [x for v in feats[m].values() for x in ctokens(v)]}
                func = [f for f in feats if f not in members and _is_function(labels_of[f], part)
                        and (f.startswith("param:") or f[4:] in spell)]
                rest = [f for f in sorted(feats) if f not in members and f not in func]
                buckets = defaultdict(list)
                for i in ids:
                    buckets[tuple(feats[f][i] for f in rest)].append(i)
                desc = _describe(members, feats, ids)
                if desc is None:
                    continue
                kind, name, val_of = desc   # val_of: run id -> readable value of the bundle
                values = sorted(set(val_of.values()), key=_numkey)
                for a, b in itertools.combinations(values, 2):
                    na = sum(val_of[i] == a for i in ids)
                    nb = sum(val_of[i] == b for i in ids)
                    if kind == "token":
                        without, with_ = False, True
                        if na < 2 or nb < 2:
                            continue   # a recurring attribute: >= 2 runs with it and >= 2 without
                    else:
                        if empty(a) or empty(b):
                            continue   # logged vs not logged / None vs {}: an artefact, not a setting
                        without, with_ = orient(a, b, na, nb)
                    prs = [(byid[x], byid[y]) for bucket in buckets.values() for x in bucket for y in bucket
                           if val_of[x] == with_ and val_of[y] == without]
                    if not prs:
                        continue
                    pairset = frozenset((x["run_id"], y["run_id"]) for x, y in prs)
                    if pairset in seen_pairs:
                        continue
                    labels, per = set(), {}
                    for key, d in mm:
                        eff = [good(x["metrics"][key] - y["metrics"][key], d) for x, y in prs]
                        vals = [abs(r["metrics"][key]) for r in fin]
                        noise = statistics.median(dup_diffs[key]) if dup_diffs[key] else 0.01 * statistics.median(vals)
                        noise = max(noise, 1e-12)
                        mean = float(np.mean(eff))
                        if all(e > 0 for e in eff) and mean > noise:
                            lab = "helps"
                        elif all(e < 0 for e in eff) and -mean > noise:
                            lab = "hurts"
                        else:
                            lab = "no clear effect"
                        labels.add(lab)
                        per[key] = {"label": lab, "mean_improvement": float(f"{mean:.4g}"),
                                    "noise": float(f"{noise:.4g}"),
                                    "noise_source": "duplicate configs" if dup_diffs[key] else "1% of median |value|",
                                    "pairs": [(x["experiment"] + " :: " + x["run_name"], fmt_num(x["metrics"][key]),
                                               y["experiment"] + " :: " + y["run_name"], fmt_num(y["metrics"][key]))
                                              for x, y in prs]}
                    if len(labels) != 1:
                        continue   # main-metric candidates disagree
                    if all(x["metrics"][k] == y["metrics"][k] for x, y in prs for k, _ in mm):
                        continue   # every pair ties exactly: the metric did not respond (e.g. untrained checks)
                    seen_pairs.add(pairset)
                    lab = labels.pop()
                    ph = g["phrase"][0].upper() + g["phrase"][1:]
                    if kind == "token":
                        text = f"Does {name} help {g['phrase']}?"
                        what = f"runs with '{name}' in their name vs the same config without it"
                    else:
                        text = f"{ph}, does setting {name} to {with_} instead of {without} help?"
                        what = f"{name}={with_} vs {name}={without}, all else equal"
                    fmt = "Start the answer with helps, hurts or no clear effect, e.g. `ANSWER: helps - <evidence>`."
                    weak = len(prs) < 2
                    ev = {"group": g["label"], "experiments": g["exps"], "attribute": what,
                          "bundle": members, "allowed_to_differ": func, "matched_on": rest, "main_metric": per}
                    out.append(self.q("E", g["label"], text, fmt, {"type": "sign", "gold": lab},
                                      f"{lab} ({len(prs)} matched pair{'s' * (not weak)}"
                                      f"{', weak evidence' if weak else ''}; "
                                      + "; ".join(f"{k}: mean {v['mean_improvement']:+.4g} vs noise {v['noise']:.3g}"
                                                  for k, v in per.items()) + ")",
                                      ev, weak_evidence=weak, n_pairs=len(prs)))
        return out

    # -- F: comparison
    def cat_f(self) -> list[dict]:
        out = []
        for exp in self.exp_names:
            mm = self.mm(exp)
            if not mm:
                continue
            fin = [r for r in self.runs(exp) if r["status"] == "FINISHED" and self.unique(exp, r["run_name"])
                   and all(finite(r["metrics"].get(k)) for k, _ in mm)]
            if len(fin) < 2:
                continue
            size = 3 if len(fin) >= 3 else 2
            design = set(self.params_of(self.runs(exp)))   # bookkeeping judged on the whole experiment
            combos = list(itertools.combinations(range(len(fin)), size))
            self.rng.shuffle(combos)
            for c in combos[:200]:
                rs = [fin[i] for i in c]
                diff = [k for k in self.params_of(rs) if k in design]
                if not (1 <= len(diff) <= 6) or all(seedlike("param:" + k) for k in diff):
                    continue   # seeds alone are replicates, not a comparison
                winners, ok = set(), True
                for key, d in mm:
                    w = clear_winner(ranked(rs, key, d), rel=0.005)
                    if w is None:
                        ok = False
                        break
                    winners.add(w["run_name"])
                if not ok or len(winners) != 1:
                    continue
                names = [r["run_name"] for r in rs]
                text = f"Compare {', '.join(names[:-1])} and {names[-1]} in {exp}."
                fmt = ("Name the best of them first, then what differs between them, e.g. "
                       "`ANSWER: <best run>; differs in <params>`.")
                alts = sorted({a for k in diff for a in (k, k.replace("_", " "), k.replace("_", "-"))})
                g = {"type": "rubric", "required": 2, "vocab": self.names(exp), "judge": True, "facts": [
                    {"kind": "first_name", "accept": sorted(winners)},
                    {"kind": "keywords", "any": alts}]}
                ev = {"experiment": exp, "runs": {r["run_name"]: {**{k: fmt_num(r["metrics"][k]) for k, _ in mm},
                                                                  **{p: r["params"].get(p) for p in diff}}
                                                  for r in rs},
                      "main_metric": mm, "differing_params": diff}
                out.append(self.q("F", exp, text, fmt, g, f"best: {' or '.join(sorted(winners))} "
                                  f"(by {short_list([k for k, _ in mm])}); differ in {', '.join(diff)}", ev))
                break
        return out

    # -- G: curves
    def counterpart(self, key: str, metrics: dict) -> str | None:
        """The training-split twin of an eval metric (`val/f1` -> `train/f1`), else the shortest train loss."""
        t = ctokens(key)
        for k in sorted(metrics):
            if k == key:
                continue
            tt = ctokens(k)
            if len(tt) == len(t) and all(a == b or (a in EVAL_TOK and b in TRAIN_TOK) for a, b in zip(t, tt)) \
                    and any(b in TRAIN_TOK for b in tt):
                return k
        losses = [k for k in metrics if metric_info(k)["split"] == "train" and "loss" in ctokens(k)
                  and metric_info(k)["dir"] == "min"]
        return min(losses, key=lambda k: (len(ctokens(k)), k)) if losses else None

    def cat_g(self) -> list[dict]:
        yes, no = [], []
        cands = []
        for exp in self.exp_names:
            mm = main_metric(self.runs(exp), validation_only=True)
            if not mm or len(mm) != 1:
                continue
            for r in self.runs(exp):
                if r["status"] == "FINISHED" and finite(r["metrics"].get(mm[0][0])) and self.unique(exp, r["run_name"]):
                    cands.append((exp, r, mm[0]))
        self.rng.shuffle(cands)
        for exp, r, (key, d) in cands[:80]:
            h = [(s, v) for s, v, _ in self.w.history(r["run_id"], key) if finite(v)]
            if len(h) < 5:
                continue
            steps = [s for s, _ in h]
            vals = [v for _, v in h]
            bi = max(range(len(vals)), key=lambda i: (vals[i] if d == "max" else -vals[i], -i))
            best = vals[bi]
            rng_ = abs(best - vals[0]) or max(abs(max(vals) - min(vals)), 1e-12)
            deg = good(best - vals[-1], d) / rng_ if rng_ else 0.0   # > 0: final worse than best
            tr = self.counterpart(key, r["metrics"])
            if not tr:
                continue   # no training curve: "overfit" is not a meaningful question
            train_improving = None
            if tr:
                th = {s: v for s, v, _ in self.w.history(r["run_id"], tr) if finite(v)}
                td = metric_info(tr)["dir"] or d
                after = [s for s in th if s >= steps[bi]]
                if after:
                    train_improving = good(th[max(after)] - th[min(after)], td) > 0
            after_pts = len(vals) - 1 - bi
            drop = abs(best - vals[-1]) / max(abs(best), 1e-12)
            if deg >= 0.15 and drop >= 0.01 and after_pts >= 2 and train_improving is not False:
                verdict = "yes"   # clearly worse at the end than at its best while training kept improving
            elif deg <= 0.02 and bi >= 0.8 * (len(vals) - 1):
                verdict = "no"    # best (or as good as best) at the end of training
            else:
                continue
            ok_steps = sorted({steps[i] for i, v in enumerate(vals) if abs(v - best) <= 0.01 * rng_})
            unit = min((b - a for a, b in zip(steps, steps[1:])), default=1)
            if unit == 1:
                ok_steps = sorted({x for s in ok_steps for x in (s - 1, s, s + 1)})
            if len(ok_steps) > max(3, len(steps) // 3):
                continue   # flat curve: no meaningful "best step"
            text = f"Did {r['run_name']} in {exp} overfit? At which step was it at its best?"
            fmt = "Answer yes or no, then the step, e.g. `ANSWER: yes; best at step <N>`."
            g = {"type": "rubric", "required": 2, "vocab": self.names(exp), "facts": [
                {"kind": "yesno", "gold": verdict},
                {"kind": "number", "values": ok_steps, "abs_tol": 0}]}
            ev = {"experiment": exp, "run": r["run_name"], "metric": key, "direction": d, "best_step": steps[bi],
                  "best_value": fmt_num(best), "final_step": steps[-1], "final_value": fmt_num(vals[-1]),
                  "first_value": fmt_num(vals[0]), "degradation_vs_gain": round(deg, 3),
                  "train_counterpart": tr, "train_improving_after_best": train_improving,
                  "accepted_steps": ok_steps, "n_points": len(vals)}
            (yes if verdict == "yes" else no).append(
                self.q("G", exp, text, fmt, g, f"{verdict}; best at step {steps[bi]} ({key} {fmt_num(best)}, "
                                               f"final {fmt_num(vals[-1])} at step {steps[-1]})", ev))
        return yes, no

    # -- H: failure
    def cat_h(self) -> tuple[list[dict], list[dict]]:
        strong, weak = [], []
        now = max((max(r.get("start_ms") or 0, r.get("end_ms") or 0) for r in self.w.runs), default=0)
        running = [r for r in self.w.runs if r["status"] == "RUNNING"]
        act = {r["run_id"]: self.w.last_activity(r) for r in running}
        now = max([now] + list(act.values()))
        for r in self.w.runs:
            exp = r["experiment"]
            if r["status"] == "FINISHED" or not self.unique(exp, r["run_name"]):
                continue
            if r["status"] == "RUNNING" and now - act[r["run_id"]] < STALE_MS:
                continue   # may be genuinely running
            typ, msg = error_info(r)
            stop_tags = {k: v for k, v in r["tags"].items() if not k.startswith("mlflow.") and
                         re.search(r"stop|reason|terminal|timeout|walltime|preempt|cancel|kill", k + " " + str(v), re.I)
                         and len(str(v)) < 300}
            last_steps = sorted({max(s for s, _, _ in h) for k in r["metrics"]
                                 for h in [self.w.history(r["run_id"], k)] if h})
            nonfin = None
            if r["status"] in ("FAILED", "KILLED"):
                for k in sorted(r["metrics"]):
                    for s, v, _ in self.w.history(r["run_id"], k):
                        if not finite(v) and (nonfin is None or s < nonfin[1]):
                            nonfin = (k, s)
            facts, cls, gold = [], None, ""
            if typ or msg:
                cls = "error"
                if typ:
                    facts.append({"kind": "keywords", "any": sorted({typ, typ.split(".")[-1]})})
                kw = message_keywords(msg or "", typ or "")[:5]
                if kw:
                    facts.append({"kind": "keywords", "any": kw})
                gold = f"error: {typ or ''}{': ' if typ and msg else ''}{(msg or '')[:160]}"
            elif nonfin:
                cls = "non-finite"
                facts = [{"kind": "keywords", "any": ["nan", "inf", "non-finite", "nonfinite", "diverg", "not a number",
                                                      "exploded", "overflow"]},
                         {"kind": "number", "values": [nonfin[1]], "abs_tol": 1}]
                gold = f"non-finite {nonfin[0]} from step {nonfin[1]}"
            elif r["status"] == "KILLED" and stop_tags:
                cls = "killed"
                kw = sorted({w for v in stop_tags.values() for w in message_keywords(str(v))})[:8]
                facts = [{"kind": "keywords", "any": ["kill", "terminat", "cancel", "timeout", "time limit", "walltime",
                                                      "preempt", "stopped", "aborted"]}]
                if kw:
                    facts.append({"kind": "keywords", "any": kw})
                gold = "killed: " + "; ".join(f"{k}={v}" for k, v in stop_tags.items())
            elif r["status"] == "RUNNING":
                cls = "stalled"
                facts = [{"kind": "keywords", "any": ["stall", "hung", "hang", "stuck", "no update", "stopped logging",
                                                      "not updated", "still marked", "still running", "never finished",
                                                      "zombie", "inactive", "abandoned", "no longer", "died",
                                                      "crashed", "never completed", "no progress", "no activity",
                                                      "not been updated", "orphan", "unfinished", "not finished",
                                                      "never ended", "stopped"]}]
                if last_steps:
                    facts.append({"kind": "number", "values": last_steps, "abs_tol": 0})
                gold = f"stalled: RUNNING, no activity for {(now - act[r['run_id']]) / 3.6e6:.0f} h before the " \
                       f"store's newest activity" + (f"; last step {last_steps[-1]}" if last_steps else "")
            else:
                cls = "no info"
                facts = [{"kind": "keywords", "any": ["no error", "not recorded", "no message", "no reason", "unknown",
                                                      "no traceback", "not logged", "no details", "no explanation",
                                                      "no information", "no info", "doesn't say", "does not say",
                                                      "unclear", "no indication", "not specified", "no record",
                                                      "isn't recorded", "is not recorded", "not available",
                                                      "no failure reason", "no exception"]}]
                gold = f"no cause recorded ({r['status']}, no error tags/notes, no non-finite metric)" + \
                       (f"; last step {last_steps[-1]}" if last_steps else "")
            if not facts:
                continue
            verb = {"FAILED": "fail", "KILLED": "stop"}.get(r["status"])
            text = (f"Why did {r['run_name']} in {exp} {verb}?" if verb else
                    f"Why hasn't {r['run_name']} in {exp} finished?")
            fmt = "Give the cause and the key evidence, e.g. `ANSWER: <cause>; <evidence>`."
            g = {"type": "rubric", "required": len(facts) if cls != "no info" else 1, "vocab": self.names(exp),
                 "judge": True, "facts": facts}
            ev = {"experiment": exp, "run": r["run_name"], "status": r["status"], "class": cls,
                  "error_type": typ, "error_message": (msg or "")[:300], "stop_tags": stop_tags,
                  "first_nonfinite": nonfin, "last_steps": last_steps[-5:]}
            (weak if cls == "no info" else strong).append(self.q("H", exp, text, fmt, g, gold, ev, cause_class=cls))
        return strong, weak

    # -- I: patterns
    def cat_i(self) -> list[dict]:
        out = []
        for exp in self.exp_names:
            runs = self.runs(exp)
            mm = self.mm(exp)
            if not mm or len(runs) < 6 or len(self.names(exp)) != len(runs):
                continue
            fin = [r for r in runs if r["status"] == "FINISHED" and all(finite(r["metrics"].get(k)) for k, _ in mm)]
            pk = self.params_of(fin)
            if len(fin) < 5 or not pk:
                continue
            # params that split the runs identically are confounded: score one representative per group
            part = defaultdict(list)
            for k in pk:
                vals = [r["params"].get(k) for r in fin]
                ids = {v: i for i, v in enumerate(dict.fromkeys(vals))}
                part[tuple(ids[v] for v in vals)].append(k)
            reps = {}
            for ks in part.values():
                rep = min(ks, key=lambda k: (sum(k not in r["params"] for r in fin), k))
                reps[rep] = ks
            # a param that is only logged by some runs and is constant within the groups of an always-present
            # param (e.g. an algorithm's own option vs the algorithm id) is credited to that param
            full = [k for k in reps if all(k in r["params"] for r in fin)]
            for k in [k for k in reps if k not in full]:
                owners = [p for p in full if all(len({r["params"].get(k) for r in fin if r["params"][p] == v}) == 1
                                                 for v in {r["params"][p] for r in fin})]
                if owners:
                    o = min(owners, key=lambda p: (len({r["params"][p] for r in fin}), p))
                    reps[o] = reps[o] + reps.pop(k)
            tops, winners, scores = set(), set(), {}
            for key, d in mm:
                y = pd.Series([r["metrics"][key] for r in fin])
                sc = {}
                for k in reps:
                    x = pd.Series([r["params"].get(k) for r in fin]).fillna("<missing>").astype(str)
                    if x.nunique() > 5 and all(is_numberish(v) for v in x if v != "<missing>"):
                        num = pd.to_numeric(x, errors="coerce")
                        x = pd.qcut(num.rank(method="first"), 4, labels=False).astype(str)
                    sc[k] = adj_eta2(x, y)
                best = max(sc.values())
                near = {k for k, v in sc.items() if v >= best - 0.05}
                if best < 0.1 or len(near) > 2:
                    continue   # no factor stands out
                tops |= near
                scores[key] = {k: round(v, 3) for k, v in sorted(sc.items(), key=lambda kv: -kv[1])[:5]}
                w = clear_winner(ranked(fin, key, d))
                if w:
                    winners.add(w["run_name"])
            if not tops or not winners:
                continue
            nf = sum(r["status"] != "FINISHED" for r in runs)
            alts = sorted({a for t in tops for k in reps[t] for a in (k, k.replace("_", " "), k.replace("_", "-"))})
            if nf == 0:
                fail_fact = {"kind": "keywords", "any": ["no fail", "none fail", "all finished", "all runs finished",
                                                         "all completed", "no runs failed", "0 failed", "zero fail",
                                                         "every run finished", "all succeeded", "0 of", "0%",
                                                         "no failure", "without failure", "all runs completed",
                                                         "no crashed", "none crashed"]}
            else:
                fail_fact = {"kind": "number", "values": [nf, round(100 * nf / len(runs), 1)], "abs_tol": 0,
                             "rel_tol": 0.05, "require_any": ["fail", "crash", "error", "kill", "unfinished",
                                                              "not finish", "didn't finish", "running", "stalled"]}
            text = self.rng.choice(["What patterns do you see in {e}?", "What can you tell me about how {e} went?"]
                                   ).format(e=exp)
            fmt = ("Summarise on one line what matters most for the results, how many runs failed or did not "
                   "finish, and which run is best, e.g. `ANSWER: <factor> matters most; <n> of <m> runs failed; "
                   "best is <run>`.")
            g = {"type": "rubric", "required": 2, "vocab": self.names(exp), "judge": True, "facts": [
                {"kind": "keywords", "any": alts}, fail_fact, {"kind": "names", "accept": sorted(winners)}]}
            ev = {"experiment": exp, "main_metric": mm, "adj_eta2_top": scores, "not_finished": nf,
                  "confounded_with": {t: reps[t] for t in sorted(tops) if len(reps[t]) > 1},
                  "n_runs": len(runs), "statuses": dict(Counter(r["status"] for r in runs)),
                  "best_runs": sorted(winners)}
            conf = sum(len(reps[t]) - 1 for t in tops)
            out.append(self.q("I", exp, text, fmt, g, f"top factor: {', '.join(sorted(tops))}"
                                                     f"{f' (+{conf} confounded params)' if conf else ''}; {nf} of {len(runs)} "
                                                     f"runs not finished; best: {', '.join(sorted(winners))}", ev))
        return out

    # -- assemble
    def generate(self) -> tuple[list[Question], dict]:
        picked: dict[str, list[dict]] = {}
        avail: dict[str, int] = {}
        for cat in CATEGORIES:
            fn = getattr(self, f"cat_{cat.lower()}")
            res = fn()
            if cat == "E":
                strong = [c for c in res if not c["meta"]["weak_evidence"]]
                weakc = [c for c in res if c["meta"]["weak_evidence"]]
                sel = self.choose(strong)
                sel += self.choose(weakc, self.n - len(sel)) if len(sel) < self.n else []
                cands = res
            elif cat == "G":
                yes, no = res
                ny = min(len(yes), (self.n + 1) // 2)
                sel = self.choose(yes, ny)
                sel += self.choose(no, self.n - len(sel))
                if len(sel) < self.n:
                    sel += self.choose([c for c in yes if c not in sel], self.n - len(sel))
                cands = yes + no
            elif cat == "H":
                strong, weakc = res
                sel = self.choose_by(strong, lambda c: c["meta"]["cause_class"])
                sel += self.choose(weakc, self.n - len(sel)) if len(sel) < self.n else []
                cands = strong + weakc
            elif cat == "A":
                amb = [c for c in res if c["meta"]["ambiguous"]]
                clear = [c for c in res if not c["meta"]["ambiguous"]]
                sel = self.choose(clear, self.n - min(1, len(amb))) if clear else []
                sel += self.choose(amb, self.n - len(sel))
                if len(sel) < self.n:
                    sel += self.choose([c for c in clear if c not in sel], self.n - len(sel))
                cands = res
            else:
                cands = res
                sel = self.choose(res)
            sel = [c for c in sel if c["natural"]["ok"]]
            avail[cat] = len(cands)
            picked[cat] = sel
            if not sel:
                self.skipped[cat] = SKIP_REASON[cat]
            elif len(sel) < self.n:
                self.skipped[cat] = f"only {len(sel)} of {self.n}: " + SKIP_REASON[cat]
        qs = []
        for cat, sel in picked.items():
            for i, c in enumerate(sel, 1):
                qs.append(Question(id=f"{cat}{i:02d}", category=cat, question=c["text"], fmt=c["fmt"],
                                   grader=c["grader"], gold=c["gold"],
                                   meta={"category_name": CATEGORIES[cat], **c["meta"]},
                                   preamble=PREAMBLE, evidence=c["evidence"], natural=c["natural"]))
        meta = {"generator": "bench.questions_v2", "seed": self.seed, "per_category": self.n,
                "categories": CATEGORIES, "out_of_scope": OUT_OF_SCOPE,
                "counts": {c: len(v) for c, v in picked.items()}, "candidates": avail,
                "skipped": self.skipped, "n_experiments": len(self.exp_names), "n_runs": len(self.w.runs)}
        return qs, meta


SKIP_REASON = {
    "A": "no experiment with >= 2 finished runs, an inferable main metric and a unique clear winner",
    "B": "no experiment with >= 4 uniquely named runs and a spread-out quality metric",
    "C": "no experiment with >= 2 runs, varying params and 3-60 keys to list",
    "D": "no discriminative, substring-safe concept token shared by 2..~40% of experiments",
    "E": "no attribute with matched pairs of finished runs that differ only in it",
    "F": "no set of 2-3 finished runs with a clear winner and 1-6 differing params",
    "G": "no finished run with an unambiguous eval-split main metric whose curve clearly overfits or not",
    "H": "no failed, killed or stalled run",
    "I": "no experiment with >= 6 runs, >= 5 finished, a varying param and a factor explaining the metric",
}


def _common_prefix(names: list[str]) -> str:
    p = names[0]
    for n in names[1:]:
        while not n.startswith(p):
            p = p[:-1]
    return p


def echoes(value, run_name: str) -> bool:
    """The param value repeats the run name (or its last path segment), e.g. an output dir named after the run."""
    v, n = str(value).strip().lower(), str(run_name).strip().lower()
    if len(v) < 4 or is_numberish(v):
        return False
    last = n.rsplit("/", 1)[-1]
    return n in v or (len(last) >= 4 and last in v) or v.rsplit("/", 1)[-1] == last


def _truthy(v) -> bool:
    return str(v).lower() in ("true", "1", "yes", "on", "enabled")


def empty(v) -> bool:
    return v is None or str(v).strip().lower() in ("", "none", "null", "nan", "{}", "[]", "()")


def seedlike(feature: str) -> bool:
    """`param:seed`, `param:data_seed`, `tok:seed2`: replicate indices, never treated as attributes."""
    return any(t.startswith("seed") for t in ctokens(feature.split(":", 1)[1]))


def _labels(v: dict, ids: list) -> tuple:
    """Partition of runs induced by a feature, as first-seen labels (comparable across features)."""
    seen = {}
    return tuple(seen.setdefault(v[i], len(seen)) for i in ids)


def _is_function(f: tuple, part: tuple) -> bool:
    """Feature partition f is constant within every group of `part`."""
    m = {}
    return all(m.setdefault(p, x) == x for p, x in zip(part, f))


def _describe(members: list[str], feats: dict, ids: list):
    """Readable name for a bundle: a meaningful name token, else the most readable param."""
    toks = [f[4:] for f in members if f.startswith("tok:")]
    toks = [t for t in toks if len(t) >= 3 and re.fullmatch(r"[a-z][a-z0-9]*", t) and t not in STOP]
    if toks:
        t = max(toks, key=lambda t: (len(t), t))
        return "token", t, {i: feats["tok:" + t][i] for i in ids}
    params = [f[6:] for f in members if f.startswith("param:")]
    if not params:
        return None
    k = min(params, key=lambda k: (all(is_numberish(v) for v in feats["param:" + k].values() if v is not None),
                                   len(k), k))
    return "param", k, {i: feats["param:" + k][i] for i in ids}


def orient(a, b, na: int, nb: int) -> tuple:
    """(without, with) for a two-value param attribute: the truthy value, else the rarer one, else the larger."""
    if _truthy(a) != _truthy(b):
        return (b, a) if _truthy(a) else (a, b)
    if na != nb:
        return (a, b) if nb < na else (b, a)
    return (a, b) if _numkey(a) < _numkey(b) else (b, a)


def _numkey(v):
    try:
        return (0, float(v), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(v))


def nice_between(lo: float, hi: float) -> float:
    """A short number strictly between two values (lo, hi in either order)."""
    a, b = sorted((lo, hi))
    mid = (a + b) / 2
    for sig in range(2, 8):
        t = float(f"{mid:.{sig}g}")
        if a < t < b:
            return t
    return mid


def adj_eta2(x: pd.Series, y: pd.Series) -> float:
    """Adjusted share of variance of y explained by grouping on x (one-way ANOVA, Kelley's epsilon²)."""
    n, k = len(y), x.nunique()
    if k < 2 or n - k < 1:
        return 0.0
    sst = float(((y - y.mean()) ** 2).sum())
    if sst == 0:
        return 0.0
    ssw = float(sum(((g - g.mean()) ** 2).sum() for _, g in y.groupby(x.values)))
    msw = ssw / (n - k)
    return max(0.0, 1 - msw / (sst / (n - 1)))


def generate(world: World, seed: int = 0, per_category: int = 3) -> tuple[list[Question], dict]:
    return Gen(world, seed, per_category).generate()


def save(qs: list[Question], meta: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "questions": [asdict(q) for q in qs]}, indent=1, default=str))


def main(argv=None):
    from bench.run import DATA_ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None, help="name under data/datasets/ (sets the URI and the output)")
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--per-category", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true", help="print counts only (for private stores)")
    a = ap.parse_args(argv)
    uri = a.tracking_uri or (f"sqlite:///{DATA_ROOT / 'data' / 'datasets' / a.dataset / 'mlflow.db'}"
                             if a.dataset else None)
    if not uri:
        sys.exit("give --dataset or --tracking-uri")
    out = a.out or (DATASETS_DIR / a.dataset / "questions_v2.json" if a.dataset else Path("questions_v2.json"))
    snap, tmp = snapshot(uri)
    try:
        qs, meta = generate(load_world(snap), a.seed, a.per_category)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    meta["source"] = a.dataset or "tracking-uri"
    save(qs, meta, out)
    print(f"{len(qs)} questions -> {out}")
    print("counts:", meta["counts"])
    for c, why in meta["skipped"].items():
        print(f"  {c}: {why}")
    if not a.quiet:
        for q in qs:
            print(f"{q.id} {q.question}\n     gold: {q.gold[:200]}")


if __name__ == "__main__":
    main()
