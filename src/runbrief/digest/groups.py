"""Run hierarchy and lifecycle (the `run_groups` table).

Hierarchy comes from MLflow's `mlflow.parentRunId` tag, at any depth. A parent is classified from its
children, not from domain vocabulary:
  * `sweep`   : children differ in real hyperparameters (an Optuna study, a grid). Children (`trial`)
                compete on metrics; the parent does not.
  * `repeats` : children differ only in seed / fold / split-like params (or not at all): they are repeats
                of the parent's configuration (CV folds, backtest windows, seeds). The parent competes;
                its children (`repeat`) do not. A parent without its own value gets the mean of its
                children (see core).
Lifecycle: a run resumed by another one (tag `resumed_from`, ...) is a `segment` of one logical training;
the last run of the chain carries the merged curve and competes, segments do not.
Orphans (parent id not synced) are treated as plain runs.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

# params that distinguish repeats of one configuration rather than configurations
REPEAT_PARAM = re.compile(
    r"(^|[._/-])(seed|seeds|random_state|rng|fold|folds|fold_id|cv_fold|split|split_id|cutoff|origin|window|"
    r"repeat|rep|replicate|shard|backtest|run_idx|run_index|trial_seed)([._/-]|\d|$)", re.I)
RESUME_TAGS = ("runbrief.resumed_from", "resumed_from", "resume_from", "resumed_from_run_id", "resume_run_id",
               "continued_from")


@dataclass
class Groups:
    parent: dict[str, str] = field(default_factory=dict)  # child -> synced parent (mlflow.parentRunId)
    orphans: dict[str, str] = field(default_factory=dict)  # child -> parent id that is not in the mirror
    kind: dict[str, str] = field(default_factory=dict)  # parent -> sweep | repeats
    children: dict[str, list[str]] = field(default_factory=dict)
    resumed_as: dict[str, str] = field(default_factory=dict)  # segment -> next run of the chain
    chain_end: dict[str, str] = field(default_factory=dict)  # segment -> last run of the chain
    resume_why: dict[str, str] = field(default_factory=dict)

    def is_parent(self, r: str) -> bool:
        return r in self.children

    def role(self, r: str) -> str:
        """sweep | repeats | trial | repeat | segment | run"""
        if r in self.chain_end:
            return "segment"
        if r in self.kind:
            return self.kind[r]
        p = self.parent.get(r)
        if p is not None:
            return "trial" if self.kind.get(p) == "sweep" else "repeat"
        return "run"

    def competes(self, r: str) -> bool:
        """Whether a run is ranked against others on metrics (leaderboards, importance, memory)."""
        return self.role(r) in ("run", "trial", "repeats")

    def rows(self) -> list[tuple]:
        out = []
        ids = set(self.parent) | set(self.children) | set(self.chain_end) | set(self.orphans)
        for r in sorted(ids):
            role = self.role(r)
            grp = self.chain_end.get(r) or self.parent.get(r)
            n = len(self.children.get(r, []))
            detail = self.resume_why.get(r) or (f"parent {self.orphans[r][:8]} not synced" if r in self.orphans else None)
            out.append((r, role, grp, n or None, detail))
        return out


def _clean(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    s = str(x).strip()
    return s or None


def build_groups(runs: pd.DataFrame, run_tags: dict[str, dict], params_by_run: dict[str, dict]) -> Groups:
    g = Groups()
    known = set(runs["run_id"])
    exp_of = dict(zip(runs["run_id"], runs["experiment_id"]))
    by_name: dict[tuple, list[str]] = {}
    for r, e, n in zip(runs["run_id"], runs["experiment_id"], runs["run_name"]):
        if _clean(n):
            by_name.setdefault((e, str(n)), []).append(r)
    for r in runs["run_id"]:
        p = _clean(run_tags.get(r, {}).get("mlflow.parentRunId"))
        if not p or p == r:
            continue
        if p in known:
            g.parent[r] = p
            g.children.setdefault(p, []).append(r)
        else:
            g.orphans[r] = p
    # break accidental cycles: a run cannot be its own ancestor
    for r in list(g.parent):
        seen, cur = {r}, g.parent.get(r)
        while cur is not None:
            if cur in seen:
                g.children[g.parent[r]].remove(r)
                del g.parent[r]
                break
            seen.add(cur)
            cur = g.parent.get(cur)
    g.children = {p: c for p, c in g.children.items() if c}
    for p, kids in g.children.items():
        sub = pd.DataFrame.from_records([params_by_run.get(k, {}) for k in kids])
        vary = [c for c in sub.columns if sub[c].notna().any() and sub[c].fillna("\0").nunique() > 1]
        real = [c for c in vary if not REPEAT_PARAM.search(c)]
        g.kind[p] = "sweep" if real else "repeats"

    # resumed runs: predecessor -> successor
    for r in runs["run_id"]:
        tags = run_tags.get(r, {})
        for k in RESUME_TAGS:
            v = _clean(tags.get(k))
            if not v:
                continue
            pred = v if v in known else None
            if pred is None:
                cands = by_name.get((exp_of[r], v), [])
                pred = cands[0] if len(cands) == 1 else None
            if pred and pred != r and pred not in g.resumed_as:
                g.resumed_as[pred] = r
                g.resume_why[pred] = f"tag {k}"
            break
    for pred in g.resumed_as:
        cur, seen = pred, {pred}
        while cur in g.resumed_as and g.resumed_as[cur] not in seen:
            cur = g.resumed_as[cur]
            seen.add(cur)
        g.chain_end[pred] = cur
    return g


def merge_resumed(by_run: dict[str, dict], g: Groups) -> dict[str, str]:
    """Prepend each segment's curve to its successor's, in chain order. Returns run -> note.
    Steps that restart (a successor logging from 0 again) are offset after the predecessor's last step."""
    import numpy as np

    notes: dict[str, str] = {}
    order: list[str] = []
    preds = {s: p for p, s in g.resumed_as.items()}

    def depth(r):
        d = 0
        while r in preds and d < 1000:
            r, d = preds[r], d + 1
        return d
    for succ in sorted(preds, key=depth):  # earliest successor first: predecessors are merged already
        order.append(succ)
        pred = preds[succ]
        a, b = by_run.get(pred, {}), by_run.get(succ, {})
        merged = dict(b)
        restarted = False
        for k, (ps, pv, pt) in a.items():
            if k not in b:
                merged[k] = (ps, pv, pt)
                continue
            ss, sv, st = b[k]
            if len(ss) and len(ps) and ss[0] <= ps[0]:  # steps went backwards: offset the successor
                ss = ss + (ps[-1] + 1 - ss[0])
                restarted = True
            keep = ps < (ss[0] if len(ss) else np.inf)
            merged[k] = (np.concatenate([ps[keep], ss]), np.concatenate([pv[keep], sv]), np.concatenate([pt[keep], st]))
        by_run[succ] = merged
        last = max((int(c[0][-1]) for c in a.values() if len(c[0])), default=None)
        notes[succ] = "resumed from earlier run" + (f" at step {last + 1}" if last is not None else "") + \
            ("; steps restarted, offset" if restarted else "")
    return notes


def n_by_kind(g: Groups, ids) -> Counter:
    return Counter(g.role(r) for r in ids)
