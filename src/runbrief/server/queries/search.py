"""search_notes: BM25 over run notes, errors, failure evidence and cards (swappable retriever)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

import numpy as np

from runbrief.digest.cards import quote_text
from runbrief.server.context import Ctx, ToolError, parse_k
from runbrief.server.format import clip_text, fit_rows, fmt
from runbrief.server.limits import BUDGETS


_TOKEN_RE = re.compile(r"[a-z0-9_.]+")
_STOP = {"the", "a", "an", "of", "to", "in", "and", "or", "is", "was", "for", "on", "at", "with",
         "it", "this", "that", "by", "as", "be", "run", "runs"}


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN_RE.findall(text.lower()):
        t = t.strip(".")
        if not t or t in _STOP:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class Retriever(Protocol):
    """Search hook. Replace with set_retriever() (e.g. hybrid BM25 + embeddings)."""

    def search(self, query: str, docs: dict[str, str], k: int) -> list[tuple[str, float]]: ...


class BM25Retriever:
    """Plain Okapi BM25 over in-memory documents, index cached per corpus."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self._key = None

    def _index(self, docs: dict[str, str]):
        key = (len(docs), hash(tuple(sorted(docs.items()))))
        if key == self._key:
            return
        self._key = key
        self.ids = list(docs)
        self.tf = [Counter(tokenize(docs[i])) for i in self.ids]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=float)
        self.avg = float(self.len.mean()) if len(self.len) else 1.0
        df = Counter(t for c in self.tf for t in c)
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query, docs, k):
        self._index(docs)
        q = tokenize(query)
        scores = []
        for i, c in enumerate(self.tf):
            s = 0.0
            for t in q:
                if t in c:
                    tf = c[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s > 0:
                scores.append((self.ids[i], s))
        scores.sort(key=lambda t: -t[1])
        return scores[:k]


_RETRIEVER: Retriever = BM25Retriever()


def set_retriever(r: Retriever) -> None:
    """Swap the search backend (hook for hybrid embedding search)."""
    global _RETRIEVER
    _RETRIEVER = r


def corpus(ctx: Ctx, run_ids) -> dict[str, dict[str, str]]:
    """run_id -> {field: text} for notes, errors, failure evidence and cards."""
    docs: dict[str, dict[str, str]] = {}
    r = ctx.runs.loc[list(run_ids)]
    for rid, x in r.iterrows():
        d = {}
        if isinstance(x.note, str) and x.note.strip():
            d["note"] = x.note
        err = " ".join(s for s in (x.error_type, x.error_message) if isinstance(s, str))
        if err:
            d["error"] = err
        docs[rid] = d
    if ctx.has("run_failures"):
        for rid, cls, ev in ctx.con.execute("select run_id, failure_class, evidence from run_failures").fetchall():
            if rid in docs:
                docs[rid]["failure"] = f"{cls} {ev or ''}".strip()
    if ctx.has("run_cards"):
        for rid, card in ctx.con.execute("select run_id, card from run_cards").fetchall():
            if rid in docs and card:
                docs[rid]["card"] = card
    return docs


def _snippet(fields: dict[str, str], query: str, words: int = 22) -> str:
    q = set(tokenize(query))
    note = fields.get("note", "")
    if note and q & set(tokenize(note)):  # notes are shown in full (cards truncate them)
        return f"[note] {quote_text(clip_text(note, 60))}"
    best, best_s, best_f = "", -1, ""
    for f, text in fields.items():
        for sent in re.split(r"(?<=[.;!?\n])\s+", text):
            s = len(q & set(tokenize(sent)))
            if s > best_s:
                best, best_s, best_f = sent.strip(), s, f
    w = best.split()
    if len(w) > words:
        hits = [i for i, t in enumerate(w) if set(tokenize(t)) & q]
        start = max(0, (hits[0] if hits else 0) - 5)
        best = ("..." if start else "") + " ".join(w[start:start + words]) + "..."
    return f"[{best_f}] {quote_text(best)}"


def search_notes(ctx: Ctx, query, experiment, k) -> str:
    q = str(query or "").strip()
    if not tokenize(q):
        raise ToolError("Give a search query with real words, e.g. search_notes('out of memory').")
    k = parse_k(k, hi=20)
    if experiment:
        exp = ctx.experiment(experiment)
        scope = ctx.exp_runs(exp).index
    else:
        exp, scope = None, ctx.runs.index
    fields = corpus(ctx, scope)
    docs = {r: "\n".join(f.values()) for r, f in fields.items() if f}
    hits = _RETRIEVER.search(q, docs, k + 1000)
    where = f" in {exp}" if exp else ""
    if not hits:
        return (f"No matches for '{q}'{where}. Try other words (e.g. oom, nan, diverged, timeout, "
                f"stalled) or failures().")
    rows = []
    for rid, s in hits:
        e = "" if exp else f" {ctx.runs.at[rid, 'experiment_name']}"
        snip = _snippet(fields[rid], q)
        rows.append(f"{ctx.ident(rid)}{e} {fmt(s)}: {ctx.sanitize(snip)}")
    head = [f"search '{q}'{where}: {len(hits)} matching runs (BM25 over notes, errors, cards)"]
    shown = rows[:k]
    foot = [f"(+{len(rows) - k} more, use k={min(len(rows), 20)})"] if len(rows) > k else []
    return fit_rows(head, shown, foot, BUDGETS["search_notes"],
                    lambda s, h: f"(+{h} more cut at token cap, use k={max(s, 1)})")
