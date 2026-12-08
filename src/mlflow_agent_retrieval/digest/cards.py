"""Config diffs and run cards (`run_cards`): ~40-60 cl100k tokens per run."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace

import pandas as pd

from .fmt import fmt_duration, fmt_value, mname, n_tokens, pname, sig, truncate_words

CARD_MAX = 76  # ~60 before run names were added next to every alias


def is_significant(c: str, old, new, ranges: dict) -> bool:
    """Categorical changes always count; log-scale params need > LOG_RATIO x, others > LIN_FRAC of the
    experiment's explored range."""
    try:
        fo, fn = float(old), float(new)
    except (TypeError, ValueError):
        return True
    lo, hi = ranges.get(c, (None, None))
    if lo is not None and hi is not None and not (lo > 0 and hi / lo > LOG_SPAN):
        return hi > lo and abs(fn - fo) > LIN_FRAC * (hi - lo)
    if fo > 0 and fn > 0:
        return max(fn / fo, fo / fn) > LOG_RATIO
    return fo != fn


LOG_SPAN = 20.0  # params spanning > 20x are treated as log-scale (lr, wd, often batch size)
LOG_RATIO = 1.5
LIN_FRAC = 0.25


def config_diff(ptab: pd.DataFrame, run_id: str, ref_id: str, vary: list[str], order: list[str],
                ranges: dict | None = None) -> list[tuple[str, str, str, bool]]:
    """Params in `vary` that differ between ref and run, as (param, old, new, significant):
    significant changes first (by experiment importance order), then minor ones."""
    if run_id not in ptab.index or ref_id not in ptab.index:
        return []
    ranges = ranges or {}
    a, b = ptab.loc[ref_id], ptab.loc[run_id]
    out = []
    for c in vary:
        va, vb = a.get(c), b.get(c)
        na, nb = va is None or (isinstance(va, float) and math.isnan(va)), vb is None or (isinstance(vb, float) and math.isnan(vb))
        if na and nb:
            continue
        if na != nb or str(va) != str(vb):
            try:
                if not (na or nb) and float(va) == float(vb):
                    continue
            except ValueError:
                pass
            o, n = None if na else va, None if nb else vb
            out.append((c, o, n, (na != nb) or is_significant(c, o, n, ranges)))
    rank = {c: i for i, c in enumerate(order)}
    out.sort(key=lambda t: (not t[3], rank.get(t[0], len(rank)), t[0]))
    return out


def fmt_diff(diff: list, k: int, names: int = 0) -> str:
    """k significant changes with values; if k == 0, up to `names` significant param names only."""
    if not diff:
        return ""
    major = [d for d in diff if d[3]]
    n_minor = len(diff) - len(major)
    if k <= 0 and names > 0 and major:
        shown_n = [pname(c) for c, *_ in major[:names]]
        extra = ([f"+{len(major) - len(shown_n)} more"] if len(major) > len(shown_n) else []) + \
                ([f"+{n_minor} minor"] if n_minor else [])
        return "Δ " + ", ".join(shown_n) + (" " + " ".join(extra) if extra else "")
    shown = major[:k] if k > 0 else []
    extra = []
    if len(major) > len(shown):
        extra.append(f"+{len(major) - len(shown)} more")
    if n_minor:
        extra.append(f"+{n_minor} minor")
    parts = [f"{pname(c)} {fmt_value(o)}→{fmt_value(n)}" for c, o, n, _ in shown]
    if not parts:
        return "Δ " + ", ".join(e.lstrip("+").replace("more", "major") for e in extra)
    return "Δ " + ", ".join(parts) + (" " + " ".join(extra) if extra else "")


_TAG_TEXT = {"still_improving": "still improving", "no_learning": "no learning",
             "nonfinite_loss": "inf loss (recovered)", "pruned": "pruned by tuner"}
# most informative first; when the budget forces dropping tags, the tail goes first
TAG_PRIORITY = ["pruned", "diverged", "stalled", "nonfinite_loss", "overfit", "no_learning", "unstable",
                "still_improving", "plateau", "truncated", "converged"]


def fmt_tags(tags: list[str], overfit_sev: str | None, failure: str | None,
             plateau_step: int | None = None, unit: str = "ep") -> list[str]:
    pr = {t: i for i, t in enumerate(TAG_PRIORITY)}
    out = []
    for t in sorted(tags, key=lambda t: pr.get(t, len(pr))):
        if t == "converged" and ("overfit" in tags or "plateau" in tags):
            continue  # "converged" reads as healthy; overfit/plateau is the useful signal
        if failure and t in ("truncated", "stalled", "diverged"):
            continue  # already said by the failure segment
        if t == "overfit":
            out.append("mild overfit" if overfit_sev == "mild" else "overfit")
        elif t == "plateau":
            out.append(f"plateau@{unit}{plateau_step}" if plateau_step is not None else "plateau")
        else:
            out.append(_TAG_TEXT.get(t, t))
    return out


def quote_text(text) -> str:
    """Untrusted free text (notes) as a JSON-style string: its own quotes, backslashes and control
    characters are escaped, so it can never close the delimiter it is shown in."""
    return json.dumps(" ".join(str(text).split()), ensure_ascii=False)


_IDENT_RE = re.compile(r"\b(r\d+) \(([^()]*(?:\([^()]*\)[^()]*)*)\)")


def ident(alias: str, run_name, max_name: int = 40) -> str:
    """The one run-identity format used everywhere: `alias (run_name)`."""
    missing = run_name is None or (isinstance(run_name, float) and math.isnan(run_name))
    name = "" if missing else " ".join(str(run_name).split())
    if not name:
        return f"{alias} (no name)"
    if len(name) > max_name:
        name = name[:max_name - 1] + "…"
    return f"{alias} ({name})"


@dataclass
class CardInput:
    alias: str  # identity string, `r12 (run_name)`
    exp_short: str
    status: str
    lineage: str  # "parent r98" / "vs best r7" / "best run" / ""
    diff: list = field(default_factory=list)
    metric: str | None = None
    final: float | None = None
    best: float | None = None
    best_step: int | None = None
    rank: str | None = None
    tags: list[str] = field(default_factory=list)
    failure: str | None = None
    last_step: int | None = None
    full_steps: int | None = None
    duration: float | None = None
    note: str | None = None
    silent_s: float | None = None
    unit: str = "ep"  # "ep" for per-epoch curves, "step" otherwise
    n_steps: int | None = None  # points in the primary curve (1 = final value only)
    status_note: str | None = None  # replaces the duration segment, e.g. "pruned"
    has_metrics: bool = False  # metrics were logged, even if none is the primary


def _metric_seg(c: CardInput) -> str:
    if not c.metric:
        return "no primary metric value" if c.has_metrics else "no metrics logged"
    m = mname(c.metric)
    if c.final is None and c.best is None:
        return f"{m} n/a"
    fin = sig(c.final) if c.final is not None else "nan"
    if c.best is None or c.best_step is None or (c.n_steps is not None and c.n_steps <= 1):
        return f"{m} {fin}"
    if c.final is not None and sig(c.best) == fin:
        return f"{m} {fin} (best @{c.unit}{c.best_step})"
    return f"{m} {fin} (best {sig(c.best)}@{c.unit}{c.best_step})"


def _status_seg(c: CardInput) -> str:
    dur = fmt_duration(c.duration) if c.duration is not None else None
    if c.failure:
        # step positions only mean something when the experiment logs curves
        curvy = c.full_steps is None or c.full_steps > 1
        where = f" @{c.unit}{c.last_step}" if c.last_step is not None and curvy else ""
        if where and c.full_steps:
            where += f"/{c.full_steps - 1}"
        if c.failure == "stalled" and c.silent_s:
            return f"{c.status} stalled{where}, silent {fmt_duration(c.silent_s)}"
        return f"{c.status} {c.failure}{where}" + (f" after {dur}" if dur else "")
    st = f"{c.status} {c.status_note}" if c.status_note else c.status
    return f"{st} {dur}" if dur else st


def render_card(c: CardInput, note_words: int = 10, k_diff: int = 2, diff_names: int = 3, show_exp: bool = True,
                show_rank: bool = True, max_tags: int = 4) -> str:
    head = [c.alias + (f" [{c.exp_short}]" if show_exp and c.exp_short else "")]
    if c.lineage:
        head.append(c.lineage)
    d = fmt_diff(c.diff, k_diff, diff_names)
    if d:
        head.append(d)
    body = [_metric_seg(c) + (f" {c.rank}" if show_rank and c.rank else "")]
    tags = c.tags  # already display-formatted (see fmt_tags)
    if tags:
        body.append(", ".join(tags[:max_tags]))  # tags are priority-sorted: drop the tail
    body.append(_status_seg(c))
    if c.note and note_words > 0:
        body.append(f"note: {quote_text(truncate_words(c.note, note_words))}")
    return " | ".join(head) + "\n" + " | ".join(body)


def make_card(c: CardInput) -> tuple[str, int]:
    """Render with progressively less detail until within CARD_MAX tokens."""
    # the note (human hypothesis) is the hardest thing to recover elsewhere: trim it last-ish
    plans = [
        dict(),
        dict(show_exp=False),
        dict(show_exp=False, max_tags=3),
        dict(show_exp=False, max_tags=3, k_diff=1),
        dict(show_exp=False, max_tags=2, k_diff=1),
        dict(show_exp=False, max_tags=2, k_diff=1, show_rank=False),
        dict(show_exp=False, max_tags=2, k_diff=0, show_rank=False),  # param names only
        dict(show_exp=False, max_tags=2, k_diff=0, show_rank=False, note_words=8),
        dict(show_exp=False, max_tags=1, k_diff=0, show_rank=False, note_words=6),
        dict(show_exp=False, max_tags=1, k_diff=0, diff_names=1, show_rank=False, note_words=5),
        dict(show_exp=False, max_tags=1, k_diff=0, diff_names=0, show_rank=False, note_words=4),
        dict(show_exp=False, max_tags=1, k_diff=0, diff_names=0, show_rank=False, note_words=0),
    ]
    for p in plans:
        text = render_card(c, **p)
        n = n_tokens(text)
        if n <= CARD_MAX:
            return text, n
    # still too long: shorten run names (this one's and the lineage's), never the metrics
    def short(m):
        return ident(m[1], m[2], name_len)
    base = replace(c)
    for name_len in (24, 14, 8):
        c2 = replace(base, alias=_IDENT_RE.sub(short, base.alias), lineage=_IDENT_RE.sub(short, base.lineage or ""))
        text = render_card(c2, **plans[-1])
        n = n_tokens(text)
        if n <= CARD_MAX:
            return text, n
    return text, n
