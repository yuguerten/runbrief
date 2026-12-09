"""Plain-text formatting shared by the tools: token counting, numbers, tables, budget fitting."""
from __future__ import annotations

import difflib
import functools
import math
from typing import Callable

import tiktoken


@functools.lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding("cl100k_base")


def n_tokens(text: str) -> int:
    return len(_enc().encode(text))


def fmt(x) -> str:
    """3 significant figures, compact exponents, '-' for missing."""
    if x is None:
        return "-"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x) or abs(x) >= 1e300:  # sqlite stores +inf as ~1.8e308
        return "inf" if x > 0 else "-inf"
    if x == 0:
        return "0"
    ax = abs(x)
    if 1000 <= ax < 1e6:
        digits = int(math.floor(math.log10(ax))) - 2
        return str(int(round(x, -digits)))
    s = f"{x:.3g}"
    if "e" in s:
        m, e = s.split("e")
        s = f"{m}e{int(e)}"
    return s


def fmt_final(v) -> str:
    """Final metric value; NULL/NaN/inf in features means the run ended non-finite."""
    s = fmt(v)
    return "non-finite" if s in ("-", "NaN", "inf", "-inf") else s


def fmt_param(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    s = str(v)
    try:
        f = float(s)
    except ValueError:
        return s[:24]
    if math.isfinite(f) and f == int(f) and abs(f) < 1e9 and "e" not in s.lower():
        return str(int(f))
    return fmt(f)


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Space-aligned plain-text table; returns lines (header first)."""
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    out = []
    for r in [header, *rows]:
        out.append(" ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())
    return out


def fit_rows(head: list[str], rows: list[str], foot: list[str], budget: int,
             hint: Callable[[int, int], str]) -> str:
    """Keep as many rows as fit in the budget; hint(shown, hidden) explains the cut."""
    full = "\n".join(head + rows + foot)
    if n_tokens(full) <= budget:
        return full
    fixed = n_tokens("\n".join(head + foot)) + 20
    kept, used = [], fixed
    for r in rows:
        t = n_tokens(r) + 1
        if used + t > budget:
            break
        kept.append(r)
        used += t
    lines = head + kept
    if len(kept) < len(rows):
        lines.append(hint(len(kept), len(rows) - len(kept)))
    return "\n".join(lines + foot)


def cap(text: str, budget: int) -> str:
    """Hard safety cap: cut whole lines (then characters) until under budget."""
    if n_tokens(text) <= budget:
        return text
    lines = text.split("\n")
    total = len(lines)
    while lines:
        note = f"(+{total - len(lines)} more lines, output capped at {budget} tokens)"
        cand = "\n".join(lines + [note])
        if n_tokens(cand) <= budget:
            return cand
        if len(lines) == 1:
            ids = _enc().encode(lines[0])[: max(budget - 20, 10)]
            return _enc().decode(ids) + "... (cut at token cap)"
        lines.pop()
    return "(output capped)"


def clip_text(text: str, budget: int) -> str:
    ids = _enc().encode(text)
    if len(ids) <= budget:
        return text
    return _enc().decode(ids[: max(budget - 3, 1)]).rstrip() + "..."


def one_line(text, budget: int = 15) -> str:
    """Collapse whitespace; for tracebacks keep only the final exception line."""
    t = str(text or "").strip()
    if "Traceback" in t:
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        t = lines[-1] if lines else t
    return clip_text(" ".join(t.split()), budget)


def did_you_mean(word: str, options, n: int = 3) -> list[str]:
    opts = list(dict.fromkeys(str(o) for o in options))
    low = {o.lower(): o for o in opts}
    hits = difflib.get_close_matches(word.lower(), list(low), n=n, cutoff=0.5)
    subs = [o for lo, o in low.items() if word.lower() in lo and low[lo] not in hits]
    return ([low[h] for h in hits] + subs)[:n]
