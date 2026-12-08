"""Answer extraction and machine graders.

Every question carries a `grader` dict: {"type": ..., **params}. `grade(answer, grader)` returns
{"score": float in [0, 1], "correct": bool, "detail": str}.

Grader types
- exact     : {"accept": [str, ...]}; run names (cfg-N) are matched as tokens, other strings
              case-insensitively after normalisation (substring of the answer when `contains`).
- choice    : {"options": [...], "gold": str}; correct iff the gold option is mentioned and no other.
- numeric   : {"value": float, "abs_tol": float, "rel_tol": float}; first number in the answer.
- set       : {"gold": [...], "kind": "run"|"number"|"word", "mode": "f1"|"any", "threshold": float}
- keywords  : {"groups": [[alt, alt], [alt]]}; every group needs one alternative present.
- names     : {"gold": [...], "vocab": [...], "mode": "f1"|"any", "threshold": float, "require": [[alt]]};
              set overlap on
              arbitrary run names (e.g. MLflow defaults like `bold-cat-123`). The answer's items are the
              vocab names that occur in it as whole tokens, so a gold name is never matched inside a
              longer one (`trial-1` vs `trial-10`). Matching is case-insensitive.

`llm_judge` is an optional fallback (off by default) that asks a cheap Claude model, without tools,
whether a free-text answer matches the gold answer.
"""
from __future__ import annotations

import json
import re
import subprocess

ANSWER_RE = re.compile(r"^\s*\**\s*ANSWER\s*\**\s*[:：]\s*\**\s*(.*?)\s*\**\s*$", re.IGNORECASE | re.MULTILINE)
RUN_RE = re.compile(r"\bcfg[-_ ]?(\d+)\b", re.IGNORECASE)
NUM_RE = re.compile(r"[-+]?(?:\d+(?:[.,]\d+)?|\.\d+)(?:[eE][-+]?\d+)?")


def extract_answer(text: str | None) -> tuple[str, bool]:
    """Return (answer, found_marker). Uses the LAST `ANSWER:` line; falls back to the last non-empty line."""
    if not text:
        return "", False
    hits = ANSWER_RE.findall(text)
    if hits:
        return hits[-1].strip().strip("`").strip(), True
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return (lines[-1] if lines else ""), False


def norm(s: str) -> str:
    s = s.lower().replace("`", "").replace("*", "")
    s = re.sub(r"[\s_]+", " ", s)
    return s.strip(" .;:!\"'")


def run_names(text: str) -> list[str]:
    return [f"cfg-{int(m)}" for m in RUN_RE.findall(text)]


def numbers(text: str) -> list[float]:
    # drop run names first so "cfg-123" isn't read as -123
    t = RUN_RE.sub(" ", text)
    out = []
    for m in NUM_RE.findall(t):
        try:
            out.append(float(m.replace(",", ".") if m.count(",") == 1 and "." not in m and len(m.split(",")[1]) != 3
                             else m.replace(",", "")))
        except ValueError:
            pass
    return out


def _word_in(word: str, text: str) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(norm(word)) + r"(?![\w-])", norm(text)) is not None


def _result(score: float, detail: str, threshold: float = 1.0) -> dict:
    return {"score": round(float(score), 4), "correct": bool(score >= threshold - 1e-9), "detail": detail}


def grade_exact(ans: str, accept: list[str], contains: bool = True) -> dict:
    names = set(run_names(ans))
    for a in accept:
        if RUN_RE.fullmatch(a.strip()):
            if run_names(a)[0] in names:
                return _result(1, f"run {a} found")
            continue
        if norm(ans) == norm(a) or (contains and _word_in(a, ans)):
            return _result(1, f"matched {a!r}")
    return _result(0, f"none of {accept} in {ans!r}")


def grade_choice(ans: str, options: list[str], gold: str) -> dict:
    present = [o for o in options if (run_names(o) and run_names(o)[0] in run_names(ans)) or
               (not run_names(o) and _word_in(o, ans))]
    if present == [gold] or (gold in present and len(present) == 1):
        return _result(1, f"chose {gold}")
    return _result(0, f"mentioned {present}, gold {gold}")


def grade_numeric(ans: str, value: float, abs_tol: float = 0.0, rel_tol: float = 0.0) -> dict:
    nums = numbers(ans)
    if not nums:
        return _result(0, "no number")
    tol = max(abs_tol, rel_tol * abs(value)) + 1e-9
    # accept the first number, or a percent variant of a fraction (and vice versa)
    x = nums[0]
    for cand in (x, x / 100, x * 100):
        if abs(cand - value) <= tol:
            return _result(1, f"{x} ~ {value}")
    return _result(0, f"{x} vs {value} (tol {tol:.3g})")


def _items(ans: str, kind: str) -> set:
    if kind == "run":
        return set(run_names(ans))
    if kind == "number":
        return {float(x) for x in numbers(ans)}
    return {norm(w) for w in re.split(r"[,;\n]| and ", ans) if norm(w)}


def grade_set(ans: str, gold: list, kind: str = "run", mode: str = "f1", threshold: float = 1.0) -> dict:
    g = {float(x) for x in gold} if kind == "number" else ({norm(x) for x in gold} if kind == "word" else set(gold))
    got = _items(ans, kind)
    if kind == "word":   # tolerate extra words: an item counts if a gold word occurs in it
        got = {x for x in g if any(_word_in(x, it) for it in got)} | {it for it in got if not any(_word_in(x, it) for x in g)}
    tp = len(g & got)
    if mode == "any":
        return _result(1 if tp else 0, f"{tp} of {len(got)} answered items in gold")
    if not g:
        return _result(1 if not got else 0, "empty gold")
    p = tp / len(got) if got else 0.0
    r = tp / len(g)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return _result(f1, f"P={p:.2f} R={r:.2f} F1={f1:.2f}", threshold)


def grade_keywords(ans: str, groups: list[list[str]]) -> dict:
    a = norm(ans)
    hit = [any(norm(alt) in a for alt in grp) for grp in groups]
    return _result(sum(hit) / len(groups), f"groups hit {hit}")


def names_in(text: str, vocab: list[str]) -> set[str]:
    """Find whole run names, preferring the longest match when names overlap."""
    t = text.lower().replace("`", " ").replace("*", " ")
    matches = []
    for v in set(vocab):
        for m in re.finditer(r"(?<![\w-])" + re.escape(v.lower()) + r"(?![\w-])", t):
            matches.append((m.start(), m.end(), v))
    selected = []
    for start, end, v in sorted(matches, key=lambda x: (-(x[1] - x[0]), x[0])):
        if not any(start < prev_end and prev_start < end for prev_start, prev_end, _ in selected):
            selected.append((start, end, v))
    return {v for _, _, v in selected}


def grade_names(ans: str, gold: list[str], vocab: list[str], mode: str = "f1", threshold: float = 1.0,
                require: list[list[str]] | None = None, aliases: dict[str, str] | None = None) -> dict:
    if require:   # extra keyword groups (e.g. ["preempt"]) that must also appear; scales the score
        base = grade_names(ans, gold, vocab, mode, threshold, aliases=aliases)
        kw = grade_keywords(ans, require)
        return _result(base["score"] * kw["score"], f"{base['detail']}; {kw['detail']}", threshold)
    g = set(gold)
    got = names_in(ans, sorted(set(vocab) | g))
    if aliases:
        mentioned = {a for a in aliases if re.search(r"(?<![\w-])" + re.escape(a.lower()) + r"(?![\w-])", ans.lower())}
        got.update(aliases[a] for a in mentioned)
    tp = len(g & got)
    if mode == "any":
        return _result(1 if tp else 0, f"{tp} of {len(got)} named runs in gold")
    if not g:
        return _result(1 if not got else 0, "empty gold")
    p = tp / len(got) if got else 0.0
    r = tp / len(g)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return _result(f1, f"P={p:.2f} R={r:.2f} F1={f1:.2f}", threshold)


def grade(ans: str, grader: dict) -> dict:
    g = dict(grader)
    t = g.pop("type")
    g.pop("judge", None)
    fn = {"exact": grade_exact, "choice": grade_choice, "numeric": grade_numeric,
          "set": grade_set, "keywords": grade_keywords, "names": grade_names}[t]
    return fn(ans, **g)


JUDGE_PROMPT = """You grade answers to a question about ML experiments. Reply with exactly one word: CORRECT or WRONG.
Question: {q}
Gold answer: {gold}
Candidate answer: {ans}
Is the candidate answer equivalent to the gold answer (numbers within rounding, same runs / items)?"""


def llm_judge(question: str, gold: str, ans: str, model: str = "haiku", timeout: int = 120) -> dict:
    """Fallback judge through Claude Code with no tools. Costs a call: only used with --judge."""
    prompt = JUDGE_PROMPT.format(q=question, gold=gold, ans=ans)
    try:
        out = subprocess.run(["claude", "-p", prompt, "--model", model, "--output-format", "json", "--tools", "",
                              "--strict-mcp-config", "--no-session-persistence"],
                             capture_output=True, text=True, timeout=timeout)
        res = json.loads(out.stdout).get("result", "")
    except Exception as e:  # noqa: BLE001
        return {"score": 0.0, "correct": False, "detail": f"judge error {e}"}
    ok = res.strip().upper().startswith("CORRECT")
    return {"score": 1.0 if ok else 0.0, "correct": ok, "detail": f"judge: {res.strip()[:40]}"}
