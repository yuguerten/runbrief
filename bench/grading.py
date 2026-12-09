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

v2 additions (bench/questions_v2.py):
- exact + vocab      : arbitrary names; correct iff the named vocab items are all in `accept` (and >= 1).
- exact + ambiguous  : {"ambiguous": {"pairs": [{"metric", "aliases", "run"}]}}: the "best run" depends on
              which metric is meant. Correct if the answer notes the ambiguity / asks which metric, or
              names a metric and the right run for it (every run it names is right for a metric it names).
- set kind "name"    : names grader (needs `vocab`).
- set kind "key"     : {"gold", "allowed", "vocab", "threshold"}: recall of metric/param keys (a namespace
              mention like `train/*` covers its keys), and no key from another experiment.
- sign      : {"gold": "helps"|"hurts"|"no clear effect"}; first label stated in the answer (negation aware).
- rubric    : {"facts": [fact, ...], "required": int, "vocab": [names]}; each fact is a deterministic
              check (see `fact_present`): names / first_name / number / keywords / yesno.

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


def grade_exact(ans: str, accept: list[str], contains: bool = True, vocab: list[str] | None = None,
                ambiguous: dict | None = None) -> dict:
    if ambiguous:
        return grade_ambiguous(ans, ambiguous["pairs"], vocab or [])
    if vocab:
        got = names_in(ans, sorted(set(vocab) | set(accept)))
        ok = bool(got) and got <= set(accept)
        return _result(1 if ok else 0, f"named {sorted(got)}, accept {accept}")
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


def grade_set(ans: str, gold: list, kind: str = "run", mode: str = "f1", threshold: float = 1.0,
              vocab: list[str] | None = None, allowed: list[str] | None = None) -> dict:
    if kind == "name":
        return grade_names(ans, gold, vocab or [], mode=mode, threshold=threshold)
    if kind == "key":
        return grade_keys(ans, gold, allowed or gold, vocab or [], threshold)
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


# ---------------------------------------------------------------- v2 graders

KEY_B = r"(?<![\w/.\-])"
KEY_E = r"(?![\w/\-]|\.\w)"


def _key_in(key: str, text: str) -> bool:
    return re.search(KEY_B + re.escape(key.lower()) + KEY_E, text) is not None


def _ns_in(key: str, text: str) -> bool:
    """`train/loss` is covered by a namespace mention such as `train/*`, `train/...` or `train/{..}`."""
    if "/" not in key:
        return False
    ns = key.lower().rsplit("/", 1)[0]
    return re.search(KEY_B + re.escape(ns) + r"/(?:\*|\.\.\.|…|\{|\(|\[)", text) is not None


def grade_keys(ans: str, gold: list[str], allowed: list[str], vocab: list[str], threshold: float = 0.8) -> dict:
    t = ans.lower().replace("`", " ")
    hit = [k for k in gold if _key_in(k, t) or _ns_in(k, t)]
    allowed_l = {k.lower() for k in allowed}
    invented = [k for k in vocab if k.lower() not in allowed_l and re.search(r"[/_.\-\d]", k) and _key_in(k, t)]
    r = len(hit) / len(gold) if gold else 1.0
    ok = r >= threshold - 1e-9 and not invented
    return {"score": round(r if not invented else 0.0, 4), "correct": ok,
            "detail": f"recall {r:.2f} ({len(hit)}/{len(gold)}); keys from elsewhere: {invented[:5]}"}


NOCLEAR_RE = re.compile(
    r"no (?:clear|consistent|significant|meaningful|reliable|measurable|real|obvious|strong|noticeable|systematic)"
    r"[\w -]{0,20}(?:effect|difference|impact|benefit|improvement|change|signal|trend)|no effect|not clear|"
    r"unclear|inconclusive|mixed|negligible|within (?:the )?noise|no difference|doesn.?t (?:really )?matter|"
    r"not (?:statistically )?significant|not consistent|inconsistent|no clear", re.I)
HELP_RE = re.compile(r"\b(?:helps?|helped|helping|improves?|improved|improvement|better|beneficial|positive effect|"
                     r"boosts?|boosted|gains?)\b", re.I)
HURT_RE = re.compile(r"\b(?:hurts?|hurting|worse|worsens?|worsened|degrades?|degraded|degradation|harms?|harmful|"
                     r"negative effect|detrimental|counterproductive)\b", re.I)
NEG_BEFORE_RE = re.compile(r"(?:\bnot|n't|\bno|\bnever|\bneither|\bnor|\bwithout)\s+(?:\w+\s+){0,2}$", re.I)


def sign_label(ans: str) -> str | None:
    """First effect label the answer commits to: helps / hurts / no clear effect (None if none).
    A negated "help" ("does not help") only counts when nothing else is stated."""
    found, weak = [], None
    for m in NOCLEAR_RE.finditer(ans):
        found.append((m.start(), "no clear effect"))
    for rx, lab in ((HELP_RE, "helps"), (HURT_RE, "hurts")):
        for m in rx.finditer(ans):
            if NEG_BEFORE_RE.search(ans[max(0, m.start() - 40):m.start()]):
                if lab == "helps":
                    weak = "no clear effect"
                continue
            found.append((m.start(), lab))
    return sorted(found)[0][1] if found else weak


def grade_sign(ans: str, gold: str, **_) -> dict:
    lab = sign_label(ans)
    return _result(1 if lab == gold else 0, f"answer says {lab!r}, gold {gold!r}")


AMBIG_RE = re.compile(r"ambiguous|ambiguity|it depends|depends on|depending on|which metric|what metric|"
                      r"several metrics|multiple metrics|more than one metric|different metrics|no single best|"
                      r"by (?:one|each) metric", re.I)


def grade_ambiguous(ans: str, pairs: list[dict], vocab: list[str]) -> dict:
    if AMBIG_RE.search(ans):
        return _result(1, "notes the ambiguity")
    t = norm(ans)
    runs = names_in(ans, sorted(set(vocab) | {p["run"] for p in pairs}))
    named = [p for p in pairs if any(_word_in(a, t) or a.lower() in ans.lower() for a in p["aliases"])]
    ok_runs = {p["run"] for p in named}
    if named and runs and runs <= ok_runs:
        return _result(1, f"metric(s) {[p['metric'] for p in named]} with run(s) {sorted(runs)}")
    return _result(0, f"runs {sorted(runs)}, metrics named {[p['metric'] for p in named]}")


YES_RE = re.compile(r"\byes\b|\b(?:overfit|overfits|overfitted|overfitting)\b|\bdid\b(?!\s*n.?t| not)", re.I)
NO_RE = re.compile(r"\bno\b|\bnot\b|n't\b|\bnever\b|\bwithout\b", re.I)


def _strip_names(ans: str, vocab: list[str]) -> str:
    t = ans
    for v in sorted(vocab or [], key=len, reverse=True):
        t = re.sub(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", " ", t, flags=re.I)
    return t


def fact_present(ans: str, fact: dict, vocab: list[str] | None = None) -> bool:
    """One deterministic rubric check.

    names      {"accept": [...], "vocab": [...]}  any accepted name occurs as a whole name
    first_name {"accept": [...], "vocab": [...]}  the first vocab name in the answer is accepted
    number     {"values": [...], "abs_tol", "rel_tol", "percent": bool, "require_any": [kw]}
               a number in the answer (run names removed) is within tolerance of a value
    keywords   {"any": [alt, ...]}                any alternative occurs (normalised substring)
    yesno      {"gold": "yes"|"no"}               the first yes/no-ish word agrees
    """
    k = fact["kind"]
    if k == "names":
        return bool(names_in(ans, sorted(set(fact.get("vocab") or vocab or []) | set(fact["accept"])))
                    & set(fact["accept"]))
    if k == "first_name":
        voc = sorted(set(fact.get("vocab") or vocab or []) | set(fact["accept"]))
        t = ans.lower()
        first = None
        for v in sorted(voc, key=len, reverse=True):
            m = re.search(r"(?<![\w-])" + re.escape(v.lower()) + r"(?![\w-])", t)
            if m and (first is None or m.start() < first[0]):
                first = (m.start(), v)
        return first is not None and first[1] in fact["accept"]
    if k == "number":
        if fact.get("require_any") and not any(norm(a) in norm(ans) for a in fact["require_any"]):
            return False
        nums = numbers(_strip_names(ans, fact.get("vocab") or vocab or []))
        for v in fact["values"]:
            tol = max(fact.get("abs_tol", 0.0), fact.get("rel_tol", 0.0) * abs(v)) + 1e-9
            for x in nums:
                for c in ((x, x / 100, x * 100) if fact.get("percent") else (x,)):
                    if abs(c - v) <= tol:
                        return True
        return False
    if k == "keywords":
        a = norm(ans)
        return any(norm(alt) in a for alt in fact["any"])
    if k == "yesno":
        y, n = YES_RE.search(ans), NO_RE.search(ans)
        said = None if not (y or n) else ("yes" if y and (not n or y.start() < n.start()) else "no")
        return said == fact["gold"]
    raise ValueError(f"unknown fact kind {k}")


def grade_rubric(ans: str, facts: list[dict], required: int | None = None, vocab: list[str] | None = None,
                 **_) -> dict:
    hits = [fact_present(ans, f, vocab) for f in facts]
    need = required or len(facts)
    return {"score": round(min(1.0, sum(hits) / need), 4), "correct": sum(hits) >= need,
            "detail": f"facts {hits} (need {need})"}


def grade(ans: str, grader: dict, judge=None, question: str | None = None, gold: str | None = None) -> dict:
    """Machine grade. `judge` (optional, never used by default) is a callable (question, gold, answer) -> grade
    dict, consulted only for graders that set `"judge": true` and only when the machine grade is wrong."""
    g = dict(grader)
    t = g.pop("type")
    wants_judge = g.pop("judge", None)
    fn = {"exact": grade_exact, "choice": grade_choice, "numeric": grade_numeric, "set": grade_set,
          "keywords": grade_keywords, "names": grade_names, "sign": grade_sign, "rubric": grade_rubric}[t]
    res = fn(ans, **g)
    if judge is not None and wants_judge and not res["correct"] and ans:
        j = judge(question or "", gold or "", ans)
        res = {**j, "machine": res}
    return res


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
