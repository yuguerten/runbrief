"""Per category x arm summary of a v2 benchmark run (bench/questions_v2.py questions).

    uv run python -m bench.report_v2 --tag v2-pilot                  # bench/results/v2-pilot.jsonl
    uv run python -m bench.report_v2 bench/results/a.jsonl bench/results/b.jsonl

For each category x arm x agent: accuracy over graded cells (questions x reps) with a Wilson 95% CI, where
harness / provider errors (`harness_error`: 0 tokens, unreachable server, rate limit, "database is locked", ...)
are excluded and counted separately; median active time (provider stalls > 30 s excluded), median tokens,
median tool calls. The last record of a cell wins (re-runs append).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
sys.path.insert(0, str(ROOT))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def load(paths: list[Path]) -> list[dict]:
    last = {}
    for p in paths:
        for ln in Path(p).read_text().splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            if d.get("qid") == "probe":
                continue
            last[(str(p), d["key"])] = d
    return list(last.values())


def is_harness_error(d: dict) -> bool:
    if "harness_error" in d:
        return bool(d["harness_error"])
    from bench.run import harness_error      # older records
    return harness_error(d)


def _med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(xs) if xs else None


def summarise(recs: list[dict]) -> list[dict]:
    cells = defaultdict(list)
    for d in recs:
        for cat in (d.get("category") or "?", "ALL"):
            cells[(cat, d.get("arm"), d.get("agent"))].append(d)
    rows = []
    for (cat, arm, agent), ds in sorted(cells.items(), key=lambda kv: (kv[0][0] == "ALL", kv[0])):
        ok = [d for d in ds if not is_harness_error(d)]
        k = sum(bool((d.get("grade") or {}).get("correct")) for d in ok)
        lo, hi = wilson(k, len(ok))
        rows.append({"category": cat, "arm": arm, "agent": agent, "n": len(ok), "correct": k,
                     "acc": k / len(ok) if ok else float("nan"), "ci_lo": lo, "ci_hi": hi,
                     "reps": len({d.get("rep") for d in ds}),
                     "active_s": _med([d.get("active_s") for d in ok]),
                     "tokens": _med([(d.get("tokens") or {}).get("total") for d in ok]),
                     "tool_calls": _med([d.get("tool_calls") for d in ok]),
                     "stalls": sum(int(d.get("stalls") or 0) for d in ds),
                     "harness_errors": len(ds) - len(ok)})
    return rows


def fmt(rows: list[dict]) -> str:
    head = "| cat | arm | agent | n | acc | 95% CI | reps | med active s | med tokens | med calls | stalls | harness err |"
    out = [head, "|" + "---|" * 12]
    f = lambda x, p=0: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}f}"  # noqa: E731
    for r in rows:
        out.append(f"| {r['category']} | {r['arm']} | {r['agent']} | {r['n']} | {f(r['acc'], 2)} | "
                   f"{f(r['ci_lo'], 2)}-{f(r['ci_hi'], 2)} | {r['reps']} | {f(r['active_s'], 1)} | {f(r['tokens'])} | "
                   f"{f(r['tool_calls'], 1)} | {r['stalls']} | {r['harness_errors']} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--tag", action="append", default=[], help="bench/results/<tag>.jsonl (repeatable)")
    a = ap.parse_args(argv)
    paths = list(a.paths) + [RESULTS / f"{t}.jsonl" for t in a.tag]
    if not paths:
        ap.error("give result files or --tag")
    print(fmt(summarise(load(paths))))


if __name__ == "__main__":
    main()
