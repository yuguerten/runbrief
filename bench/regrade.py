"""Re-grade recorded answers with the current question file (graders are deterministic).

    uv run python -m bench.regrade generic_baseline          # bench/results/generic_baseline*.jsonl

Use after fixing a grader: prompts must be unchanged (checked against the recorded gold), only the
grader may differ. Each record's dataset picks the question file (run.dataset_paths). A changed
grade keeps the previous one under `grade_before_regrade`. Timeouts / empty answers are left as is.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import grading, questions as Q, run as RUN  # noqa: E402


def regrade_file(path: Path) -> int:
    qcache, out, changed = {}, [], 0
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        ds = d.get("dataset", RUN.DEFAULT_DATASET)
        if ds not in qcache:
            qcache[ds] = {q.id: q for q in Q.load(RUN.dataset_paths(ds)["qfile"])}
        q = qcache[ds].get(d.get("qid"))
        if q and d.get("answer") and not d.get("timeout"):
            g = grading.grade(d["answer"], q.grader)
            if g["correct"] != (d.get("grade") or {}).get("correct"):
                d["grade_before_regrade"] = d.get("grade")
                changed += 1
            d["grade"] = g
        out.append(json.dumps(d, default=str))
    path.write_text("\n".join(out) + "\n")
    return changed


if __name__ == "__main__":
    tag = sys.argv[1]
    for p in sorted((ROOT / "bench" / "results").glob(f"{tag}*.jsonl")):
        print(p.name, regrade_file(p), "changed")
