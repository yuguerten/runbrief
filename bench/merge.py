"""Merge per-harness result files (written by parallel processes) into one tag file.

    uv run python -m bench.merge leaderboard      # bench/results/leaderboard__*.jsonl -> leaderboard.jsonl

Idempotent: the target is rebuilt from the parts each time; within a cell key the last record wins.
"""
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def merge(tag: str) -> int:
    parts = sorted(RESULTS.glob(f"{tag}__*.jsonl"))
    recs = {}
    for p in parts:
        for ln in p.read_text().splitlines():
            if ln.strip():
                d = json.loads(ln)
                recs[d["key"]] = ln
    out = RESULTS / f"{tag}.jsonl"
    tmp = out.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(recs.values()) + "\n")
    tmp.replace(out)
    print(f"{len(recs)} cells from {len(parts)} files -> {out}")
    return len(recs)


if __name__ == "__main__":
    merge(sys.argv[1] if len(sys.argv) > 1 else "leaderboard")
