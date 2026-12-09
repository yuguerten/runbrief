"""Generate an isolated Runbrief stress dataset and run public MCP tool checks."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import resource
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runbrief_dev lives at the repo root
from runbrief_dev.zoo import AXES, SCALES, ZooSpec, build, random_spec, write_mirror
from runbrief_dev.zoo.check import (
    DBView, check, digest_db, mlflow_pipeline, plan, run_plan,
)
from runbrief_dev.zoo.spec import MULTI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="directory for the mirror and optional MLflow store")
    parser.add_argument("--sink", choices=("mirror", "mlflow"), default="mirror")
    parser.add_argument("--scale", choices=SCALES, default="small")
    parser.add_argument("--runs", type=int, help="override runs per experiment")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random", action="store_true", help="compose axes using the seed")
    parser.add_argument("--axis", action="append", default=[], metavar="NAME=OPTION[+OPTION]")
    parser.add_argument("--list-axes", action="store_true")
    parser.add_argument("--no-check", action="store_true", help="measure generation and digest only")
    parser.add_argument("--strict", action="store_true", help="exit 1 for any reported violation")
    args = parser.parse_args()
    if args.list_axes:
        for name, options in AXES.items():
            print(name, "+".join(options))
        return 0
    if args.out is None:
        parser.error("--out is required")
    if args.runs is not None and args.runs < 1:
        parser.error("--runs must be positive")
    scale = SCALES[args.scale]
    if args.runs is not None:
        scale = replace(scale, runs_per_experiment=args.runs)
    spec = random_spec(args.seed, scale) if args.random else ZooSpec(seed=args.seed, scale=scale)
    overrides = {}
    for value in args.axis:
        name, sep, options = value.partition("=")
        vals = tuple(options.split("+"))
        if not sep or name not in AXES or any(o not in AXES[name] for o in vals):
            parser.error(f"unknown axis or option: {value!r} (see --list-axes)")
        if name not in MULTI and len(vals) != 1:
            parser.error(f"{name} accepts only one option")
        overrides[name] = vals if name in MULTI else vals[0]
    spec = replace(spec, **overrides)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("mlflow.db", "mirror.duckdb", "artifacts")):
        parser.error(f"{out} already contains a zoo store. Choose a new directory.")
    print(spec.label(), flush=True)
    start = perf_counter()
    zoo = build(spec)
    generated = perf_counter()
    if args.sink == "mlflow":
        ids, db = mlflow_pipeline(zoo, out)
        print(f"MLflow → sync → digest: {perf_counter() - generated:.2f} s")
    else:
        db = out / "mirror.duckdb"
        ids = write_mirror(zoo, db)
        mirrored = perf_counter()
        digest_db(db)
        print(f"mirror: {mirrored - generated:.2f} s, digest: {perf_counter() - mirrored:.2f} s")
    print(f"{len(zoo.live_runs())} live runs, {zoo.n_points():,} points generated "
          f"(including deleted runs) in {generated - start:.2f} s")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"process peak RSS: {peak / (1024 if sys.platform != 'darwin' else 1024**2):.1f} MiB")
    if args.no_check:
        return 0

    view = DBView.load(db)
    calls = plan(zoo, view, ids=ids)
    violations = check(zoo, db, run_plan(calls, db), view, ids=ids)
    print(f"{len(calls)} calls, {len(violations)} violations: {dict(Counter(v.inv for v in violations))}")
    for inv in sorted({v.inv for v in violations}):
        print(next(v for v in violations if v.inv == inv))
    return int(args.strict and bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
