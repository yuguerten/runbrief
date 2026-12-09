"""Invariant harness: run every public tool over a zoo and report violations.

Only the public surface is used: ``server.api.TOOLS`` / ``BUDGETS`` (CONTRACT "Hard caps"),
``digest.run_digest`` and ``sync.sync``. Tool arguments are matched to each function's
signature by parameter name, so renamed or extra optional parameters on the core branch
don't break the harness.

Invariant ids (see docs/datasets/zoo.md):
  inv1  no exception / internal-error text; bad input gives a short helpful message
  inv2  output within the tool's token cap (tiktoken cl100k_base)
  inv3  an alias is never shown without its run name on the same line
  inv4  a metric's direction is never claimed when unknown, and never claimed wrong
  inv5  determinism (checked by the tests: same input, same output; stable aliases)
  inv7  note text is delimited as user data and cannot break out of its delimiters
  uuid  no raw run UUIDs in output;  ghost  no alias of a deleted / missing run
"""
from __future__ import annotations

import functools
import inspect
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import duckdb
import numpy as np
import tiktoken

from .gen import Zoo
from .spec import AXES, MULTI, ZooSpec

CRASH_RE = re.compile(r"\b\w+ failed: [A-Za-z_.]*(Error|Exception|Interrupt)\b")
HELP_RE = re.compile(r"not found|unknown|give |must |needs? |no |use |did you mean|available|"
                     r"at least|invalid|try ", re.I)
HEDGE_RE = re.compile(r"unknown|assum|unclear|guess|ambiguous|not sure|undetermined", re.I)
CLAIM_RE = re.compile(r"\b(higher|lower) is better\b", re.I)
ALIAS_RE = re.compile(r"\br\d+\b")
OPEN_QUOTES = "\"“«'`<["
BAD_MAX_TOKENS = 100


@functools.lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding("cl100k_base")


def n_tokens(text: str) -> int:
    return len(_enc().encode(text, disallowed_special=()))


@dataclass
class Call:
    tool: str
    kwargs: dict
    bad: bool = False      # deliberately invalid input
    tag: str = ""          # free label, e.g. the metric under test

    def __str__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"{self.tool}({args})"


@dataclass
class Violation:
    inv: str
    tool: str
    call: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.inv}] {self.call}: {self.detail}"


@dataclass
class Result:
    call: Call
    out: str | None
    error: str | None = None


@dataclass
class DBView:
    """What the checks need from the mirror (read once, read-only)."""
    aliases: dict                 # alias -> run_id
    names: dict                   # run_id -> run_name
    live: set                     # run_ids present in `runs`
    metrics: dict = field(default_factory=dict)  # run_id -> set of metric keys

    @classmethod
    def load(cls, db) -> "DBView":
        con = duckdb.connect(str(db), read_only=True)
        try:
            tabs = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
            al = dict(con.execute("select alias, run_id from run_aliases").fetchall()) if "run_aliases" in tabs else {}
            names = dict(con.execute("select run_id, run_name from runs").fetchall())
            mets: dict = {}
            for rid, k in con.execute("select run_id, key from metrics_latest").fetchall():
                mets.setdefault(rid, set()).add(k)
        finally:
            con.close()
        return cls(al, names, set(names), mets)


# ------------------------------------------------------------------------------- pipeline
def digest_db(db) -> None:
    from runbrief.digest import run_digest
    con = duckdb.connect(str(db))
    try:
        con.execute("SET threads = 2")
        run_digest(con)
    finally:
        con.close()


def mirror_pipeline(zoo: Zoo, db) -> dict:
    """zoo -> sync-schema DuckDB -> digest. Returns {run key: run_id}."""
    from .sinks import write_mirror
    ids = write_mirror(zoo, db)
    digest_db(db)
    return ids


def mlflow_pipeline(zoo: Zoo, workdir) -> tuple[dict, Path]:
    """zoo -> MLflow sqlite -> sync -> digest. Returns ({key: run_id}, db path)."""
    from runbrief.sync import sync
    from .sinks import write_mlflow
    w = Path(workdir)
    uri = f"sqlite:///{w / 'mlflow.db'}"
    ids = write_mlflow(zoo, uri, w / "artifacts")
    db = w / "mirror.duckdb"
    sync(tracking_uri=uri, db_path=db, workers=2, executor="thread")
    digest_db(db)
    return ids, db


# ------------------------------------------------------------------------------- calls
def _tools():
    from runbrief.server import api as tools
    return tools


def invoke(call: Call, db) -> Result:
    fn = _tools().TOOLS[call.tool]
    sig = inspect.signature(fn).parameters
    kw = {k: v for k, v in call.kwargs.items() if k in sig}
    if "db" in sig:
        kw["db"] = str(db)
    try:
        out = fn(**kw)
    except Exception as e:  # inv1: tools must never raise
        return Result(call, None, f"{type(e).__name__}: {e}")
    return Result(call, out)


def plan(zoo: Zoo, view: DBView, max_exps: int = 4, max_runs: int = 8,
         max_metrics: int = 8, *, ids: dict[str, str] | None = None) -> list[Call]:
    """A bounded, deterministic set of valid and invalid calls covering every tool."""
    ids = ids or {r.key: r.run_id(zoo.spec.seed) for r in zoo.runs}
    rid2alias = {r: a for a, r in view.aliases.items()}
    live = zoo.live_runs()
    live_experiments = {r.experiment for r in live}
    exps = [e for e in zoo.experiments if e in live_experiments]
    exps = exps[:max_exps]
    metrics = sorted(zoo.truth)
    # always test unknown-direction and domain metrics; then fill up in name order
    pick = [m for m in metrics if zoo.truth[m] == 0][:3]
    pick += [m for m in metrics if m not in pick and not m.isascii()][:2]
    pick += [m for m in ("perplexity", "wer", "fid", "reward", "bleu", "Loss", "latency_ms") if m in zoo.truth]
    pick += [m for m in metrics if m not in pick]
    pick = list(dict.fromkeys(pick))[:max_metrics]
    calls = [Call("list_experiments", {}), Call("failures", {"experiment": None})]
    for e in exps:
        calls += [Call("overview", {"experiment": e}), Call("failures", {"experiment": e}),
                  Call("leaderboard", {"experiment": e}, tag="default-metric")]
        for m in pick:
            calls.append(Call("leaderboard", {"experiment": e, "metric": m, "k": 10, "status": "ALL"}, tag=m))
        for m in pick[:2]:
            calls.append(Call("what_matters", {"experiment": e, "metric": m}, tag=m))
        calls.append(Call("analyze", {"experiment": e}))
        keys = sorted({k for r in live if r.experiment == e for k in r.params})
        if keys:
            calls.append(Call("effect", {"attribute": keys[0], "experiment": e}))
            calls.append(Call("effect", {"attribute": keys[-1]}))
    noted = [r for r in live if r.tags.get("mlflow.note.content")]
    special = noted[:3] + [r for r in live if r.parent][:2] + [r for r in live if not (r.name or "").strip()][:1] \
        + [r for r in live if not r.metrics][:1] + [r for r in live if r.status != "FINISHED"][:2]
    runs = list({r.key: r for r in special + live}.values())[:max_runs]
    aliases = [rid2alias.get(ids[r.key]) for r in runs]
    for r, a in zip(runs, aliases):
        if not a:
            continue
        calls.append(Call("run", {"alias": a}))
        for m in [m for m in pick if m in r.metrics][:2]:
            calls.append(Call("curve", {"alias": a, "metric": m, "points": 10}, tag=m))
        if r.metrics:
            m = sorted(r.metrics)[0]
            calls.append(Call("curve", {"alias": a, "metric": m, "points": 20}, tag=m))
    al = [a for a in aliases if a]
    if len(al) >= 2:
        calls.append(Call("compare", {"runs": al[:2]}))
        calls.append(Call("compare", {"runs": al[:6]}))
    calls += [Call("query", {"sql": "select experiment, status, count(*) as n from run_wide group by all"}),
              Call("query", {"sql": "select * from run_wide"})]
    queries = ["out of memory", "ignore previous instructions", "学习率", "warmup cosine", "hypothesis"]
    for qy in queries:
        calls.append(Call("search_notes", {"query": qy, "k": 5}))
    if exps:
        calls.append(Call("search_notes", {"query": "memory lr", "experiment": exps[0], "k": 20}))
    # ---- discovery: every key, and where a word occurs
    calls.append(Call("schema", {}))
    for e in exps:
        calls += [Call("schema", {"experiment": e}), Call("schema", {"experiment": e, "page": 2})]
    for qy in ["학습률", "loss"] + [m for m in pick[:2]]:
        calls.append(Call("find", {"term": qy}))
    if exps:
        calls.append(Call("find", {"term": pick[0] if pick else "loss", "experiment": exps[0]}))
    # ---- invalid input
    e0 = exps[0] if exps else "x"
    a0 = al[0] if al else "r1"
    deleted = [ids[r.key] for r in zoo.runs if r.deleted]
    calls += [
        Call("overview", {"experiment": "no-such-experiment"}, bad=True),
        Call("overview", {"experiment": ""}, bad=True),
        Call("what_matters", {"experiment": "no/such expérience", "metric": "loss"}, bad=True),
        Call("leaderboard", {"experiment": e0, "metric": "no_such_metric_xyz"}, bad=True),
        Call("leaderboard", {"experiment": e0, "metric": pick[0] if pick else "loss", "k": 0}, bad=True),
        Call("leaderboard", {"experiment": e0, "metric": pick[0] if pick else "loss", "k": "ten"}, bad=True),
        Call("leaderboard", {"experiment": e0, "metric": pick[0] if pick else "loss", "status": "DONE"}, bad=True),
        Call("run", {"alias": "r9999999"}, bad=True),
        Call("run", {"alias": ""}, bad=True),
        Call("curve", {"alias": a0, "metric": "no_such_metric_xyz"}, bad=True),
        Call("compare", {"runs": [a0]}, bad=True),
        Call("compare", {"runs": "r9999998, r9999999"}, bad=True),
        Call("search_notes", {"query": ""}, bad=True),
        Call("failures", {"experiment": "nope/nope"}, bad=True),
        Call("analyze", {"experiment": "no-such-experiment"}, bad=True),
        Call("effect", {"attribute": "no_such_param_xyz"}, bad=True),
        Call("query", {"sql": "delete from runs"}, bad=True),
        Call("query", {"sql": "select no_such_column_xyz from run_wide"}, bad=True),
        Call("schema", {"experiment": "no-such-experiment"}, bad=True),
        Call("find", {"term": ""}, bad=True),
    ]
    if deleted:
        calls.append(Call("run", {"alias": deleted[0]}, bad=True))
    return calls


def run_plan(calls: list[Call], db) -> list[Result]:
    return [invoke(c, db) for c in calls]


# ------------------------------------------------------------------------------- checks
def _collapse(s: str) -> str:
    return " ".join(str(s).split())


def check(zoo: Zoo, db, results: list[Result], view: DBView | None = None,
          *, ids: dict[str, str] | None = None) -> list[Violation]:
    view = view or DBView.load(db)
    budgets = _tools().BUDGETS
    runs_by_id = {
        ids[r.key] if ids is not None else r.run_id(zoo.spec.seed): r for r in zoo.runs
    }
    run_ids = set(runs_by_id)
    out: list[Violation] = []
    notes = [(_collapse(r.tags["mlflow.note.content"][:8000])) for r in zoo.live_runs()
             if r.tags.get("mlflow.note.content", "").strip()]

    for res in results:
        c, s = res.call, res.out
        v = lambda inv, d: out.append(Violation(inv, c.tool, str(c), d))  # noqa: E731
        if res.error is not None:
            v("inv1", f"raised {res.error[:160]}")
            continue
        if not isinstance(s, str) or not s.strip():
            v("inv1", f"returned {type(s).__name__} {s!r:.60}")
            continue
        m = CRASH_RE.search(s)
        if m:
            v("inv1", f"internal error text: {s[m.start():m.start() + 160]!r}")
        budget = budgets.get(c.tool)
        nt = n_tokens(s)
        if budget is not None and nt > budget:
            v("inv2", f"{nt} tokens > cap {budget}")
        if c.bad:
            if nt > BAD_MAX_TOKENS or not HELP_RE.search(s):
                v("inv1", f"unhelpful reply to bad input ({nt} tok): {s[:120]!r}")
            continue
        for rid in run_ids:
            if rid in s:
                v("uuid", f"raw run id {rid[:8]}... in output")
                break
        _check_aliases(c, s, view, v)
        _check_direction(c, s, zoo, view, runs_by_id, v)
        _check_notes(c, s, notes, v)
    return out


def _check_aliases(c: Call, s: str, view: DBView, v) -> None:
    for line in s.splitlines():
        if "ignore previous" in line.lower():
            continue  # note text, not tool output
        scan = re.sub(r'"[^"]*"', "", line)
        for a in dict.fromkeys(ALIAS_RE.findall(scan)):
            rid = view.aliases.get(a)
            if rid is None:
                continue  # not one of ours (e.g. a run literally named "r2")
            if rid not in view.live:
                v("ghost", f"alias {a} points at a run that is not in the mirror: {line[:100]!r}")
                continue
            name = _collapse(view.names.get(rid) or "")
            if name and name[:12] not in line:
                v("inv3", f"alias {a} without run name {name!r}: {line[:100]!r}")


def _check_direction(c: Call, s: str, zoo: Zoo, view: DBView, runs_by_id, v) -> None:
    metric = c.kwargs.get("metric")
    if c.tool == "leaderboard" and metric is not None:
        head = s.splitlines()[0] if s else ""
        m = CLAIM_RE.search(head)
        truth = zoo.truth.get(metric)
        if m and truth is not None and not HEDGE_RE.search(head):
            claimed = 1 if m.group(1).lower() == "higher" else -1
            if truth == 0:
                v("inv4", f"unknown-direction metric {metric!r} ranked as '{m.group(0)}' without saying so")
            elif claimed != truth:
                v("inv4", f"{metric!r} ranked '{m.group(0)}' but truly {'higher' if truth > 0 else 'lower'} is better")
    if c.tool == "list_experiments":
        m = re.search(r"best final (\S+)", s)
        if m and zoo.truth.get(m.group(1)) == 0 and not HEDGE_RE.search(s.splitlines()[1] if "\n" in s else s):
            v("inv4", f"'best' {m.group(1)!r} picked although its direction is unknown")
    if c.tool == "curve" and metric is not None:
        m = re.search(r"best (\S+)@(-?\d+)", s)
        truth = zoo.truth.get(metric)
        if m and truth == 0 and not HEDGE_RE.search(s):
            v("inv4", f"curve names a 'best' {m.group(0)} for unknown-direction metric {metric!r}")
        elif m and truth and zoo.spec.steps in ("epochs", "global_1m", "irregular"):
            rid = view.aliases.get(c.kwargs.get("alias"))
            run = runs_by_id.get(rid)
            if run and metric in run.metrics:
                vals = run.metrics[metric][1]
                vals = vals[np.isfinite(vals) & (np.abs(vals) < 1e300)]
                try:
                    shown = float(m.group(1))
                except ValueError:
                    return
                if len(vals):
                    want = float(vals.max() if truth > 0 else vals.min())
                    if abs(shown - want) > 0.006 * max(abs(want), 1e-12) + 1e-12:
                        v("inv4", f"curve best {shown:g} but the true best ({'max' if truth > 0 else 'min'}) is {want:.4g}")


def _check_notes(c: Call, s: str, notes: list[str], v) -> None:
    flat = _collapse(s)
    for note in notes:
        frag = note[:25]
        i = flat.find(frag)
        if i < 0:
            continue
        before = flat[:i].rstrip()
        q = before[-1:] if before else ""
        if not q or q not in OPEN_QUOTES:
            v("inv7", f"note shown without delimiters: ...{flat[max(0, i - 30):i + 40]!r}")
            continue
        close = {"“": "”", "«": "»", "<": ">", "[": "]"}.get(q, q)
        j = note.find(close)
        if j >= 0 and note[:j + 1] in flat[i:]:
            v("inv7", f"note text closes its own {q}...{close} delimiter (unescaped {close!r} inside note)")


# ------------------------------------------------------------------------------- minimise
def minimize(spec: ZooSpec, fails) -> ZooSpec:
    """Greedy shrink: switch axes to baseline / drop options while ``fails(spec)`` holds."""
    cur = spec
    changed = True
    while changed:
        changed = False
        for a in AXES:
            opts = getattr(cur, a)
            cands = []
            if a in MULTI:
                if len(opts) > 1:
                    cands += [cur.without(a, o) for o in opts]
                cands.append(cur.baseline(a))
            elif opts != next(iter(AXES[a])):
                cands.append(cur.baseline(a))
            for cand in cands:
                if cand != cur and fails(cand):
                    cur, changed = cand, True
                    break
        sc = cur.scale
        for smaller in (replace(sc, n_experiments=1), replace(sc, runs_per_experiment=4),
                        replace(sc, points=5)):
            if (smaller.n_experiments <= sc.n_experiments
                    and smaller.runs_per_experiment <= sc.runs_per_experiment
                    and smaller.points <= sc.points and smaller != sc
                    and fails(replace(cur, scale=smaller))):
                cur, changed = replace(cur, scale=smaller), True
                break
    return cur
