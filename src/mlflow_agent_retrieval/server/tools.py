"""Query + formatting logic behind the MCP tools.

Every public function returns short plain text (never JSON), uses run aliases instead of
UUIDs, prints numbers to 3 significant figures and is hard-capped at a token budget
(tiktoken cl100k_base). They read DuckDB read-only and can be called directly for tests and
benchmarks; pass ``db=`` to point at another DuckDB file.
"""
from __future__ import annotations

import difflib
import functools
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Protocol

import duckdb
import numpy as np
import pandas as pd
import tiktoken

from mlflow_agent_retrieval import config
from mlflow_agent_retrieval.digest.cards import ident as _ident, quote_text
from mlflow_agent_retrieval.digest.groups import REPEAT_PARAM
from mlflow_agent_retrieval.digest.metrics import fmt_metric_list, infer_metrics, name_direction, parse_name

# Kept for backward compatibility: metric parameters now default to None = the experiment's primary metric
# (experiment_metrics, written by the digest), never to a hard-coded name.
PRIMARY = None
BUDGETS = {
    "list_experiments": 400,
    "overview": 250,
    "leaderboard": 600,
    "what_matters": 200,
    "compare": 350,
    "run": 250,
    "curve": 120,
    "failures": 300,
    "search_notes": 300,
}
STATUSES = ("FINISHED", "FAILED", "KILLED", "RUNNING")
MAX_NOISE_RUNS = 1500  # pairwise noise estimate is O(n^2): sample above this
MAX_K = 50
MAX_POINTS = 20
MAX_COMPARE = 6

_UUID_RE = re.compile(r"\b[0-9a-f]{32}\b|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)


class ToolError(Exception):
    """A user-facing error: its message is returned as the tool output."""


# --------------------------------------------------------------------------- tokens / format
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


def lower_is_better(metric: str) -> bool:
    """Name-only fallback; tools use Ctx.direction(experiment, metric)."""
    return name_direction(metric)[0] < 0


DIR_TEXT = {1: "higher is better", -1: "lower is better", 0: "direction unknown"}


def did_you_mean(word: str, options, n: int = 3) -> list[str]:
    opts = list(dict.fromkeys(str(o) for o in options))
    low = {o.lower(): o for o in opts}
    hits = difflib.get_close_matches(word.lower(), list(low), n=n, cutoff=0.5)
    subs = [o for lo, o in low.items() if word.lower() in lo and low[lo] not in hits]
    return ([low[h] for h in hits] + subs)[:n]


# --------------------------------------------------------------------------- DB context
class Ctx:
    """One read-only connection plus cached lookups for a single tool call."""

    def __init__(self, con: duckdb.DuckDBPyConnection):
        self.con = con
        self.tables = {r[0] for r in con.execute(
            "select table_name from information_schema.tables").fetchall()}
        if "runs" not in self.tables:
            raise ToolError("The DuckDB mirror has no 'runs' table yet. Run sync first: "
                            "uv run python -m mlflow_agent_retrieval.sync")

    def has(self, t: str) -> bool:
        return t in self.tables

    def df(self, sql: str, params=None) -> pd.DataFrame:
        return self.con.execute(sql, params or []).df()

    @functools.cached_property
    def runs(self) -> pd.DataFrame:
        return self.df("select run_id, experiment_id, experiment_name, run_name, status, "
                       "parent_run_id, note, error_type, error_message from runs").set_index("run_id")

    @functools.cached_property
    def aliases(self) -> dict[str, str]:
        if not self.has("run_aliases"):
            return {}
        live = set(self.runs.index)  # aliases of runs deleted in MLflow stay reserved, never shown
        return {r: a for r, a in self.con.execute("select run_id, alias from run_aliases").fetchall() if r in live}

    @functools.cached_property
    def retired(self) -> set[str]:
        """Aliases whose run was deleted in MLflow (numbering stays stable, the alias is not reused)."""
        if not self.has("run_aliases"):
            return set()
        return {a.lower() for r, a in self.con.execute("select run_id, alias from run_aliases").fetchall()
                if r not in self.runs.index}

    @functools.cached_property
    def by_alias(self) -> dict[str, str]:
        return {a.lower(): r for r, a in self.aliases.items()}

    def alias(self, run_id) -> str:
        """Bare alias (internal use: always print `ident`)."""
        if run_id is None or (isinstance(run_id, float) and math.isnan(run_id)):
            return "-"
        a = self.aliases.get(run_id)
        if a:
            return a
        if run_id in self.runs.index:  # digest not run yet: fall back to run name
            return str(self.runs.at[run_id, "run_name"])
        return "<unknown run>"

    def ident(self, run_id, max_name: int = 40) -> str:
        """The run identity printed everywhere: `run_name [r12]`. Before the digest: the run name."""
        if run_id is None or (isinstance(run_id, float) and math.isnan(run_id)):
            return "-"
        a = self.aliases.get(run_id)
        name = self.runs.at[run_id, "run_name"] if run_id in self.runs.index else None
        if a:
            return _ident(a, name, max_name)
        if run_id in self.runs.index:
            return " ".join(str(name).split()) if isinstance(name, str) and name.strip() else "<unnamed run>"
        return "<unknown run>"

    def sanitize(self, text: str) -> str:
        """Run ids in free text become identities; any other UUID-like string is masked."""
        def rep(m):
            key = m.group(0).lower().replace("-", "")
            return self.ident(key) if key in self.runs.index else "<run>"
        return _UUID_RE.sub(rep, text)

    # ---- hierarchy ---------------------------------------------------------------------
    @functools.cached_property
    def groups(self) -> pd.DataFrame:
        """run_id -> kind (sweep/trial/repeats/repeat/segment), group_run_id, n_children, detail."""
        if not self.has("run_groups"):
            return pd.DataFrame(columns=["kind", "group_run_id", "n_children", "detail"])
        return self.df("select * from run_groups").set_index("run_id")

    def candidates(self, exp, status=None):
        runs = self.exp_runs(exp, status)
        excluded = self.groups.index[self.groups["kind"].isin(["sweep", "repeat", "segment"])]
        return runs.loc[~runs.index.isin(excluded)]

    def role(self, rid) -> str:
        g = self.groups
        return str(g.at[rid, "kind"]) if rid in g.index else "run"

    def competes(self, rid) -> bool:
        return self.role(rid) in ("run", "trial", "repeats")

    def children(self, rid) -> list[str]:
        g = self.groups
        return list(g.index[(g["group_run_id"] == rid) & g["kind"].isin(["trial", "repeat"])])

    # ---- metric semantics ----------------------------------------------------------------
    def semantics(self, exp: str) -> pd.DataFrame:
        """metric -> direction (up/down/unknown), role, reason for one experiment."""
        cache = self.__dict__.setdefault("_sem", {})
        if exp in cache:
            return cache[exp]
        eid = self.runs.loc[self.runs["experiment_name"] == exp, "experiment_id"]
        eid = str(eid.iloc[0]) if len(eid) else None
        df = None
        if self.has("experiment_metrics") and eid is not None:
            df = self.df("select metric, direction, role, reason from experiment_metrics where experiment_id = ?",
                         [eid]).set_index("metric")
        if df is None or df.empty:  # digest not run yet: infer on the fly from metric names
            keys = {}
            if self.has("metrics_latest"):
                for r, k in self.con.execute(
                        "select run_id, key from metrics_latest where run_id in (select unnest(?))",
                        [list(self.exp_runs(exp).index)]).fetchall():
                    keys.setdefault(r, set()).add(k)
            tags = dict(self.con.execute("select key, value from experiment_tags where experiment_id = ?",
                                        [eid]).fetchall()) if self.has("experiment_tags") else {}
            em = infer_metrics(keys, tags=tags)
            df = pd.DataFrame([(m, i.direction_word, i.role, i.reason) for m, i in em.infos.items()],
                              columns=["metric", "direction", "role", "reason"]).set_index("metric")
        cache[exp] = df
        return df

    def primary(self, exp: str) -> str | None:
        sem = self.semantics(exp)
        p = sem.index[sem["role"] == "primary"]
        return str(p[0]) if len(p) else None

    def direction(self, exp: str | None, metric: str) -> int:
        if exp is not None:
            sem = self.semantics(exp)
            if metric in sem.index:
                return {"up": 1, "down": -1}.get(str(sem.at[metric, "direction"]), 0)
        return name_direction(metric)[0]

    def dir_text(self, exp: str, metric: str) -> str:
        """'lower is better', 'direction unknown', or a hedged text when only the curves suggest it."""
        d = self.direction(exp, metric)
        sem = self.semantics(exp)
        if d and metric in sem.index and str(sem.at[metric, "reason"]).startswith("inferred"):
            return f"{DIR_TEXT[d]}, assumed from curve trends; confirm with tag runbrief.direction.{metric}"
        return DIR_TEXT[d]

    def metric_for(self, exp: str, name) -> str:
        """Resolve a metric argument; None means the experiment's primary metric."""
        if name is not None and str(name).strip():
            return self.metric(name, exp)
        p = self.primary(exp)
        if p:
            return p
        sem = self.semantics(exp)
        cands = sem.index[sem["reason"].str.contains("no single primary", na=False)].tolist()
        quality = sem.index[sem["direction"] != "unknown"].tolist()
        if cands:
            raise ToolError(f"{exp} has no single primary metric; evals: {fmt_metric_list(cands, 8)}. "
                            "Pass metric=... (or set experiment tag runbrief.primary_metric).")
        if quality:
            raise ToolError(f"No primary metric could be inferred for {exp}. Pass metric=... "
                            f"(metrics with a known direction: {fmt_metric_list(quality, 8)}).")
        names = sem.index.tolist()
        if not names:
            raise ToolError(f"No metrics logged in {exp} (its runs have params and tags only). "
                            f"Try overview('{exp}') or failures('{exp}').")
        raise ToolError(f"No metric of {exp} has a known direction. Pass metric=... "
                        f"(logged in {exp}: {fmt_metric_list(names, 8)}); set experiment tag "
                        "runbrief.primary_metric / runbrief.direction to make it permanent.")

    def partition(self, exp: str) -> tuple[str, int] | None:
        """(tag, n_values) when the digest found runs on different data (series_id, dataset ...)."""
        if not self.has("experiment_partitions"):
            return None
        eid = self.runs.loc[self.runs["experiment_name"] == exp, "experiment_id"]
        if not len(eid):
            return None
        row = self.con.execute("select tag, n_values from experiment_partitions where experiment_id = ?",
                               [str(eid.iloc[0])]).fetchone()
        return (row[0], int(row[1])) if row else None

    def key_metrics(self, exp: str, n: int = 3) -> list[str]:
        """Primary first, then other quality metrics: validation, test, other, train."""
        sem = self.semantics(exp)
        rank = {"primary": 0, "validation": 1, "test": 2, "other": 3, "train": 4}
        q = sem[(sem["direction"] != "unknown") & sem["role"].isin(list(rank))]
        prim = self.primary(exp)
        base = parse_name(prim).base if prim else None
        # the primary's held-out twin (val_accuracy -> test_accuracy) comes right after it
        twin = {m for m in q.index if base and m != prim and q.at[m, "role"] == "test"
                and parse_name(m).base == base}
        order = sorted(q.index, key=lambda m: (rank[q.at[m, "role"]] if m not in twin else 0.5, len(m), m))
        return order[:n]

    # ---- resolution -----------------------------------------------------------------
    @functools.cached_property
    def experiments(self) -> list[str]:
        return sorted(self.runs["experiment_name"].dropna().unique())

    @functools.cached_property
    def raw_exp_names(self) -> dict[str, str]:
        """experiment_id -> MLflow name (several experiments can share one)."""
        if self.has("experiments"):
            return dict(self.con.execute("select experiment_id, name from experiments").fetchall())
        return {}

    @functools.cached_property
    def unreadable(self) -> str:
        """One line about what sync could not read from MLflow, or ''."""
        if not self.has("sync_issues"):
            return ""
        n = dict(self.con.execute("select kind, count(*) from sync_issues group by kind").fetchall())
        parts = [f"{n[k]} {w}" for k, w in (("run", "runs"), ("experiment", "experiments"),
                                             ("history", "runs without metric history")) if n.get(k)]
        return ("Unreadable in MLflow, skipped at sync: " + ", ".join(parts) + ".") if parts else ""

    def experiment(self, name) -> str:
        if name is None or not str(name).strip():
            raise ToolError("Give an experiment name. Use list_experiments() to see them.")
        s = str(name).strip()
        exps = self.experiments
        for e in exps:
            if e == s or e.lower() == s.lower() or e.split("/")[-1].lower() == s.lower():
                return e
        ids = self.runs.drop_duplicates("experiment_id").set_index("experiment_id")["experiment_name"]
        if s in ids.index:
            return ids[s]
        short = re.fullmatch(r"\[?(\w{4,})\]?", s)  # a short id, as shown in `name [id]`
        pre = [i for i in ids.index if short and str(i).startswith(short[1])]
        if len(pre) == 1:
            return ids[pre[0]]
        # MLflow file stores allow duplicate names; the mirror shows them as `name [short id]`.
        raw = self.raw_exp_names
        same = sorted(ids[i] for i in ids.index
                      if raw.get(i, "").lower() == s.lower() or raw.get(i, "").split("/")[-1].lower() == s.lower())
        if len(same) > 1:
            raise ToolError(f"Experiment name '{s}' is shared by {len(same)} experiments: "
                            + ", ".join(same) + ". Pass one of these names exactly.")
        sug = did_you_mean(s, exps + [e.split("/")[-1] for e in exps])
        msg = f"Experiment '{s}' not found."
        if sug:
            msg += " Did you mean: " + ", ".join(sug) + "?"
        return_msg = msg + " Use list_experiments() to see all."
        raise ToolError(return_msg)

    def run_id(self, ref) -> str:
        s = str(ref or "").strip().strip("'\"")
        if not s:
            raise ToolError("Give a run alias like r12. Use leaderboard(experiment) to find aliases.")
        low = s.lower()
        labeled = re.fullmatch(r"(r\d+) \(.*\)", low) or re.fullmatch(r".*\[(r\d+)\]", low)
        if labeled and labeled[1] in self.by_alias:
            return self.by_alias[labeled[1]]
        if low in self.by_alias:
            return self.by_alias[low]
        if low.isdigit() and f"r{low}" in self.by_alias:
            return self.by_alias[f"r{low}"]
        gone = labeled[1] if labeled else (f"r{low}" if low.isdigit() else low)
        if gone in self.retired:
            raise ToolError(f"Run {gone} was deleted in MLflow and is no longer in the mirror. "
                            "Use leaderboard(experiment) to find current runs.")
        key = low.replace("-", "")
        if key in self.runs.index:
            return key
        if s in self.runs.index:
            return s
        if len(key) >= 6 and re.fullmatch(r"[0-9a-f]+", key):
            pre = [r for r in self.runs.index if r.startswith(key)]
            if len(pre) == 1:
                return pre[0]
        named = self.runs.index[self.runs["run_name"].str.lower() == low].tolist()
        if len(named) == 1:
            return named[0]
        if len(named) > 1:
            opts = "; ".join(f"{self.ident(r)} in {self.runs.at[r, 'experiment_name']}" for r in named[:5])
            more = f" (+{len(named) - 5} more)" if len(named) > 5 else ""
            raise ToolError(f"Run name '{s}' is ambiguous, {len(named)} runs share it: {opts}{more}. "
                            "Use the alias (e.g. r12).")
        shown = s if len(s) <= 12 else s[:8] + "..."
        sug = [self.ident(self.by_alias[a.lower()]) for a in did_you_mean(low, list(self.aliases.values()))]
        msg = f"Run '{shown}' not found."
        if sug:
            msg += " Did you mean: " + ", ".join(sug) + "?"
        raise ToolError(msg + " Aliases look like r12; use leaderboard(experiment) to find them.")

    @functools.cached_property
    def metric_names(self) -> list[str]:
        names = set()
        if self.has("run_features"):
            names |= {r[0] for r in self.con.execute("select distinct metric from run_features").fetchall()}
        if self.has("metrics_latest"):
            names |= {r[0] for r in self.con.execute("select distinct key from metrics_latest").fetchall()}
        return sorted(names)

    def metric(self, name, exp=None) -> str:
        s = str(name).strip()
        names = self.semantics(exp).index.tolist() if exp is not None else self.metric_names
        if s in names:
            return s
        for m in names:
            if m.lower() == s.lower() or m.lower() == s.lower().replace("train/", ""):
                return m
        if not names:
            raise ToolError(f"No metrics logged in {exp}." if exp is not None
                            else "No metrics in the mirror yet. Run sync first.")
        sug = did_you_mean(s, names)
        msg = f"Metric '{s}' not found."
        if sug:
            msg += " Did you mean: " + ", ".join(sug) + "?"
        where = f" in {exp}" if exp is not None else ""
        raise ToolError(msg + f" Logged{where}: " + ", ".join(names[:12]) + ("..." if len(names) > 12 else ""))

    # ---- data ------------------------------------------------------------------------
    def features(self, metric: str, run_ids=None) -> pd.DataFrame:
        """run_id -> final, best, best_step, n_steps (from run_features, else metric_history)."""
        flt, params = "", [metric]
        if run_ids is not None:
            flt, params = " and run_id in (select unnest(?))", [metric, list(run_ids)]
        cols = ["final", "best", "best_step", "n_steps"]
        df = pd.DataFrame(columns=cols)
        if self.has("run_features"):
            df = self.df(f"select run_id, final, best, best_step, n_steps from run_features "
                         f"where metric = ?{flt}", params).drop_duplicates("run_id").set_index("run_id")
        if df.empty and self.has("metric_history"):
            agg = "min" if lower_is_better(metric) else "max"
            argf = "arg_min" if agg == "min" else "arg_max"
            df = self.df(
                f"select run_id, arg_max(value, step) as final, "
                f"{agg}(value) filter (where isfinite(value)) as best, "
                f"{argf}(step, value) filter (where isfinite(value)) as best_step, "
                f"count(*) as n_steps from metric_history where key = ?{flt} group by run_id",
                params).set_index("run_id")
        return df

    def params(self, run_ids) -> pd.DataFrame:
        if not len(run_ids):
            return pd.DataFrame()
        p = self.df("select run_id, key, value from params where run_id in (select unnest(?))",
                    [list(run_ids)])
        if p.empty:
            return pd.DataFrame(index=list(run_ids))
        return p.pivot_table(index="run_id", columns="key", values="value", aggfunc="first")

    def tag_reasons(self, run_id) -> list[tuple[str, str | None]]:
        if not self.has("run_tags_derived"):
            return []
        has_reason = "reason" in {r[0] for r in self.con.execute(
            "select column_name from information_schema.columns where table_name='run_tags_derived'").fetchall()}
        col = "reason" if has_reason else "null"
        return self.con.execute(f"select tag, {col} from run_tags_derived where run_id = ? order by tag",
                                [run_id]).fetchall()

    def tags(self, run_ids) -> dict[str, list[str]]:
        if not self.has("run_tags_derived") or not len(run_ids):
            return {}
        out: dict[str, list[str]] = {}
        for r, t in self.con.execute("select run_id, tag from run_tags_derived where run_id in "
                                     "(select unnest(?)) order by tag", [list(run_ids)]).fetchall():
            out.setdefault(r, []).append(t)
        return out

    def exp_runs(self, exp: str, status: str | None = None) -> pd.DataFrame:
        r = self.runs[self.runs["experiment_name"] == exp]
        if status:
            r = r[r["status"] == status]
        return r

    def benign(self, run_ids) -> dict[str, str]:
        """Stopped runs that are not failures: run_id -> pruned | preempted | resumed."""
        if not self.has("run_tags_derived") or not len(run_ids):
            return {}
        return dict(self.con.execute(
            "select run_id, any_value(tag) from run_tags_derived where tag in ('pruned', 'preempted', 'resumed') "
            "and run_id in (select unnest(?)) group by run_id", [list(run_ids)]).fetchall())

    def failures(self, run_ids) -> pd.DataFrame:
        """run_id -> failure_class, evidence. Unclassified FAILED/KILLED/RUNNING runs included."""
        runs = self.runs.loc[[r for r in run_ids if r in self.runs.index]]
        rows = {}
        if self.has("run_failures"):
            f = self.df("select run_id, failure_class, evidence from run_failures "
                        "where run_id in (select unnest(?))", [list(runs.index)])
            for _, x in f.iterrows():
                rows[x.run_id] = (x.failure_class or "unclassified", x.evidence)
        benign = self.benign(runs.index) if self.has("run_failures") else {}
        for rid, x in runs.iterrows():
            if rid in benign:
                continue  # the digest decided: pruned / preempted / resumed, not a failure
            if self.has("run_failures") and x.status != "RUNNING":
                continue  # the digest classified every failure; the rest are healthy
            if rid not in rows and x.status in ("FAILED", "KILLED", "RUNNING"):
                et = x.error_type if isinstance(x.error_type, str) and x.error_type else x.status
                cls = et.lower()
                if x.status == "RUNNING":
                    cls = "running_no_end_time"
                rows[rid] = (cls, x.error_message)
        return pd.DataFrame.from_dict(rows, orient="index", columns=["failure_class", "evidence"])


def typed(col: pd.Series) -> pd.Series:
    """Numeric series if every non-null value parses as a number, else strings."""
    num = pd.to_numeric(col, errors="coerce")
    if col.notna().sum() and num[col.notna()].notna().all():
        return num.astype(float)
    return col.astype("string")


def varying(p: pd.DataFrame) -> list[str]:
    return [c for c in p.columns if p[c].nunique(dropna=False) > 1]


_NONE_VALUES = {"none", "nan", "", "null"}


def top_varying(p: pd.DataFrame, n: int) -> tuple[list[str], int]:
    """At most n varying params, those set for the most runs first (mixed model families leave many
    params unset). Returns (columns, number left out)."""
    var = varying(p)
    var.sort(key=lambda c: (-int(p[c].notna().sum()), -p[c].nunique(), c))
    return var[:n], max(0, len(var) - n)


def readable(p: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop params that are None everywhere or hold object reprs / long blobs (autolog logs estimator
    reprs and dozens of None-valued params). Returns (table, number of hidden columns)."""
    keep = []
    for c in p.columns:
        v = p[c].dropna().astype(str)
        if v.str.strip().str.lower().isin(_NONE_VALUES).all():
            continue
        if (v.str.len() > 40).any() or v.str.contains(r"\w\(.*=", regex=True).any():
            continue
        keep.append(c)
    return p[keep], len(p.columns) - len(keep)


def _connect(db) -> duckdb.DuckDBPyConnection:
    path = Path(db) if db else config.duckdb_path()
    if not path.exists():
        raise ToolError(f"No DuckDB mirror at {path}. Run sync and digest first.")
    last = None
    for _ in range(10):
        try:
            return duckdb.connect(str(path), read_only=True)
        except duckdb.Error as e:  # writer holds the lock
            last = e
            time.sleep(0.3)
    raise ToolError(f"Database is busy (sync or digest is writing). Retry in a moment. ({last})")


def _call(name: str, fn, db, *args) -> str:
    budget = BUDGETS[name]
    try:
        con = _connect(db)
    except ToolError as e:
        return cap(_UUID_RE.sub("<run>", str(e)), budget)
    try:
        ctx = Ctx(con)
        try:
            out = fn(ctx, *args)
        except ToolError as e:
            out = str(e)
        except Exception as e:  # never crash the agent's tool call
            out = f"{name} failed: {type(e).__name__}: {str(e)[:200]}. Check the arguments."
        return cap(ctx.sanitize(out), budget)
    except ToolError as e:
        return cap(_UUID_RE.sub("<run>", str(e)), budget)
    finally:
        con.close()


# --------------------------------------------------------------------------- noise
def _config_matrix(p: pd.DataFrame) -> pd.DataFrame:
    """Varying params scaled to [0, 1] (log10 for wide positive ranges); categoricals one-hot-ish."""
    enc = []
    for c in varying(p):
        v = typed(p[c])
        if pd.api.types.is_numeric_dtype(v):
            x = v.astype(float)
            if (x > 0).all() and x.max() / x.min() > 20:
                x = np.log10(x)
            rng = x.max() - x.min()
            enc.append(((x - x.min()) / rng if rng else x * 0).fillna(0.5).rename(c))
        else:
            enc.append(pd.Series(pd.factorize(v)[0] * 10.0, index=v.index, name=c))
    return pd.concat(enc, axis=1) if enc else pd.DataFrame(index=p.index)


def noise_level(ctx: Ctx, exp: str, metric: str, n_pairs: int = 10) -> tuple[float | None, str]:
    """Estimate the one-seed noise (sigma) of the final metric in an experiment.

    LCBench has one seed per config. Exact duplicate configs give true seed noise; otherwise
    the n_pairs most similar config pairs give sigma = median|delta| / 0.954, an upper bound
    (it also contains the small config difference). The median residual std of the last 10
    curve steps is reported as a lower bound.
    """
    fin = ctx.candidates(exp, "FINISHED")
    if fin.empty:
        return None, "no finished runs"
    y = ctx.features(metric, fin.index)["final"].astype(float)
    y = y[np.isfinite(y)]
    est, src = None, ""
    if len(y) >= 4:
        y = y.sort_index()
        if len(y) > MAX_NOISE_RUNS:
            y = y.sample(MAX_NOISE_RUNS, random_state=0)
        params = ctx.params(y.index).reindex(y.index)
        X = _config_matrix(params.loc[:, [not REPEAT_PARAM.search(k) for k in params.columns]])
        if X.shape[1]:
            arr, yv = X.to_numpy(), y.to_numpy()
            norm = np.einsum("ij,ij->i", arr, arr)
            D = np.maximum(0, norm[:, None] + norm[None, :] - 2 * (arr @ arr.T))
            iu = np.triu_indices(len(yv), 1)
            d, dy = D[iu], np.abs(yv[iu[0]] - yv[iu[1]])
            exact = d < 1e-12
            if exact.sum() >= 3:
                est, src = float(np.median(dy[exact]) / 0.954), f"{int(exact.sum())} duplicate-config pairs"
            else:
                o = np.argsort(d)[:n_pairs]
                est = float(np.median(dy[o]) / 0.954)
                src = f"upper bound from the {len(o)} most similar configs"
    tail = None
    if ctx.has("metric_history"):
        h = ctx.df("select run_id, step, value from (select run_id, step, value, row_number() over "
                   "(partition by run_id order by step desc) rn from metric_history where key = ? "
                   "and run_id in (select unnest(?))) where rn <= 10", [metric, list(fin.index)])
        sds = []
        for _, g in h.groupby("run_id"):
            g = g[np.isfinite(g["value"]) & (g["value"].abs() < 1e300)]
            if len(g) >= 5 and g["step"].nunique() > 1:
                coef = np.polyfit(g["step"], g["value"], 1)
                sds.append(float(np.std(g["value"] - np.polyval(coef, g["step"]), ddof=2)))
        tail = float(np.median(sds)) if sds else None
    if est is None:
        return tail, (f"curve-tail jitter of finished runs, a lower bound" if tail is not None
                      else "not enough data")
    if tail is not None:
        src += f"; curve-tail jitter {fmt(tail)} is a lower bound"
    return est, src


# --------------------------------------------------------------------------- tools
def _list_experiments(ctx: Ctx) -> str:
    exps = ctx.experiments
    if not exps:
        return "No experiments in the mirror yet. Run sync."
    fail = ctx.failures(ctx.runs.index)
    rows = []
    for exp, runs in ctx.runs.groupby("experiment_name", sort=True):
        metric = ctx.primary(exp)
        direction = ctx.direction(exp, metric) if metric else 0
        best = "-"
        if direction:
            f = ctx.features(metric, ctx.candidates(exp, "FINISHED").index)["final"].astype(float)
            f = f[np.isfinite(f) & (f.abs() < 1e300)]
            if len(f):
                rid = f.idxmin() if direction < 0 else f.idxmax()
                best = f"{metric} {fmt(f[rid])} {ctx.ident(rid)}"
        rows.append([exp, str(len(runs)), best, str(int(fail.index.isin(runs.index).sum()))])
    lines = table(["experiment", "runs", "best final primary", "failures"], rows)
    head = [f"{len(exps)} experiments ({len(ctx.runs)} runs). Next: overview(experiment)."]
    if ctx.unreadable:
        head.append(ctx.unreadable)
    return fit_rows(head + lines[:1], lines[1:], [], BUDGETS["list_experiments"],
                    lambda s, h: f"(+{h} more experiments cut at token cap)")


def _param_ranges(p: pd.DataFrame, cols: list[str]) -> str:
    parts = []
    for c in cols:
        v = typed(p[c]).dropna()
        part = f" [set in {len(v)}/{len(p)}]" if len(v) < len(p) else ""
        if pd.api.types.is_numeric_dtype(v):
            parts.append(f"{c} {fmt_param(v.min())}–{fmt_param(v.max())}{part}")
            continue
        else:
            vals = v.value_counts().index.tolist()
            parts.append(f"{c} {{{','.join(fmt_param(x)[:16] for x in vals[:4])}{',...' if len(vals) > 4 else ''}}}{part}")
    return ", ".join(parts)


def _overview(ctx: Ctx, experiment) -> str:
    exp = ctx.experiment(experiment)
    er = ctx.exp_runs(exp)
    counts = er["status"].value_counts()
    st = ", ".join(f"{s} {int(counts[s])}" for s in STATUSES if s in counts)
    st += "".join(f", {s} {int(n)}" for s, n in counts.items() if s not in STATUSES)
    p, hidden = readable(ctx.params(ctx.candidates(exp).index))
    allvar = varying(p) if len(p) else []
    var, _ = top_varying(p, len(allvar)) if len(p) else ([], 0)
    const = [c for c in p.columns if c not in allvar]
    lines = [f"{exp}: {len(er)} runs ({st})"]
    fin = ctx.candidates(exp, "FINISHED")
    metric = ctx.primary(exp)
    direction = ctx.direction(exp, metric) if metric else 0
    if direction and len(fin):
        f = ctx.features(metric, fin.index)["final"].astype(float)
        f = f[np.isfinite(f)]
        if len(f):
            rid = f.idxmin() if direction < 0 else f.idxmax()
            lines.append(f"best final {metric}: {fmt(f[rid])} ({ctx.ident(rid)}), "
                         f"median {fmt(f.median())}")
    has_mem = ctx.has("experiment_memory")
    shown = 4 if has_mem else 8  # the memory already lists explored ranges
    more = f" (+{len(var) - shown} more)" if len(var) > shown else ""
    lines.append(f"varying params ({len(var)}): {_param_ranges(p, var[:shown]) + more if var else 'none'}")
    if const or hidden:
        lines.append(f"constant params: {len(const)}" + (f", {hidden} None/long params hidden" if hidden else "")
                     + " (see run(alias))")
    lines.append("next: leaderboard, what_matters, failures")
    mem = None
    if ctx.has("experiment_memory"):
        eid = er["experiment_id"].iloc[0] if len(er) else None
        m = ctx.con.execute("select summary from experiment_memory where experiment_id = ?", [eid]).fetchone()
        mem = m[0] if m else None
    if mem:
        lines = [l for l in lines if not l.startswith("best final")]
        room = BUDGETS["overview"] - n_tokens("\n".join(lines)) - 15
        # whole memory lines only: a cut mid-line could split a run identity
        kept = []
        for ln in ctx.sanitize(mem).strip().split("\n"):
            if ln.startswith(f"{exp}: ") and " runs (" in ln:
                continue  # run counts: already the first overview line
            segs = ln.split("; ")
            while segs and n_tokens("\n".join(kept + ["; ".join(segs)])) > max(room, 20):
                segs.pop()  # shorten at "; " boundaries (never mid-identity); else skip the line
            if segs:
                kept.append("; ".join(segs) + (" ..." if "; ".join(segs) != ln else ""))
        if kept:
            lines.insert(1, "memory: " + "\n".join(kept))
    return "\n".join(lines)


def _status_filter(status) -> str | None:
    s = str(status or "ALL").strip().upper()
    if s in ("ALL", "ANY", "*", ""):
        return None
    if s not in STATUSES:
        raise ToolError(f"Unknown status '{status}'. Use one of: {', '.join(STATUSES)}, ALL.")
    return s


def _k(k, default=10, hi=MAX_K) -> int:
    try:
        k = int(k)
    except (TypeError, ValueError):
        raise ToolError(f"k must be a whole number, got '{k}'.")
    if k < 1:
        raise ToolError("k must be at least 1.")
    return min(k, hi)


def _group_scope(ctx: Ctx, exp: str, group, st) -> tuple[pd.DataFrame, str]:
    """group: a parent run (alias / name / id) -> its children; or 'tag=value' -> runs with that tag."""
    g = str(group).strip()
    if "=" in g and not g.lower().startswith("r"):
        k_, v_ = (x.strip() for x in g.split("=", 1))
        ids = [r for r, in ctx.con.execute("select run_id from tags where key = ? and value = ?", [k_, v_]).fetchall()]
        er = ctx.exp_runs(exp, st)
        er = er.loc[er.index.isin(ids)]
        if er.empty:
            raise ToolError(f"No runs in {exp} with tag {k_}={v_}.")
        return er, f" with tag {k_}={v_}"
    pid = ctx.run_id(g)
    kids = ctx.children(pid)
    if not kids:
        raise ToolError(f"{ctx.ident(pid)} has no child runs. group= takes a sweep or repeats parent, "
                        "or tag=value.")
    er = ctx.runs.loc[kids]
    if st:
        er = er[er["status"] == st]
    return er, f" under {ctx.ident(pid)}"


def _leaderboard(ctx: Ctx, experiment, metric, k, status, group=None) -> str:
    exp = ctx.experiment(experiment)
    metric = ctx.metric_for(exp, metric)
    st = _status_filter(status)
    k = _k(k)
    scope = ""
    if group is not None and str(group).strip():
        er, scope = _group_scope(ctx, exp, group, st)
    else:
        er = ctx.candidates(exp, st)
    if er.empty:
        return f"No {st or ''} runs in {exp}. Status counts: overview('{exp}')."
    f = ctx.features(metric, er.index)
    f = f.loc[[r for r in er.index if r in f.index]].copy()
    if f.empty:
        return f"No '{metric}' values for {st or 'any'} runs in {exp}."
    direction = ctx.direction(exp, metric)
    f["final"] = f["final"].astype(float)
    f["_key"] = f["final"].where(np.isfinite(f["final"]))
    if direction:
        f = f.sort_values("_key", ascending=direction < 0, na_position="last", kind="stable")
    top = f.head(k)
    p, hidden = readable(ctx.params(top.index).reindex(top.index))
    var, n_more = top_varying(p, 8) if len(top) > 1 else ([], 0)
    tags = ctx.tags(top.index)
    header = ["run", "final", "best"] + var + (["tags"] if tags else [])
    rows = []
    for rid, x in top.iterrows():
        row = [ctx.sanitize(ctx.ident(rid)), fmt_final(x["final"]), fmt(x["best"]) if direction else "-"]
        row += [fmt_param(p.at[rid, c]) for c in var]
        if tags:
            row.append(",".join(tags.get(rid, [])) or "-")
        rows.append(row)
    lines = table(header, rows)
    order = f"top {len(top)}" if direction else f"{len(top)} unranked"
    head = [f"{exp}{scope}: {order} of {len(f)} {st or 'ALL'} runs by final {metric} "
            f"({ctx.dir_text(exp, metric)})"] + lines[:1]
    foot = []
    part = ctx.partition(exp) if not scope else None
    if part:
        head.insert(1, f"WARNING: runs are per {part[0]} ({part[1]} values); {metric} is not comparable across "
                       f"{part[0]}s. Rank within one: leaderboard(..., group='{part[0]}=<value>').")
    if len(f) > len(top):
        foot.append(f"(+{len(f) - len(top)} more runs, use k={min(len(f), MAX_K)})")
    const = len(p.columns) - len(var) - n_more
    if n_more:
        foot.append(f"{n_more} more varying params not shown (set for fewer runs).")
    if const or hidden:
        foot.append(f"{const + hidden} other params identical, None or too long to show; run(alias) shows all.")
    out = fit_rows(head, lines[1:], [], BUDGETS["leaderboard"] - n_tokens("\n".join(foot)),
                   lambda s, h: f"(+{h} more rows cut at token cap, use k={max(s, 1)})")
    if "cut at token cap" in out:
        foot = foot[1:] if len(f) > len(top) else foot
    return "\n".join([out] + foot)


def _effect_numeric(x: pd.Series, y: pd.Series, lib: bool):
    """Return (adj_r2, text) for a numeric param."""
    n = len(x)
    if x.nunique() <= 6:
        groups = x
        edges = None
    else:
        nb = int(min(5, max(2, n // 6)))
        groups, edges = pd.qcut(x, nb, labels=False, retbins=True, duplicates="drop")
    means = y.groupby(groups).mean().sort_index()
    if len(means) < 2:
        return 0.0, ""
    r2 = _adj_r2(y, groups, len(means))
    s = -1 if lib else 1
    g = means * s
    spread = g.max() - g.min()
    good = np.nonzero((g >= g.max() - 0.25 * spread).to_numpy())[0]
    last = len(means) - 1
    keys = list(means.index)

    def upper(i):
        return edges[i + 1] if edges is not None else keys[i]

    def lower(i):
        return edges[i] if edges is not None else keys[i]

    contiguous = len(good) == good[-1] - good[0] + 1
    best_v, worst_v = fmt(means.iloc[int(np.argmax(g))]), fmt(means.iloc[int(np.argmin(g))])
    tail = f" (best {best_v}, worst {worst_v})"
    if not contiguous:
        return r2, "no clear direction" + tail
    if good[0] == 0 and good[-1] < last:
        return r2, f"higher → worse above {fmt_param(upper(good[-1]))}" + tail
    if good[-1] == last and good[0] > 0:
        return r2, f"lower → worse below {fmt_param(lower(good[0]))}" + tail
    if good[0] > 0 and good[-1] < last:
        return r2, f"best in {fmt_param(lower(good[0]))}–{fmt_param(upper(good[-1]))}, worse outside" + tail
    return r2, "flat" + tail


def _adj_r2(y: pd.Series, groups: pd.Series, k: int) -> float:
    n = len(y)
    tot = ((y - y.mean()) ** 2).sum()
    if tot == 0 or n - k <= 0:
        return 0.0
    within = sum(((g - g.mean()) ** 2).sum() for _, g in y.groupby(groups))
    r2 = 1 - within / tot
    return max(0.0, 1 - (1 - r2) * (n - 1) / (n - k))


def _what_matters(ctx: Ctx, experiment, metric) -> str:
    exp = ctx.experiment(experiment)
    metric = ctx.metric_for(exp, metric)
    direction = ctx.direction(exp, metric)
    if not direction:
        return f"{metric}: direction unknown in {exp}. Set runbrief.direction to rank effects."
    fin = ctx.candidates(exp, "FINISHED")
    f = ctx.features(metric, fin.index)["final"].astype(float)
    bad = int((~np.isfinite(f)).sum())
    f = f[np.isfinite(f)]
    if len(f) < 6:
        return f"Only {len(f)} finished runs with finite {metric} in {exp}: too few to rank params."
    p, _ = readable(ctx.params(f.index).reindex(f.index))
    lib = direction < 0
    part = ctx.partition(exp)
    if part:  # runs on different series/datasets: rank within each group (1 = best of its group)
        grp = pd.Series({r: v for r, v in ctx.con.execute(
            "select run_id, value from tags where key = ? and run_id in (select unnest(?))",
            [part[0], list(f.index)]).fetchall()}).reindex(f.index)
        f = (f * direction).groupby(grp).rank(pct=True)
        metric, lib = f"within-{part[0]} rank of {metric} (1 = best)", False
    res = []
    for c in varying(p):
        x = typed(p[c])
        ok = x.notna()
        if ok.sum() < 6:
            continue
        if pd.api.types.is_numeric_dtype(x):
            r2, txt = _effect_numeric(x[ok], f[ok], lib)
        else:
            means = f[ok].groupby(x[ok]).mean().sort_values(ascending=lib)
            r2 = _adj_r2(f[ok], x[ok], len(means))
            txt = f"best {means.index[0]} {fmt(means.iloc[0])} vs {means.index[-1]} {fmt(means.iloc[-1])}"
        res.append((r2, c, txt))
    res.sort(reverse=True)
    sigma, _ = noise_level(ctx, exp, metric)
    head = [f"{exp}: what drives final {metric} ({len(f)} finished runs"
            + (f", {bad} non-finite excluded" if bad else "") + ")"]
    strong = [r for r in res if r[0] >= 0.05]
    weak = [r[1] for r in res if r[0] < 0.05]
    lines = table(["param", "R2", "effect"], [[c, f"{r2:.2f}", t] for r2, c, t in strong])
    foot = []
    if weak:  # strong rows come first: the weak list gets at most 8 names
        foot.append(f"no clear effect (R2<0.05): " + ", ".join(weak[:8])
                    + (f" (+{len(weak) - 8} more)" if len(weak) > 8 else ""))
    foot.append("R2: variance share explained by each param alone."
                + (f" Noise ~{fmt(sigma)}." if sigma else ""))
    if not strong:
        return "\n".join(head + ["No param explains more than 5% of the variance."] + foot)
    return fit_rows(head + lines[:1], lines[1:], foot, BUDGETS["what_matters"],
                    lambda s, h: f"(+{h} more params cut at token cap)")


def _parse_runs(runs) -> list[str]:
    if runs is None:
        return []
    if isinstance(runs, str):
        return [r for r in re.split(r"[,;]\s*|\s+(?=r\d+(?:\s|$))", runs.strip()) if r]
    return [str(ref).strip() for ref in runs if str(ref).strip()]



def _compare(ctx: Ctx, runs) -> str:
    refs = _parse_runs(runs)
    if len(refs) < 2:
        raise ToolError("compare needs at least 2 run aliases, e.g. compare(['r3', 'r7']).")
    note = ""
    if len(refs) > MAX_COMPARE:
        note = f"(only the first {MAX_COMPARE} of {len(refs)} runs compared)"
        refs = refs[:MAX_COMPARE]
    ids = list(dict.fromkeys(ctx.run_id(r) for r in refs))
    if len(ids) < 2:
        raise ToolError("Those aliases point to the same run. Give 2 different runs.")
    al = [ctx.ident(r) for r in ids]
    exps = ctx.runs.loc[ids, "experiment_name"].tolist()
    lines = [f"compare {' vs '.join(al)}" + (f" ({exps[0]})" if len(set(exps)) == 1 else "")]
    if len(set(exps)) > 1:
        lines.append("WARNING: different experiments (datasets); metrics are not comparable: "
                     + ", ".join(f"{a}={e}" for a, e in zip(al, exps)))
    p, _ = readable(ctx.params(ids).reindex(ids))
    var = varying(p)
    if var:
        lines += table(["param"] + al, [[c] + [fmt_param(p.at[r, c]) for r in ids] for c in var])
    lines.append(f"({len(p.columns) - len(var)} params identical)" if var else "all params identical")
    mrows = []
    prim = None
    for m in list(dict.fromkeys(m for exp in exps for m in ctx.key_metrics(exp)))[:3]:
        f = ctx.features(m, ids).reindex(ids)
        if f["final"].isna().all():
            continue
        prim = prim or m
        mrows.append([m] + [fmt_final(f.at[r, "final"]) for r in ids])
        if m == prim:
            mrows.append(["best@step"] + [
                f"{fmt(f.at[r, 'best'])}@{'-' if pd.isna(f.at[r, 'best_step']) else int(f.at[r, 'best_step'])}"
                for r in ids])
            steps = [fmt_param(f.at[r, "n_steps"]) for r in ids]
            if len(set(steps)) > 1:
                mrows.append(["steps"] + steps)
            else:
                lines[0] += f", all {steps[0]} steps"
    sts = ctx.runs.loc[ids, "status"].tolist()
    if len(set(sts)) > 1:
        mrows.append(["status"] + sts)
    else:
        lines[0] += f", all {sts[0]}"
    pre, lines = lines, []
    extra = []
    tags = ctx.tags(ids)
    if tags:
        extra.append("tags: " + "; ".join(f"{ctx.ident(r)} {','.join(tags.get(r, [])) or '-'}" for r in ids))
    fail = ctx.failures(ids)
    if len(fail):
        extra.append("failure: " + "; ".join(f"{ctx.ident(r)} {fail.at[r, 'failure_class']}"
                                            for r in ids if r in fail.index))
    if prim:
        f = ctx.features(prim, ids).reindex(ids)["final"].astype(float)
        fin = f[np.isfinite(f)]
        direction = ctx.direction(exps[0], prim)
        if len(fin) >= 2 and len(set(exps)) == 1 and direction:
            best = fin.idxmin() if direction < 0 else fin.idxmax()
            sigma, src = noise_level(ctx, exps[0], prim)
            parts = []
            for r in fin.index:
                if r == best:
                    continue
                d = abs(fin[best] - fin[r])
                if sigma:
                    verdict = ("inconclusive" if d < 2 * sigma else
                               "likely real" if d >= 3 * sigma else "weak")
                else:
                    verdict = "unknown noise"
                parts.append(f"{ctx.ident(best)} > {ctx.ident(r)} by {fmt(d)}: {verdict}")
            lines.append(f"significance ({prim}): " + "; ".join(parts) + ".")
            lines.append(f"Gaps under 2x estimated noise are inconclusive. "
                         f"Noise ~{fmt(sigma)} ({src}).")
        elif len(fin) < 2:
            lines.append(f"significance: fewer than 2 runs have a finite final {prim}.")
    if note:
        lines.append(note)
    # under the cap, secondary metric rows go before the tags/failure lines (tags last: first to go)
    optional = [i for i, r in enumerate(mrows) if r[0] not in (prim, "best@step", "steps", "status")]
    while True:
        out = "\n".join(pre + table(["final"] + al, mrows) + lines + extra)
        if n_tokens(out) <= BUDGETS["compare"] or not optional:
            return out
        mrows.pop(optional.pop())


def _run(ctx: Ctx, alias) -> str:
    rid = ctx.run_id(alias)
    x = ctx.runs.loc[rid]
    head = f"{ctx.ident(rid)} · {x.experiment_name} · {x.status}"
    role = ctx.role(rid)
    if role != "run":
        group = ctx.groups.at[rid, "group_run_id"]
        children = ctx.children(rid)
        head += f" · {role}"
        if children:
            head += f" ({len(children)} child run{'' if len(children) == 1 else 's'})"
        if isinstance(group, str):
            head += f" · {'continued as' if role == 'segment' else 'parent'} {ctx.ident(group)}"
    elif isinstance(x.parent_run_id, str) and x.parent_run_id:
        head += f" · parent {ctx.ident(x.parent_run_id)}"
    p = ctx.params([rid])
    if len(p):
        items = [(k, v) for k, v in p.iloc[0].dropna().items() if str(v).strip().lower() not in _NONE_VALUES]
        n_none = len(p.columns) - len(items)
        cfg = "config: " + " ".join(f"{k}={fmt_param(v)}" for k, v in items) + \
            (f" (+{n_none} None-valued)" if n_none else "")
    else:
        cfg = "config: (no params)"
    extra = []
    card = None
    if ctx.has("run_cards"):
        c = ctx.con.execute("select card from run_cards where run_id = ?", [rid]).fetchone()
        card = c[0] if c else None
    if isinstance(x.note, str) and x.note.strip():  # full note: cards truncate it
        note = ctx.sanitize(" ".join(x.note.split()))
        extra.append("MLflow note (user text, quoted): " + quote_text(clip_text(note, 90)))
    reasons = [f"{t} ({ctx.sanitize(r)})" for t, r in ctx.tag_reasons(rid) if r]
    if reasons:
        extra.append("why: " + clip_text("; ".join(reasons), 50))
    if not card:
        bits = []
        for m in ctx.key_metrics(x.experiment_name):
            f = ctx.features(m, [rid])
            if len(f):
                bits.append(f"{m} final {fmt(f['final'].iloc[0])} best {fmt(f['best'].iloc[0])}")
        tags = ctx.tags([rid]).get(rid, [])
        card = "; ".join(bits) + (f"; tags: {','.join(tags)}" if tags else "")
        fail = ctx.failures([rid])
        if len(fail):
            card += f"; failure: {fail.iloc[0]['failure_class']}"
    if x.status != "FINISHED" and isinstance(x.error_message, str) and x.error_message not in (card or ""):
        et = x.error_type if isinstance(x.error_type, str) else ""
        msg = one_line(x.error_message, 30)
        evidence = quote_text(msg)
        extra.append(f"error: {evidence}" if msg.startswith(et) else f"error: {et}: {evidence}")
    card = ctx.sanitize(card)
    if isinstance(x.note, str) and x.note.strip():  # the full note is its own line: no second copy
        card = re.sub(r' \| note: "(?:[^"\\]|\\.)*"', "", card)
    # priority: identity, card (metrics), note/why/error, then config (cut at a param boundary)
    card = clip_text(card, max(BUDGETS["run"] - n_tokens("\n".join([head] + extra)) - 30, 40))
    room = BUDGETS["run"] - n_tokens("\n".join([head, card] + extra)) - 12
    if n_tokens(cfg) > room:
        words = cfg.split(" ")
        k = len(words)
        while k > 1 and n_tokens(" ".join(words[:k]) + f" (+{len(words) - k} more)") > room:
            k -= 1
        cfg = " ".join(words[:k]) + f" (+{len(words) - k} more)"
    return "\n".join([head, card] + extra + [cfg])


def _curve(ctx: Ctx, alias, metric, points) -> str:
    rid = ctx.run_id(alias)
    exp = ctx.runs.at[rid, "experiment_name"]
    metric = ctx.metric_for(exp, metric)
    direction = ctx.direction(exp, metric)
    pts = _k(points, hi=MAX_POINTS) if points is not None else 10
    args = [rid, metric]
    where = "from metric_history where run_id = ? and key = ?"
    finite = "value is not null and isfinite(value) and abs(value) < 1e300"
    stats = ctx.con.execute(
        f"select count(*), min(step), max(step), min(timestamp), max(timestamp), "
        f"min(step) filter (where not coalesce({finite}, false)) {where}", args
    ).fetchone()
    count, first_step, last_step, first_at, last_at, first_invalid = stats
    a = ctx.ident(rid)
    if not count:
        return f"{a} has no '{metric}' history. Try run('{a}') to see what it logged."
    by_time = first_step == last_step and first_at != last_at
    order = "timestamp, value" if by_time else "step, timestamp, value"
    pick = np.linspace(1, count, min(pts, count)).round().astype(int).tolist()
    h = ctx.con.execute(f"""
        select step, timestamp, value from (
            select step, timestamp, value, row_number() over (order by {order}) as position {where}
        ) where position in (select unnest(?)) order by position
    """, [*args, pick]).fetchall()

    def coordinate(step, stamp):
        return fmt((stamp - first_at) / 1000) if by_time and stamp is not None else str(step)

    axis, units = ("elapsed seconds", "points") if by_time else ("step", "steps")
    if not by_time and re.search(r"_by_|by_horizon|per_(class|horizon|layer)", metric, re.I):
        axis, units = "index (the step is a position such as a horizon, not training time)", "points"
    pairs = " ".join(f"{coordinate(step, stamp)}:{fmt(value)}" for step, stamp, value in h)
    out = f"{a} {metric} by {axis} ({count} {units}, {len(h)} shown): {pairs}"
    if direction:
        order_value = "asc" if direction < 0 else "desc"
        best = ctx.con.execute(f"select step, timestamp, value {where} and {finite} "
                               f"order by value {order_value}, {order} limit 1", args).fetchone()
        if best:
            step, stamp, value = best
            out += f" | best {fmt(value)}@{coordinate(step, stamp)}"
    else:
        out += " | direction unknown"
    if first_invalid is not None:
        if by_time:
            stamp = ctx.con.execute(f"select min(timestamp) {where} and not coalesce({finite}, false)",
                                    args).fetchone()[0]
            out += f" | first non-finite at {coordinate(first_invalid, stamp)} seconds"
        else:
            out += f" | first non-finite at step {first_invalid}"
    tags = ctx.tags([rid]).get(rid, [])
    if tags:
        out += f" | tags: {','.join(tags)}"
    return out


def _pattern(sub: pd.DataFrame, pop: pd.DataFrame) -> list[tuple[float, str]]:
    """Shared-config patterns of a failing group vs the population. (base_rate, text)."""
    n = len(sub)
    out = []
    allow_miss = n // 5
    need = n - allow_miss
    for c in varying(pop):
        xs, xp = typed(sub[c]).dropna(), typed(pop[c]).dropna()
        if len(xs) < need or not len(xp):
            continue
        if pd.api.types.is_numeric_dtype(xp):
            sv = np.sort(xs.to_numpy())
            lo, hi = sv[allow_miss], sv[len(sv) - 1 - allow_miss]
            b_hi, b_lo = float((xp >= lo).mean()), float((xp <= hi).mean())
            cov = f"{need}/{n}"
            if b_hi <= b_lo:
                out.append((b_hi, f"{c} ≥ {fmt_param(lo)} ({cov}; {b_hi:.0%} of all runs)"))
            else:
                out.append((b_lo, f"{c} ≤ {fmt_param(hi)} ({cov}; {b_lo:.0%} of all runs)"))
        else:
            vc = xs.value_counts()
            if vc.iloc[0] >= need:
                b = float((xp == vc.index[0]).mean())
                out.append((b, f"{c}={vc.index[0]} ({int(vc.iloc[0])}/{n}; {b:.0%} of all runs)"))
    return sorted(o for o in out if o[0] <= 0.35)[:2]


def _failures(ctx: Ctx, experiment) -> str:
    if experiment:
        exp = ctx.experiment(experiment)
        scope = ctx.exp_runs(exp)
        title = exp
    else:
        scope, title = ctx.runs, "all experiments"
    fail = ctx.failures(scope.index)
    status_counts = Counter(scope.status.astype(str))
    raw_statuses = (f"MLflow statuses: FAILED {status_counts.get('FAILED', 0)}, "
                    f"KILLED {status_counts.get('KILLED', 0)}")
    if fail.empty:
        ok = Counter(ctx.benign(scope.index).values())
        extra = (" Not failures: " + ", ".join(f"{n} {t}" for t, n in ok.most_common()) + ".") if ok else ""
        return f"No failed, killed or stalled runs in {title} ({len(scope)} runs). {raw_statuses}.{extra}"
    p, _ = readable(ctx.params(scope.index))
    lines = [f"failures in {title}: {len(fail)} of {len(scope)} runs", raw_statuses + "."]
    order = fail.groupby("failure_class").size().sort_values(ascending=False)
    classes = []
    for cls, cnt in order.items():
        g = fail[fail["failure_class"] == cls]
        ids = sorted(g.index, key=lambda r: (len(ctx.alias(r)), ctx.alias(r)))
        where = ""
        if not experiment:
            ec = Counter(ctx.runs.loc[g.index, "experiment_name"])
            where = " · in " + ", ".join(f"{e} {n}" for e, n in ec.most_common(2))
            if len(ec) > 2:
                where += f" +{len(ec) - 2} exps"
        pats = _pattern(p.reindex(g.index), p) if len(p) and cnt >= 2 else []
        msgs = ctx.runs.loc[g.index, "error_message"].dropna()
        ev = msgs if len(msgs) else g["evidence"].dropna()
        classes.append((cls, cnt, ids, where, pats, ev.iloc[0] if len(ev) and experiment else None))

    # Detail levels, richest first. Every class always keeps its own line: detail is shed
    # (from the smallest classes up) before a class could ever be dropped.
    def block(c, lvl: int) -> str:
        cls, cnt, ids, where, pats, ev = c
        n_ex, name_len = [(4, 40), (2, 40), (2, 24), (1, 16), (1, 12)][lvl]
        ex = " ".join(ctx.ident(r, name_len) for r in ids[:n_ex])
        ex += f" +{len(ids) - n_ex}" if len(ids) > n_ex else ""
        line = f"{cls} x{cnt}: {ex}" + (where if lvl < 4 else "")
        if pats and lvl < 2:
            line += "\n  shared: " + "; ".join(t for _, t in pats[: 2 - lvl])
        if ev is not None and lvl < 3:
            line += f"\n  e.g. {quote_text(one_line(ev, 18 if lvl < 2 else 10))}"
        return line

    foot = []
    ok = Counter(ctx.benign(scope.index).values())
    if ok:
        foot.append("not failures: " + ", ".join(f"{n} {t}" for t, n in ok.most_common())
                    + " (tuner pruning, infrastructure preemption, or continued by a resumed run)")
    foot.append("next: run(alias), curve(alias)")
    level = [0] * len(classes)

    def render() -> str:
        return "\n".join(lines + [block(c, lv) for c, lv in zip(classes, level)] + foot)

    out = render()
    for lvl in range(1, 5):
        if n_tokens(out) <= BUDGETS["failures"]:
            break
        for i in reversed(range(len(classes))):
            level[i] = max(level[i], lvl)
            out = render()
            if n_tokens(out) <= BUDGETS["failures"]:
                break
    if n_tokens(out) > BUDGETS["failures"] and len(foot) > 1:
        foot = foot[-1:]
        out = render()
    return out


# --------------------------------------------------------------------------- search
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


def _search_notes(ctx: Ctx, query, experiment, k) -> str:
    q = str(query or "").strip()
    if not tokenize(q):
        raise ToolError("Give a search query with real words, e.g. search_notes('out of memory').")
    k = _k(k, hi=20)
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


# --------------------------------------------------------------------------- public API
def list_experiments(*, db=None) -> str:
    """One line per experiment: runs, best final primary metric and run name, failures. ≤400 tokens."""
    return _call("list_experiments", _list_experiments, db)


def overview(experiment: str, *, db=None) -> str:
    """Experiment memory, status counts, which params vary. ≤250 tokens."""
    return _call("overview", _overview, db, experiment)


def leaderboard(experiment: str, metric: str | None = PRIMARY, k: int = 10, status: str = "FINISHED",
                group: str | None = None, *, db=None) -> str:
    """Top-k runs by final metric (default: the experiment's primary) with `run name [alias]` and varying
    params. Sweep parents, seed/fold children and resumed segments are left out unless group= selects a
    parent's children (or tag=value). ≤600 tokens."""
    return _call("leaderboard", _leaderboard, db, experiment, metric, k, status, group)


def what_matters(experiment: str, metric: str | None = PRIMARY, *, db=None) -> str:
    """Hyperparameter importance (binned R2) and effect direction. ≤200 tokens."""
    return _call("what_matters", _what_matters, db, experiment, metric)


def compare(runs: list[str] | str, *, db=None) -> str:
    """2–6 runs side by side: differing params, key metrics, tags, significance. ≤350 tokens."""
    return _call("compare", _compare, db, runs)


def run(alias: str, *, db=None) -> str:
    """Run card plus full config. ≤250 tokens."""
    return _call("run", _run, db, alias)


def curve(alias: str, metric: str | None = PRIMARY, points: int = 10, *, db=None) -> str:
    """Downsampled metric curve on one line. ≤120 tokens."""
    return _call("curve", _curve, db, alias, metric, points)


def failures(experiment: str | None = None, *, db=None) -> str:
    """Failures grouped by class with counts, shared-config pattern, examples. ≤300 tokens."""
    return _call("failures", _failures, db, experiment)


def search_notes(query: str, experiment: str | None = None, k: int = 5, *, db=None) -> str:
    """Keyword (BM25) search over run notes, error messages and cards. ≤300 tokens."""
    return _call("search_notes", _search_notes, db, query, experiment, k)


TOOLS = {
    "list_experiments": list_experiments, "overview": overview, "leaderboard": leaderboard,
    "what_matters": what_matters, "compare": compare, "run": run, "curve": curve,
    "failures": failures, "search_notes": search_notes,
}
