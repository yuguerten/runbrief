"""Per-call DuckDB context: run identities and aliases, experiment / run / metric resolution,
metric direction, and the common reads every tool needs."""
from __future__ import annotations

import functools
import math
import re

import duckdb
import pandas as pd

from runbrief import store
from runbrief.digest.cards import ident as _ident
from runbrief.digest.metrics import fmt_metric_list, infer_metrics, name_direction, parse_name
from runbrief.server.format import did_you_mean
from runbrief.server.limits import MAX_K, STATUSES

UUID_RE = re.compile(r"\b[0-9a-f]{32}\b|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)


class ToolError(Exception):
    """A user-facing error: its message is returned as the tool output."""


def lower_is_better(metric: str) -> bool:
    """Name-only fallback; tools use Ctx.direction(experiment, metric)."""
    return name_direction(metric)[0] < 0


DIR_TEXT = {1: "higher is better", -1: "lower is better", 0: "direction unknown"}


# --------------------------------------------------------------------------- DB context
class Ctx:
    """One read-only connection plus cached lookups for a single tool call."""

    def __init__(self, con: duckdb.DuckDBPyConnection):
        self.con = con
        self.tables = store.tables(con)
        if "runs" not in self.tables:
            raise ToolError("The DuckDB mirror has no 'runs' table yet. Run sync first: "
                            "uv run python -m runbrief.sync")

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
        return UUID_RE.sub(rep, text)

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
            if m.lower() == s.lower():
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
        col = "reason" if "reason" in store.columns(self.con, "run_tags_derived") else "null"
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


def parse_status(status) -> str | None:
    s = str(status or "ALL").strip().upper()
    if s in ("ALL", "ANY", "*", ""):
        return None
    if s not in STATUSES:
        raise ToolError(f"Unknown status '{status}'. Use one of: {', '.join(STATUSES)}, ALL.")
    return s


def parse_k(k, default=10, hi=MAX_K) -> int:
    try:
        k = int(k)
    except (TypeError, ValueError):
        raise ToolError(f"k must be a whole number, got '{k}'.")
    if k < 1:
        raise ToolError("k must be at least 1.")
    return min(k, hi)
