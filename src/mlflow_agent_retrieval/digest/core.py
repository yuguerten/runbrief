"""`run_digest(con)`: recompute every derived table from the sync mirror, idempotently."""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .analysis import RunSignals, assign_tags, classify_failure, metric_roles, pruned_evidence, run_signals
from .cards import CARD_MAX, CardInput, config_diff, fmt_tags, ident, make_card
from .features import compute_features, split_curves
from .metrics import ExperimentMetrics, infer_metrics
from .memory import build_memory, importance, numeric_cols, varying_params
from .fmt import n_tokens, pname, fmt_value, sig

DDL = {
    "run_features": "run_id VARCHAR, metric VARCHAR, final DOUBLE, best DOUBLE, best_step BIGINT, "
                    "n_steps BIGINT, tail_slope DOUBLE, first_nonfinite_step BIGINT",
    "run_tags_derived": "run_id VARCHAR, tag VARCHAR, reason VARCHAR",
    "run_failures": "run_id VARCHAR PRIMARY KEY, failure_class VARCHAR, evidence VARCHAR",
    "run_cards": "run_id VARCHAR PRIMARY KEY, alias VARCHAR, card VARCHAR, n_tokens INTEGER",
    "experiment_memory": "experiment_id VARCHAR PRIMARY KEY, summary VARCHAR, n_tokens INTEGER, updated_at TIMESTAMP",
    "experiment_metrics": "experiment_id VARCHAR, metric VARCHAR, direction VARCHAR, role VARCHAR, reason VARCHAR, "
                          "n_runs INTEGER",
    "run_groups": "run_id VARCHAR PRIMARY KEY, kind VARCHAR, study_run_id VARCHAR, n_trials INTEGER",
}

# tags that carry error text in the wild, when the CONTRACT's error.type / error.message are absent
_ERR_TAG = re.compile(r"(^|[._])(error|exception|traceback|failure|fail_reason)([._]|$)", re.I)
# booster-style eval names (xgboost/lightgbm): their steps are boosting rounds, not epochs
_BOOSTER = re.compile(r"^(validation_\d+|valid_\d+|training|train|eval)-", re.I)

# params whose large values plausibly cause out-of-memory errors
_MEM_PARAM = re.compile(r"batch|units|hidden|width|layers|seq_len|context|image_size|resolution|d_model", re.I)


def _ms(ts) -> float | None:
    if ts is None or (isinstance(ts, float) and math.isnan(ts)) or pd.isna(ts):
        return None
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.value / 1e6


def _clean(x):
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    if x is pd.NA or x is pd.NaT:
        return None
    s = str(x).strip()
    return s or None


# ---------------------------------------------------------------------------- aliases


def update_aliases(con, runs: pd.DataFrame) -> dict[str, str]:
    """Assign r<N> to new runs in start-time order; never renumber or reuse existing aliases."""
    con.execute("CREATE TABLE IF NOT EXISTS run_aliases(run_id VARCHAR PRIMARY KEY, alias VARCHAR UNIQUE)")
    existing = dict(con.execute("SELECT run_id, alias FROM run_aliases").fetchall())
    nums = [int(a[1:]) for a in existing.values() if re.fullmatch(r"r\d+", a or "")]
    nxt = max(nums, default=0) + 1
    new = runs[~runs["run_id"].isin(existing)].copy()
    if len(new):
        new["_t"] = pd.to_datetime(new["start_time"])
        new = new.sort_values(["_t", "run_id"], na_position="last", kind="mergesort")
        rows = []
        for rid in new["run_id"]:
            rows.append((rid, f"r{nxt}"))
            existing[rid] = f"r{nxt}"
            nxt += 1
        con.executemany("INSERT INTO run_aliases VALUES (?, ?)", rows)
    return existing


# ---------------------------------------------------------------------------- main


def _load(con):
    runs = con.execute("SELECT * FROM runs").df()
    params = con.execute("SELECT run_id, key, value FROM params").df()
    tags = con.execute("SELECT run_id, key, value FROM tags").df()
    mh = con.execute("SELECT run_id, key, step, value, timestamp FROM metric_history").df()
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    exp_tags = (con.execute("SELECT experiment_id, key, value FROM experiment_tags").df()
                if "experiment_tags" in tables else pd.DataFrame(columns=["experiment_id", "key", "value"]))
    return runs, params, tags, mh, exp_tags


def _scale(k: str, d: int, vals: np.ndarray) -> float:
    """Normaliser for the shape rules: accuracy-like percent -> 100, fractions -> 1, unbounded
    metrics (rmse, loss, ...) -> their typical magnitude, so thresholds become relative."""
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return 1.0
    if d > 0 and vals.min() >= 0 and vals.max() <= 100:
        return 100.0 if vals.max() > 1.5 else 1.0
    m = float(np.median(np.abs(vals)))
    return m if m > 0 else 1.0


def _step_unit(keys: set[str], curves_len: list[int]) -> str:
    """'ep' when the experiment logs per-epoch train/val curves, else 'step' (boosting rounds, ...)."""
    if any("epoch" in k.lower() for k in keys):
        return "ep"
    if any(_BOOSTER.match(k) for k in keys):
        return "step"
    if curves_len and np.median(curves_len) >= 5:
        return "ep"
    return "step"


def run_digest(con, verbose: bool = False) -> dict:
    """Recompute run_aliases (append-only), experiment_metrics, run_groups, run_features,
    run_tags_derived, run_failures, run_cards and experiment_memory. Returns stats."""
    t0 = time.perf_counter()
    runs, params, tags, mh, exp_tags = _load(con)
    for c in ("parent_run_id", "note", "error_type", "error_message", "experiment_name", "run_name"):
        if c not in runs.columns:
            runs[c] = None

    # tag fallbacks for fields the sync may not have denormalised
    tg = tags.pivot_table(index="run_id", columns="key", values="value", aggfunc="last") if len(tags) else pd.DataFrame()
    run_tags: dict[str, dict] = {}
    for rid, k, v in tags[["run_id", "key", "value"]].itertuples(index=False):
        run_tags.setdefault(rid, {})[k] = v

    def from_tag(col, *keys):
        vals = [_clean(a) for a in runs[col]]
        for key in keys:
            if key in tg.columns:
                fb = runs["run_id"].map(tg[key])
                vals = [(a or _clean(b)) for a, b in zip(vals, fb)]
        runs[col] = pd.Series(vals, index=runs.index, dtype=object)
    from_tag("parent_run_id", "lineage.parent")
    from_tag("note", "mlflow.note.content")
    from_tag("error_type", "error.type", "error_type", "exception.type", "exception_type")
    from_tag("error_message", "error.message", "error_message", "exception.message", "exception", "error",
             "traceback", "failure_reason")
    # last resort: any other error-looking tag (partial error info)
    msgs = []
    for rid, et, em in zip(runs["run_id"], runs["error_type"], runs["error_message"]):
        if not et and not em:
            rt = run_tags.get(rid, {})
            hit = next((f"{k}: {v}" for k, v in rt.items() if _ERR_TAG.search(k) and _clean(v)
                        and not k.startswith(("mlflow.source", "runbrief."))), None)
            em = hit
        msgs.append(em)
    runs["error_message"] = pd.Series(msgs, index=runs.index, dtype=object)
    runs["sweep_batch"] = runs["run_id"].map(tg["sweep.batch"]) if "sweep.batch" in tg.columns else None
    runs["status"] = runs["status"].fillna("UNKNOWN").astype(str).str.upper()
    runs["start_ms"] = [_ms(x) for x in runs["start_time"]]
    runs["end_ms"] = [_ms(x) for x in runs["end_time"]]

    # nested runs (mlflow.parentRunId): a parent with children is a study / sweep, children are trials
    known = set(runs["run_id"])
    study_of = {}
    if "mlflow.parentRunId" in tg.columns:
        for rid, par in runs["run_id"].map(tg["mlflow.parentRunId"]).items():
            par = _clean(par)
            if par and par in known and par != runs.at[rid, "run_id"]:
                study_of[runs.at[rid, "run_id"]] = par
    n_trials = Counter(study_of.values())
    studies = set(n_trials)

    con.execute("BEGIN TRANSACTION")
    try:
        alias = update_aliases(con, runs)
        names = dict(zip(runs["run_id"], runs["run_name"]))
        idn = {r: ident(a, names.get(r)) for r, a in alias.items()}

        ptab = (params.pivot_table(index="run_id", columns="key", values="value", aggfunc="last")
                if len(params) else pd.DataFrame(index=pd.Index([], name="run_id")))
        ptab = ptab.reindex(runs["run_id"])
        ptab.columns.name = None

        curves = split_curves(mh)
        by_run: dict[str, dict] = {}
        for (rid, key), c in curves.items():
            by_run.setdefault(rid, {})[key] = c

        # ---- metric semantics per experiment (before features: best/best_step need directions)
        exp_tag_map: dict[str, dict] = {}
        for eid, k, v in exp_tags[["experiment_id", "key", "value"]].itertuples(index=False):
            exp_tag_map.setdefault(str(eid), {})[k] = v
        sem: dict[str, ExperimentMetrics] = {}
        exp_of = dict(zip(runs["run_id"], runs["experiment_id"]))
        metric_rows = []
        for exp_id, er in runs.groupby("experiment_id", sort=True, dropna=False):
            ids = list(er["run_id"])
            leaf = [r for r in ids if r not in studies] or ids
            keys_by_run = {r: set(by_run.get(r, {})) for r in leaf}
            ck: dict[str, list] = {}
            for r in leaf:
                for k, (st_, v, _) in by_run.get(r, {}).items():
                    ck.setdefault(k, []).append((st_, v))
            em = infer_metrics(keys_by_run, ck, exp_tag_map.get(str(exp_id), {}),
                               [run_tags.get(r, {}) for r in ids])
            sem[exp_id] = em
            metric_rows += em.rows(exp_id)

        feats = compute_features(curves, lambda r, k: sem[exp_of[r]].d(k) if exp_of.get(r) in sem else None)
        feat_idx = {(r, m): i for i, (r, m) in enumerate(zip(feats["run_id"], feats["metric"]))}

        ref_now = None
        if len(mh):
            ref_now = float(np.nanmax(mh["timestamp"].to_numpy(dtype=float)))
        ends = [e for e in runs["end_ms"] if e is not None]
        if ends:
            ref_now = max(ref_now or 0.0, max(ends))

        tag_rows, fail_rows, card_rows, mem_rows = [], [], [], []
        group_rows = []
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        exp_stats = []

        for exp_id, er in runs.groupby("experiment_id", sort=True, dropna=False):
            te = time.perf_counter()
            er = er.reset_index(drop=True)
            ids = list(er["run_id"])
            em = sem[exp_id]
            leaf_ids = [r for r in ids if r not in studies]
            keys = {k for r in ids for k in by_run.get(r, {})}
            roles = metric_roles(keys, em)
            scales = {}
            for k in keys:
                dk = em.d(k)
                if dk != 0:
                    vals = np.concatenate([by_run[r][k][1] for r in leaf_ids if k in by_run.get(r, {})] or [np.array([])])
                    scales[k] = _scale(k, dk, vals)
            unit = _step_unit(keys, [len(by_run[r][roles.primary][0]) for r in leaf_ids
                                     if roles.primary and roles.primary in by_run.get(r, {})])
            sigs = []
            for row in er.to_dict("records"):
                s = run_signals(row, by_run.get(row["run_id"], {}), roles, scales)
                if s.last_activity_ms is None and pd.notna(row.get("last_update_time")):
                    s.last_activity_ms = float(row["last_update_time"])
                s.pruned = pruned_evidence(run_tags.get(row["run_id"], {}))
                sigs.append(s)
            # siblings statistics come from trials / plain runs, never from study parents
            leaf_sigs = [s for s in sigs if s.run_id not in studies]
            assign_tags(leaf_sigs, ref_now)
            for s in sigs:
                if s.pruned:
                    s.tags = [t for t in s.tags if t not in ("truncated", "stalled")] + ["pruned"]
                    s.reasons["pruned"] = s.pruned
            n_sib = [s.n_steps for s in leaf_sigs if s.n_steps > 0]
            full_n = int(np.median(n_sib)) if len(n_sib) >= 3 else (max(n_sib) if n_sib else 0)
            fin_durs = [s.duration for s in leaf_sigs if s.status == "FINISHED" and s.duration]
            long_run = max(fin_durs) if fin_durs else None

            ep = ptab.loc[ids].dropna(axis=1, how="all")  # only this experiment's params
            vary = varying_params(ep.loc[leaf_ids] if leaf_ids else ep)
            nums = numeric_cols(ep[vary]) if vary else {}
            pq = {c: x.rank(pct=True) for c, x in nums.items() if _MEM_PARAM.search(c)}
            ranges = {c: (float(x.min()), float(x.max())) for c, x in nums.items() if x.notna().any()}

            # final primary metric per run
            prim = roles.primary
            d = em.d(prim) if prim else 0
            def fval(r, field="final"):
                i = feat_idx.get((r, prim))
                if i is None:
                    return None
                v = feats.at[i, field]
                return None if v is None or pd.isna(v) else v
            final = pd.Series({r: fval(r) for r in ids}, dtype=float)

            failures = {}
            for row, s in zip(er.to_dict("records"), sigs):
                hint = None
                for c, q in pq.items():
                    if q.get(row["run_id"], 0) >= 0.75:
                        hint = f"{pname(c)} {fmt_value(ep.at[row['run_id'], c])} (top 25%)"
                        break
                f = classify_failure(s, row, hint, full_n, long_run)
                if f:
                    failures[row["run_id"]] = f
                    fail_rows.append((row["run_id"], f[0], f[1]))
                for t in s.tags:
                    tag_rows.append((row["run_id"], t, s.reasons.get(t.split("@")[0])))

            # ranking and importance on FINISHED leaf runs with a healthy final value
            fin_mask = (er["status"] == "FINISHED").to_numpy() & final.reindex(ids).notna().to_numpy()
            fin_ids = [r for r, m in zip(ids, fin_mask) if m and r not in failures and r not in studies]
            imp = importance(ep.loc[fin_ids], final.reindex(fin_ids)) if prim and d else []
            order = [c for c, _, _ in imp] + [c for c in vary if c not in {c for c, _, _ in imp}]

            ranked = final.reindex(fin_ids).dropna().sort_values(ascending=d < 0) if d else pd.Series(dtype=float)
            rank_of = {r: i + 1 for i, r in enumerate(ranked.index)}
            best_id = ranked.index[0] if len(ranked) else None

            parents = {}
            exp_short = str(er["experiment_name"].iloc[0] or exp_id).split("/")[-1][:14]
            study_lines = []
            for row, s in zip(er.to_dict("records"), sigs):
                rid = row["run_id"]
                if rid in studies:
                    text, info = _study_card(rid, idn, exp_short, row, study_of, er, prim, d, final, failures,
                                             {x.run_id: x for x in sigs})
                    card_rows.append((rid, alias[rid], text, n_tokens(text)))
                    group_rows.append((rid, "study", None, n_trials[rid]))
                    study_lines.append(info)
                    continue
                if rid in study_of:
                    group_rows.append((rid, "trial", study_of[rid], None))
                par = row["parent_run_id"]
                if par and par in ptab.index:
                    parents[rid] = par
                    lineage = f"parent {idn.get(par, par[:8])}"
                    # cross-experiment parent: any param may differ
                    keys_ = vary if par in ids else list(ptab.columns)
                    diff = config_diff(ptab, rid, par, keys_, order, ranges)
                elif par:
                    lineage, diff = f"parent {par[:8]} (not synced)", []
                elif best_id is None:
                    lineage, diff = "", []
                elif rid == best_id:
                    lineage, diff = "best in exp", []
                else:
                    lineage = f"vs best {idn.get(best_id)}"
                    diff = config_diff(ptab, rid, best_id, vary, order, ranges)
                fail = failures.get(rid)
                fi = feat_idx.get((rid, prim)) if prim else None
                ci = CardInput(
                    alias=idn[rid], exp_short=exp_short, status=row["status"], lineage=lineage, diff=diff,
                    metric=prim if fi is not None else None,
                    final=fval(rid), best=fval(rid, "best"),
                    best_step=None if fval(rid, "best_step") is None else int(fval(rid, "best_step")),
                    rank=f"#{rank_of[rid]}/{len(ranked)}" if rid in rank_of else None,
                    tags=fmt_tags(s.tags, s.overfit_severity, fail[0] if fail else None, s.p_plateau_step, unit),
                    failure=fail[0] if fail else None, last_step=s.last_step, full_steps=full_n or None,
                    duration=s.duration, note=row["note"], silent_s=s.silent_s, unit=unit,
                    n_steps=None if fi is None else int(feats.at[fi, "n_steps"]),
                )
                text, ntok = make_card(ci)
                card_rows.append((rid, alias[rid], text, ntok))

            tagmap = {s.run_id: s.tags for s in sigs if s.run_id not in studies}
            mem_runs = er[~er["run_id"].isin(studies)] if len(leaf_ids) else er
            summary = build_memory(str(er["experiment_name"].iloc[0] or exp_id), str(exp_id), mem_runs,
                                   ep.loc[list(mem_runs["run_id"])].dropna(axis=1, how="all"), prim,
                                   final, idn, failures, tagmap, imp, parents, d=d,
                                   sweeps=mem_runs.set_index("run_id")["sweep_batch"], studies=study_lines,
                                   pruned=sum(1 for s in sigs if s.pruned))
            mem_rows.append((str(exp_id), summary, n_tokens(summary), now))
            exp_stats.append((exp_id, len(ids), time.perf_counter() - te))

        _replace(con, "experiment_metrics", pd.DataFrame(
            metric_rows, columns=["experiment_id", "metric", "direction", "role", "reason", "n_runs"]))
        _replace(con, "run_groups", pd.DataFrame(group_rows, columns=["run_id", "kind", "study_run_id", "n_trials"]))
        _replace(con, "run_features", feats)
        _replace(con, "run_tags_derived", pd.DataFrame(tag_rows, columns=["run_id", "tag", "reason"]))
        _replace(con, "run_failures", pd.DataFrame(fail_rows, columns=["run_id", "failure_class", "evidence"]))
        _replace(con, "run_cards", pd.DataFrame(card_rows, columns=["run_id", "alias", "card", "n_tokens"]))
        _replace(con, "experiment_memory", pd.DataFrame(mem_rows, columns=["experiment_id", "summary", "n_tokens", "updated_at"]))
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise

    ntok = [r[3] for r in card_rows]
    stats = {
        "runs": len(runs), "experiments": len(mem_rows), "seconds": round(time.perf_counter() - t0, 2),
        "card_tokens_mean": round(float(np.mean(ntok)), 1) if ntok else 0,
        "card_tokens_max": max(ntok, default=0), "card_tokens_min": min(ntok, default=0),
        "memory_tokens_max": max((r[2] for r in mem_rows), default=0),
        "failures": len(fail_rows), "tags": len(tag_rows), "studies": len(studies),
    }
    if verbose:
        for e, n, dt in exp_stats:
            print(f"  exp {e}: {n} runs, {dt:.2f}s")
    return stats


def _study_card(rid, idn, exp_short, row, study_of, er, prim, d, final, failures, sigs) -> tuple[str, str]:
    """Card for a study / sweep parent, plus its one-line summary for the experiment memory."""
    trials = [r for r, p in study_of.items() if p == rid]
    st = Counter(er.set_index("run_id").loc[trials, "status"]) if trials else Counter()
    n_pruned = sum(1 for r in trials if sigs.get(r) is not None and sigs[r].pruned)
    n_fail = sum(1 for r in trials if r in failures)
    counts = ", ".join(f"{n} {k}" for k, n in st.most_common())
    extra = "".join([f", {n_pruned} pruned" if n_pruned else "", f", {n_fail} failed" if n_fail else ""])
    best_txt = ""
    if prim and d:
        f = final.reindex(trials).dropna()
        f = f[[r for r in f.index if r not in failures]]
        if len(f):
            b = f.idxmax() if d > 0 else f.idxmin()
            best_txt = f"best trial {idn.get(b)} {prim} {sig(f[b])}"
    head = f"{idn[rid]} [{exp_short}] | study/sweep parent of {len(trials)} trials ({counts}{extra})"
    body = " | ".join(x for x in [best_txt, row["status"]] if x)
    text = head + "\n" + body
    if n_tokens(text) > CARD_MAX:
        text = f"{idn[rid]} | study of {len(trials)} trials{extra}\n" + body
    info = f"{idn[rid]} {len(trials)} trials" + (f", {best_txt}" if best_txt else "")
    return text, info


def _replace(con, table: str, df: pd.DataFrame) -> None:
    con.execute(f"DROP TABLE IF EXISTS {table}")
    con.execute(f"CREATE TABLE {table} ({DDL[table]})")
    if len(df):
        con.register("_digest_tmp", df)
        cols = ", ".join(df.columns)
        con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM _digest_tmp")
        con.unregister("_digest_tmp")
