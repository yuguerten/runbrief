"""`run_digest(con)`: recompute every derived table from the sync mirror, idempotently."""
from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .. import store
from .analysis import (assign_tags, classify_failure, metric_roles, preempted_evidence, pruned_evidence,
                       run_signals)
from .groups import build_groups, merge_resumed
from .cards import CARD_MAX, CardInput, config_diff, fmt_tags, ident, make_card
from .families import write_families
from .discovery import build_discovery
from .features import compute_features, split_curves
from .metrics import ExperimentMetrics, infer_metrics
from .memory import build_memory, importance, numeric_cols, varying_params
from .fmt import n_tokens, pname, fmt_value, sig
from .wide import write_wide

log = logging.getLogger(__name__)

DDL = {
    "run_features": "run_id VARCHAR, metric VARCHAR, final DOUBLE, best DOUBLE, best_step BIGINT, "
                    "n_steps BIGINT, tail_slope DOUBLE, first_nonfinite_step BIGINT",
    "run_tags_derived": "run_id VARCHAR, tag VARCHAR, reason VARCHAR",
    "run_failures": "run_id VARCHAR PRIMARY KEY, failure_class VARCHAR, evidence VARCHAR",
    "run_cards": "run_id VARCHAR PRIMARY KEY, alias VARCHAR, card VARCHAR, n_tokens INTEGER",
    "experiment_memory": "experiment_id VARCHAR PRIMARY KEY, summary VARCHAR, n_tokens INTEGER, updated_at TIMESTAMP",
    "experiment_metrics": "experiment_id VARCHAR, metric VARCHAR, direction VARCHAR, role VARCHAR, reason VARCHAR, "
                          "n_runs INTEGER",
    "experiment_partitions": "experiment_id VARCHAR PRIMARY KEY, tag VARCHAR, n_values INTEGER, r2 DOUBLE",
    "run_groups": "run_id VARCHAR PRIMARY KEY, kind VARCHAR, group_run_id VARCHAR, n_children INTEGER, detail VARCHAR",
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


MAX_POINTS = 512  # per curve, after downsampling: digest time and memory stay bounded per curve

_HISTORY_SQL = f"""
WITH h AS (
    SELECT run_id, key, step, value, timestamp,
           NOT isfinite(value) OR abs(value) >= 1e300 AS bad,
           row_number() OVER w AS rn, count(*) OVER (PARTITION BY run_id, key) AS n
    FROM metric_history WINDOW w AS (PARTITION BY run_id, key ORDER BY step, timestamp)
), m AS (
    SELECT *, min(CASE WHEN bad THEN rn END) OVER p AS nf_rn,
           min(value) FILTER (WHERE NOT bad) OVER p AS vmin, max(value) FILTER (WHERE NOT bad) OVER p AS vmax
    FROM h WHERE n > {MAX_POINTS} WINDOW p AS (PARTITION BY run_id, key)
), e AS (
    SELECT *, min(CASE WHEN value = vmin AND NOT bad THEN rn END) OVER p AS min_rn,
           min(CASE WHEN value = vmax AND NOT bad THEN rn END) OVER p AS max_rn
    FROM m WINDOW p AS (PARTITION BY run_id, key)
)
SELECT run_id, key, step, value, timestamp, n FROM h WHERE n <= {MAX_POINTS}
UNION ALL
SELECT run_id, key, step, value, timestamp, n FROM e
WHERE (rn - 1) % CAST(ceil(n / {MAX_POINTS}) AS BIGINT) = 0 OR rn = n OR rn = nf_rn OR rn = min_rn OR rn = max_rn
"""


def _load(con):
    runs = con.execute("SELECT * FROM runs").df()
    params = con.execute("SELECT run_id, key, value FROM params").df()
    tags = con.execute("SELECT run_id, key, value FROM tags").df()
    # long curves are downsampled in SQL (keeping first, last, best, worst and first non-finite points)
    mh = con.execute(_HISTORY_SQL).df()
    exp_tags = (con.execute("SELECT experiment_id, key, value FROM experiment_tags").df()
                if "experiment_tags" in store.tables(con) else pd.DataFrame(columns=["experiment_id", "key", "value"]))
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


def _ptab(params_by_run: dict[str, dict], ids) -> pd.DataFrame:
    """run x param string table for a set of runs (built per experiment: bounded memory)."""
    ids = list(ids)
    df = pd.DataFrame.from_records([params_by_run.get(r, {}) for r in ids], index=pd.Index(ids, name="run_id"))
    df.columns.name = None
    return df.astype(object).where(df.notna(), None) if len(df.columns) else df


_NONE_PARAM = {"none", "nan", "", "null"}


def _readable(ep: pd.DataFrame) -> pd.DataFrame:
    """Drop params that are None everywhere or hold object reprs / long blobs (autolog logs estimator reprs
    and dozens of None-valued params): they flood cards and memory without telling anything."""
    keep = []
    for c in ep.columns:
        v = ep[c].dropna().astype(str)
        if v.str.strip().str.lower().isin(_NONE_PARAM).all():
            continue
        if (v.str.len() > 40).any() or v.str.contains(r"\w\(.*=", regex=True).any():
            continue
        keep.append(c)
    return ep[keep]


def _partition(ids, run_tags, final, ep) -> tuple[str, int, float] | None:
    """A tag that splits runs into groups on different data (series_id, dataset, task ...), detected from data:
    present on >= 90% of runs, 3+ values with 2+ runs each, configs varying inside groups, and the group alone
    explaining >= 50% of the variance of the (log) primary metric. Returns (tag, n_values, r2) or None."""
    n = len(ids)
    if n < 6:
        return None
    y = final.reindex(ids).astype(float)
    if (y > 0).all():
        y = np.log10(y)
    tot = float(((y - y.mean()) ** 2).sum())
    if not tot > 0:
        return None
    keys = Counter(k for r in ids for k in run_tags.get(r, {}) if not k.startswith(("mlflow.", "runbrief.")))
    best = None
    for k, c in keys.items():
        if c < 0.9 * n:
            continue
        grp = pd.Series({r: run_tags.get(r, {}).get(k) for r in ids})
        sizes = grp.value_counts()
        if len(sizes) < 3 or len(sizes) > n / 2 or (sizes < 2).mean() > 0.2:
            continue
        sub = ep.reindex(ids).astype(str)
        cfg_vary = [sub.loc[list(gi.index)].nunique().max() > 1 for _, gi in grp.groupby(grp)]
        if not ep.shape[1] or np.mean(cfg_vary) < 0.5:
            continue  # the tag labels configurations, not data
        if any((grp.groupby(sub[c]).nunique() <= 1).all() for c in sub.columns if sub[c].nunique() > 1):
            continue  # a param determines the tag (model -> model_family): it describes the config
        within = float(sum(((yy - yy.mean()) ** 2).sum() for _, yy in y.groupby(grp)))
        r2 = 1 - within / tot
        if r2 >= 0.5 and (best is None or r2 > best[2]):
            best = (k, int(len(sizes)), r2)
    return best


def _partition_text(part, ids, run_tags, final, d, ep, imp, idn) -> str:
    tag, k, r2 = part
    grp = pd.Series({r: run_tags[r].get(tag) for r in ids})
    y = final.reindex(ids).astype(float) * d
    winners = y.groupby(grp).idxmax().dropna()
    text = (f"runs are per {tag} ({k} values; {tag} alone explains {r2:.0%} of the variance): compare within one "
            f"{tag}, e.g. leaderboard(group='{tag}={grp.iloc[0]}')")
    top = [c for c, _, _ in imp[:1]] or [c for c in ep.columns if ep[c].nunique() > 1][:1]
    if top:
        c = top[0]
        cnt = Counter(str(ep.at[w, c]) for w in winners if w in ep.index)
        if cnt:
            v, m = cnt.most_common(1)[0]
            text += f"; best per {tag}: {pname(c)}={v} wins {m}/{len(winners)}"
    return text


def _sanitize_note(note):
    """Notes are untrusted user text: one line, no control characters, bounded length."""
    note = _clean(note)
    if not note:
        return None
    t = re.sub(r"[\x00-\x1f\x7f]+", " ", str(note))
    t = " ".join(t.split())
    return t[:2000] or None


def run_digest(con, verbose: bool = False) -> dict:
    """Recompute run_aliases (append-only), experiment_metrics, run_groups, run_features,
    run_tags_derived, run_failures, run_cards and experiment_memory. Returns stats."""
    t0 = time.perf_counter()
    runs, params, tags, mh, exp_tags = _load(con)
    for c in ("parent_run_id", "note", "error_type", "error_message", "experiment_name", "run_name"):
        if c not in runs.columns:
            runs[c] = None

    run_tags: dict[str, dict] = {}
    for rid, k, v in tags[["run_id", "key", "value"]].itertuples(index=False):
        run_tags.setdefault(rid, {})[k] = v
    params_by_run: dict[str, dict] = {}
    for rid, k, v in params[["run_id", "key", "value"]].itertuples(index=False):
        params_by_run.setdefault(rid, {})[k] = v

    # tag fallbacks for fields the sync may not have denormalised
    def from_tag(col, *keys):
        vals = []
        for rid, a in zip(runs["run_id"], runs[col]):
            v = _clean(a)
            rt = run_tags.get(rid, {})
            for key in keys:
                if v:
                    break
                v = _clean(rt.get(key))
            vals.append(v)
        runs[col] = pd.Series(vals, index=runs.index, dtype=object)
    from_tag("parent_run_id", "lineage.parent")
    from_tag("note", "mlflow.note.content")
    from_tag("error_type", "error.type", "error_type", "exception.type", "exception_type")
    from_tag("error_message", "error.message", "error_message", "exception.message", "exception", "error",
             "traceback", "failure_reason")
    runs["note"] = pd.Series([_sanitize_note(n) for n in runs["note"]], index=runs.index, dtype=object)
    # last resort: any other error-looking tag (partial error info)
    msgs = []
    for rid, et, em in zip(runs["run_id"], runs["error_type"], runs["error_message"]):
        if not et and not em:
            rt = run_tags.get(rid, {})
            em = next((f"{k}: {v}" for k, v in rt.items() if _ERR_TAG.search(k) and _clean(v)
                       and not k.startswith(("mlflow.source", "runbrief."))), None)
        msgs.append(em)
    runs["error_message"] = pd.Series(msgs, index=runs.index, dtype=object)
    runs["sweep_batch"] = [run_tags.get(r, {}).get("sweep.batch") for r in runs["run_id"]]
    runs["status"] = runs["status"].fillna("UNKNOWN").astype(str).str.upper()
    runs["start_ms"] = [_ms(x) for x in runs["start_time"]]
    runs["end_ms"] = [_ms(x) for x in runs["end_time"]]

    con.execute("BEGIN TRANSACTION")
    try:
        alias = update_aliases(con, runs)
        names = dict(zip(runs["run_id"], runs["run_name"]))
        idn = {r: ident(a, names.get(r)) for r, a in alias.items()}

        long0 = mh[mh["n"] > MAX_POINTS].drop_duplicates(["run_id", "key"]) if len(mh) else mh
        counts0 = {(r, k): int(n) for r, k, n in zip(long0["run_id"], long0["key"], long0["n"])}
        curves = split_curves(mh)
        by_run: dict[str, dict] = {}
        for (rid, key), c in curves.items():
            by_run.setdefault(rid, {})[key] = c

        # ---- hierarchy and lifecycle (sweeps, repeats, resumed segments)
        g = build_groups(runs, run_tags, params_by_run)
        orig_len = {(r, k): counts0.get((r, k), len(c[0])) for r, ks in by_run.items() for k, c in ks.items()}
        resume_notes = merge_resumed(by_run, g)
        curves = {(r, k): c for r, ks in by_run.items() for k, c in ks.items()}

        # ---- metric semantics per experiment (before features: best/best_step need directions)
        exp_tag_map: dict[str, dict] = {}
        for eid, k, v in exp_tags[["experiment_id", "key", "value"]].itertuples(index=False):
            exp_tag_map.setdefault(str(eid), {})[k] = v
        sem: dict[str, ExperimentMetrics] = {}
        exp_of = dict(zip(runs["run_id"], runs["experiment_id"]))
        metric_rows = []
        for exp_id, er in runs.groupby("experiment_id", sort=True, dropna=False):
            ids = list(er["run_id"])
            leaf = [r for r in ids if not g.is_parent(r) and g.role(r) != "segment"] or ids
            keys_by_run = {r: set(by_run.get(r, {})) for r in leaf}
            ck: dict[str, list] = {}
            for r in leaf:
                for k, (st_, v, _) in by_run.get(r, {}).items():
                    ck.setdefault(k, []).append((st_, v))
            em = infer_metrics(keys_by_run, ck, exp_tag_map.get(str(exp_id), {}),
                               [run_tags.get(r, {}) for r in ids])
            sem[exp_id] = em
            metric_rows += em.rows(exp_id)

        counts = {rk: n for rk, n in counts0.items() if rk[0] not in resume_notes}
        preds = {s_: p_ for p_, s_ in g.resumed_as.items()}
        for r in resume_notes:  # true length of a merged (resumed) curve: sum over its chain
            for k in by_run.get(r, {}):
                tot, cur = 0, r
                while cur is not None:
                    tot += orig_len.get((cur, k), 0)
                    cur = preds.get(cur)
                counts[(r, k)] = tot
        feats = compute_features(curves, lambda r, k: sem[exp_of[r]].d(k) if exp_of.get(r) in sem else None, counts)
        # repeats parents without their own value: the mean of their children's finals
        agg_note: dict[str, str] = {}
        extra = []
        have = set(zip(feats["run_id"], feats["metric"]))
        fin_by = {(r, m): f for r, m, f in zip(feats["run_id"], feats["metric"], feats["final"])}
        for p, kind in g.kind.items():
            if kind != "repeats":
                continue
            kids = g.children[p]
            mets = {m for k in kids for m in by_run.get(k, {})}
            for m in sorted(mets):
                if (p, m) in have:
                    continue
                vals = [fin_by.get((k, m)) for k in kids]
                vals = [v for v in vals if v is not None and not pd.isna(v)]
                if vals:
                    extra.append({"run_id": p, "metric": m, "final": float(np.mean(vals)), "best": None,
                                  "best_step": None, "n_steps": len(vals), "tail_slope": None,
                                  "first_nonfinite_step": None})
                    agg_note[p] = f"mean of {len(vals)} child runs"
        if extra:
            feats = pd.concat([feats, pd.DataFrame(extra, columns=feats.columns)], ignore_index=True)
        feat_idx = {(r, m): i for i, (r, m) in enumerate(zip(feats["run_id"], feats["metric"]))}

        ref_now = None
        if len(mh):
            ref_now = float(np.nanmax(mh["timestamp"].to_numpy(dtype=float)))
        ends = [e for e in runs["end_ms"] if e is not None]
        if ends:
            ref_now = max(ref_now or 0.0, max(ends))

        tag_rows, fail_rows, card_rows, mem_rows, part_rows = [], [], [], [], []
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        exp_stats = []

        for exp_id, er in runs.groupby("experiment_id", sort=True, dropna=False):
            te = time.perf_counter()
            er = er.reset_index(drop=True)
            ids = list(er["run_id"])
            em = sem[exp_id]
            ep = _ptab(params_by_run, ids)
            ep = _readable(ep.dropna(axis=1, how="all")) if len(ep.columns) else ep
            comp = [r for r in ids if g.competes(r)]
            plain = [r for r in ids if not g.is_parent(r)]  # runs that trained something themselves
            keys = {k for r in ids for k in by_run.get(r, {})}
            roles = metric_roles(keys, em)
            scales = {}
            for k in keys:
                dk = em.d(k)
                if dk != 0:
                    vals = [by_run[r][k][1] for r in plain if k in by_run.get(r, {})]
                    scales[k] = _scale(k, dk, np.concatenate(vals) if vals else np.array([]))
            unit = _step_unit(keys, [len(by_run[r][roles.primary][0]) for r in plain
                                     if roles.primary and roles.primary in by_run.get(r, {})])
            sigs = []
            for row in er.to_dict("records"):
                rid = row["run_id"]
                s = run_signals(row, by_run.get(rid, {}), roles, scales)
                if s.last_activity_ms is None and pd.notna(row.get("last_update_time")):
                    s.last_activity_ms = float(row["last_update_time"])
                rt = run_tags.get(rid, {})
                s.pruned = pruned_evidence(rt)
                s.preempted = preempted_evidence(rt, " ".join(x for x in (row["error_type"], row["error_message"]) if x))
                if rid in g.chain_end:
                    s.segment_of = g.resumed_as[rid]
                sigs.append(s)
            sig_of = {s.run_id: s for s in sigs}
            # siblings statistics come from runs that trained something, never from group parents
            leaf_sigs = [sig_of[r] for r in plain]
            assign_tags(leaf_sigs, ref_now)
            for s in sigs:
                drop = set()
                for t, ev in (("pruned", s.pruned), ("preempted", s.preempted)):
                    if ev:
                        drop |= {"truncated", "stalled"}
                        s.tags.append(t)
                        s.reasons[t] = ev
                if s.segment_of:
                    drop |= {"truncated", "stalled"}
                    s.tags.append("resumed")
                    s.reasons["resumed"] = f"continued as {idn.get(s.segment_of)}"
                s.tags = [t for t in s.tags if t not in drop]
            n_sib = [s.span for s in leaf_sigs if s.span > 0]
            full_n = int(np.median(n_sib)) if len(n_sib) >= 3 else (max(n_sib) if n_sib else 0)
            fin_durs = [s.duration for s in leaf_sigs if s.status == "FINISHED" and s.duration]
            long_run = max(fin_durs) if fin_durs else None

            cfg_ids = [r for r in comp if r in ep.index] or ids
            vary = varying_params(ep.loc[cfg_ids]) if len(ep.columns) else []
            nums = numeric_cols(ep.loc[cfg_ids, vary]) if vary else {}
            pq = {c: x.rank(pct=True) for c, x in nums.items() if _MEM_PARAM.search(c)}
            ranges = {c: (float(x.min()), float(x.max())) for c, x in nums.items() if x.notna().any()}

            prim = roles.primary
            d = em.d(prim) if prim else 0
            def fval(r, field="final"):
                i = feat_idx.get((r, prim))
                if i is None:
                    return None
                v = feats.at[i, field]
                return None if v is None or pd.isna(v) else v
            final = pd.Series({r: fval(r) for r in ids}, dtype=float)

            # silent divergence: a FINISHED run whose final lower-is-better value is orders of magnitude
            # worse than the experiment's median (e.g. SGD on unscaled data ending at rmse 1e16)
            if d < 0:
                fv = final.reindex([r for r in plain]).dropna()
                med = float(fv.median()) if len(fv) >= 5 else float("nan")
                for r, v in fv.items():
                    s_ = sig_of[r]
                    if med > 0 and v > 100 * med and "diverged" not in s_.tags:
                        s_.tags.append("diverged")
                        s_.reasons["diverged"] = f"final {prim} {sig(v)} is {sig(v / med)}x the median run"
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

            # ranking and importance on FINISHED competing runs with a healthy final value
            fin_mask = (er["status"] == "FINISHED").to_numpy() & final.reindex(ids).notna().to_numpy()
            fin_ids = [r for r, m in zip(ids, fin_mask) if m and r not in failures and g.competes(r)]
            part = _partition(fin_ids, run_tags, final, ep) if prim and d else None
            y = final.reindex(fin_ids)
            if part:  # different series / datasets: compare within a group (rank 1 = best of its group)
                grp = pd.Series({r: run_tags[r].get(part[0]) for r in fin_ids})
                y = (y * d).groupby(grp).rank(pct=True)
                part_rows.append((str(exp_id), part[0], part[1], round(part[2], 3)))
            imp = _safe(f"importance of experiment {exp_id}", lambda: importance(ep.loc[fin_ids], y), []) \
                if prim and d and len(ep.columns) else []
            order = [c for c, _, _ in imp] + [c for c in vary if c not in {c for c, _, _ in imp}]
            ranked = final.reindex(fin_ids).dropna().sort_values(ascending=d < 0) if d else pd.Series(dtype=float)
            if part:
                rank_of, ranked_n = {}, {}
                for _, gi in ranked.groupby(grp.reindex(ranked.index), sort=False):
                    for i, r in enumerate(gi.index):
                        rank_of[r], ranked_n[r] = i + 1, len(gi)
                best_id = None  # no experiment-wide best across groups
            else:
                rank_of = {r: i + 1 for i, r in enumerate(ranked.index)}
                ranked_n = {r: len(ranked) for r in ranked.index}
                best_id = ranked.index[0] if len(ranked) else None

            parents = {}
            exp_short = _exp_short(str(er["experiment_name"].iloc[0] or exp_id))
            structure = []
            for row, s in zip(er.to_dict("records"), sigs):
                rid = row["run_id"]
                if g.kind.get(rid) == "sweep":
                    text, info = _study_card(rid, idn, exp_short, row, g, er, prim, d, final, failures, sig_of)
                    card_rows.append((rid, alias[rid], text, n_tokens(text)))
                    structure.append(info)
                    continue
                par = row["parent_run_id"]
                if rid in g.chain_end:
                    lineage, diff = f"resumed as {idn.get(g.resumed_as[rid])}", []
                elif g.role(rid) == "repeat":
                    lineage, diff = f"child of {idn.get(g.parent[rid])}", []
                elif par and par in exp_of:
                    parents[rid] = par
                    lineage = f"parent {idn.get(par, par[:8])}"
                    if par in ep.index:
                        diff = config_diff(ep, rid, par, vary, order, ranges)
                    else:  # cross-experiment parent: any param may differ
                        two = _ptab(params_by_run, [rid, par])
                        diff = config_diff(two, rid, par, list(two.columns), order, ranges)
                elif par:
                    lineage, diff = f"parent {par[:8]} (not synced)", []
                elif best_id is None or not g.competes(rid):
                    lineage, diff = "", []
                elif rid == best_id:
                    lineage, diff = "best in exp", []
                else:
                    lineage = f"vs best {idn.get(best_id)}"
                    diff = config_diff(ep, rid, best_id, vary, order, ranges)
                if g.kind.get(rid) == "repeats":
                    lineage = (f"{len(g.children[rid])} child runs (seeds/folds)"
                               + (f", {prim} = {agg_note[rid]}" if rid in agg_note and fval(rid) is not None else "")
                               + ("; " + lineage if lineage else ""))
                fail = failures.get(rid)
                fi = feat_idx.get((rid, prim)) if prim else None
                note = _clean(row["note"])
                if rid in resume_notes:
                    note = resume_notes[rid] + (f"; {note}" if note else "")
                ci = CardInput(
                    alias=idn[rid], exp_short=exp_short, status=row["status"], lineage=lineage, diff=diff,
                    metric=prim if fi is not None else None,
                    final=fval(rid), best=fval(rid, "best"),
                    best_step=None if fval(rid, "best_step") is None else int(fval(rid, "best_step")),
                    rank=(f"#{rank_of[rid]}/{ranked_n[rid]}" + (f" in {part[0]}" if part else "")) if rid in rank_of else None,
                    tags=fmt_tags(s.tags, s.overfit_severity, fail[0] if fail else None, s.p_plateau_step, unit),
                    failure=fail[0] if fail else None, last_step=s.last_step, full_steps=full_n or None,
                    duration=s.duration, note=note, silent_s=s.silent_s, unit=unit,
                    n_steps=None if fi is None else int(feats.at[fi, "n_steps"]),
                    has_metrics=bool(by_run.get(rid)),
                )
                text, ntok = make_card(ci)
                card_rows.append((rid, alias[rid], text, ntok))

            roles_n = Counter(g.role(r) for r in ids)
            if roles_n.get("repeats"):
                structure.append(f"{roles_n['repeats']} runs with seed/fold children ({roles_n['repeat']} children, "
                                 "ranked by the parent)")
            if roles_n.get("segment"):
                structure.append(f"{roles_n['segment']} resumed segments merged into their continuation")
            orph = sum(1 for r in ids if r in g.orphans)
            if orph:
                structure.append(f"{orph} runs whose parent run is not synced")
            mem_ids = [r for r in ids if g.role(r) not in ("sweep", "segment", "repeat")]
            mem_runs = er[er["run_id"].isin(mem_ids)] if mem_ids else er
            tagmap = {s.run_id: s.tags for s in sigs if s.run_id in set(mem_runs["run_id"])}
            mem_fail = {r: f for r, f in failures.items()}
            summary = build_memory(str(er["experiment_name"].iloc[0] or exp_id), str(exp_id), mem_runs,
                                   ep.reindex(list(mem_runs["run_id"])).dropna(axis=1, how="all"), prim,
                                   final.where([g.competes(r) for r in final.index]), idn, mem_fail, tagmap, imp,
                                   parents, d=d, sweeps=mem_runs.set_index("run_id")["sweep_batch"],
                                   studies=structure, pruned=sum(1 for s in sigs if s.pruned),
                                   preempted=sum(1 for s in sigs if s.preempted),
                                   ambiguous=em.ambiguous, metrics=sorted(keys), warnings=em.warnings,
                                   partition=_partition_text(part, fin_ids, run_tags, final, d, ep, imp, idn)
                                   if part else None)
            mem_rows.append((str(exp_id), summary, n_tokens(summary), now))
            exp_stats.append((exp_id, len(ids), time.perf_counter() - te))

        _replace(con, "experiment_metrics", pd.DataFrame(
            metric_rows, columns=["experiment_id", "metric", "direction", "role", "reason", "n_runs"]))
        _replace(con, "run_groups", pd.DataFrame(g.rows(), columns=["run_id", "kind", "group_run_id", "n_children",
                                                                    "detail"]))
        _replace(con, "experiment_partitions", pd.DataFrame(part_rows, columns=["experiment_id", "tag", "n_values",
                                                                                "r2"]))
        _replace(con, "run_features", feats)
        _replace(con, "run_tags_derived", pd.DataFrame(tag_rows, columns=["run_id", "tag", "reason"]))
        _replace(con, "run_failures", pd.DataFrame(fail_rows, columns=["run_id", "failure_class", "evidence"]))
        _replace(con, "run_cards", pd.DataFrame(card_rows, columns=["run_id", "alias", "card", "n_tokens"]))
        _replace(con, "experiment_memory", pd.DataFrame(mem_rows, columns=["experiment_id", "summary", "n_tokens", "updated_at"]))
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    analysis_stats = write_analysis_tables(con)

    disc = build_discovery(con)
    ntok = [r[3] for r in card_rows]
    stats = {
        "runs": len(runs), "experiments": len(mem_rows), "seconds": round(time.perf_counter() - t0, 2),
        "card_tokens_mean": round(float(np.mean(ntok)), 1) if ntok else 0,
        "card_tokens_max": max(ntok, default=0), "card_tokens_min": min(ntok, default=0),
        "memory_tokens_max": max((r[2] for r in mem_rows), default=0),
        "failures": len(fail_rows), "tags": len(tag_rows), "groups": len(g.children), **analysis_stats, **disc,
    }
    if verbose:
        for e, n, dt in exp_stats:
            print(f"  exp {e}: {n} runs, {dt:.2f}s")
    return stats


def _safe(what: str, fn, default):
    """Run one optional digest step; on failure log a warning and return default instead of aborting."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - one bad step must not lose the whole digest
        log.warning("digest: %s failed, skipped: %s: %s", what, type(e).__name__, str(e)[:200])
        return default


def write_analysis_tables(con) -> dict:
    """run_wide, wide_columns, run_attributes and metric_families (after the main digest tables). Each is
    optional: a failure is logged and the server computes the table on the fly instead."""
    stats = _safe("wide run table", lambda: write_wide(con), {"wide_columns": 0, "attributes": 0})
    stats["metric_families"] = _safe("metric families", lambda: write_families(con), 0)
    return stats


def _exp_short(label: str) -> str:
    """Last path segment, cut to 14 chars; keeps the ` [short id]` sync adds to duplicate names."""
    m = re.fullmatch(r"(.*) \[(\w+)\]", label)
    base, sid = (m[1], m[2]) if m else (label, "")
    short = base.split("/")[-1][:14]
    return f"{short} {sid}" if sid else short


def _study_card(rid, idn, exp_short, row, g, er, prim, d, final, failures, sigs) -> tuple[str, str]:
    """Card for a sweep parent, plus its one-line summary for the experiment memory."""
    trials = g.children.get(rid, [])
    st = Counter(er.set_index("run_id").reindex(trials)["status"].dropna()) if trials else Counter()
    n_pruned = sum(1 for r in trials if sigs.get(r) is not None and sigs[r].pruned)
    n_fail = sum(1 for r in trials if r in failures)
    counts = ", ".join(f"{n} {k}" for k, n in st.most_common())
    n_failed_st = st.get("FAILED", 0)
    extra = "".join([f", {n_pruned} pruned" if n_pruned else "",
                     f", {n_fail} failed" if n_fail and n_fail != n_failed_st else ""])
    best_txt = ""
    if prim and d:
        f = final.reindex(trials).dropna()
        f = f[[r for r in f.index if r not in failures]]
        if len(f):
            b = f.idxmax() if d > 0 else f.idxmin()
            best_txt = f"best trial {idn.get(b)} {prim} {sig(f[b])}"
    head = f"{idn[rid]} [{exp_short}] | sweep parent of {len(trials)} trials ({counts}{extra})"
    body = " | ".join(x for x in [best_txt, row["status"]] if x)
    text = head + "\n" + body
    if n_tokens(text) > CARD_MAX:
        text = f"{idn[rid]} | sweep of {len(trials)} trials{extra}\n" + body
    info = f"sweep {idn[rid]} {len(trials)} trials" + (f", {best_txt}" if best_txt else "")
    return text, info


def _replace(con, table: str, df: pd.DataFrame) -> None:
    con.execute(f"DROP TABLE IF EXISTS {table}")
    con.execute(f"CREATE TABLE {table} ({DDL[table]})")
    if len(df):
        con.register("_digest_tmp", df)
        cols = ", ".join(df.columns)
        con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM _digest_tmp")
        con.unregister("_digest_tmp")
