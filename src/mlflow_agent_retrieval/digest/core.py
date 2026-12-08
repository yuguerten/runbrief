"""`run_digest(con)`: recompute every derived table from the sync mirror, idempotently."""
from __future__ import annotations

import math
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .analysis import RunSignals, assign_tags, classify_failure, metric_roles, run_signals
from .cards import CardInput, config_diff, fmt_tags, make_card
from .features import compute_features, direction, split_curves
from .memory import build_memory, importance, numeric_cols, varying_params
from .fmt import n_tokens, pname, fmt_value

DDL = {
    "run_features": "run_id VARCHAR, metric VARCHAR, final DOUBLE, best DOUBLE, best_step BIGINT, "
                    "n_steps BIGINT, tail_slope DOUBLE, first_nonfinite_step BIGINT",
    "run_tags_derived": "run_id VARCHAR, tag VARCHAR, reason VARCHAR",
    "run_failures": "run_id VARCHAR PRIMARY KEY, failure_class VARCHAR, evidence VARCHAR",
    "run_cards": "run_id VARCHAR PRIMARY KEY, alias VARCHAR, card VARCHAR, n_tokens INTEGER",
    "experiment_memory": "experiment_id VARCHAR PRIMARY KEY, summary VARCHAR, n_tokens INTEGER, updated_at TIMESTAMP",
}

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
    return runs, params, tags, mh


def run_digest(con, verbose: bool = False) -> dict:
    """Recompute run_aliases (append-only), run_features, run_tags_derived, run_failures,
    run_cards and experiment_memory from runs/params/tags/metric_history. Returns stats."""
    t0 = time.perf_counter()
    runs, params, tags, mh = _load(con)
    for c in ("parent_run_id", "note", "error_type", "error_message", "experiment_name", "run_name"):
        if c not in runs.columns:
            runs[c] = None

    # tag fallbacks for fields the sync may not have denormalised
    tg = tags.pivot_table(index="run_id", columns="key", values="value", aggfunc="last") if len(tags) else pd.DataFrame()
    def from_tag(col, key):
        if key in tg.columns:
            fb = runs["run_id"].map(tg[key])
            vals = [(_clean(a) or _clean(b)) for a, b in zip(runs[col], fb)]
        else:
            vals = [_clean(a) for a in runs[col]]
        runs[col] = pd.Series(vals, index=runs.index, dtype=object)
    from_tag("parent_run_id", "lineage.parent")
    from_tag("note", "mlflow.note.content")
    from_tag("error_type", "error.type")
    from_tag("error_message", "error.message")
    runs["sweep_batch"] = runs["run_id"].map(tg["sweep.batch"]) if "sweep.batch" in tg.columns else None
    runs["status"] = runs["status"].fillna("UNKNOWN").astype(str).str.upper()
    runs["start_ms"] = [_ms(x) for x in runs["start_time"]]
    runs["end_ms"] = [_ms(x) for x in runs["end_time"]]

    con.execute("BEGIN TRANSACTION")
    try:
        alias = update_aliases(con, runs)

        ptab = (params.pivot_table(index="run_id", columns="key", values="value", aggfunc="last")
                if len(params) else pd.DataFrame(index=pd.Index([], name="run_id")))
        ptab = ptab.reindex(runs["run_id"])
        ptab.columns.name = None

        curves = split_curves(mh)
        by_run: dict[str, dict] = {}
        for (rid, key), c in curves.items():
            by_run.setdefault(rid, {})[key] = c
        feats = compute_features(curves)
        feat_idx = {(r, m): i for i, (r, m) in enumerate(zip(feats["run_id"], feats["metric"]))}

        ref_now = None
        if len(mh):
            ref_now = float(np.nanmax(mh["timestamp"].to_numpy(dtype=float)))
        ends = [e for e in runs["end_ms"] if e is not None]
        if ends:
            ref_now = max(ref_now or 0.0, max(ends))

        tag_rows, fail_rows, card_rows, mem_rows = [], [], [], []
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        all_sigs: dict[str, RunSignals] = {}
        exp_stats = []

        for exp_id, er in runs.groupby("experiment_id", sort=True, dropna=False):
            te = time.perf_counter()
            er = er.reset_index(drop=True)
            ids = list(er["run_id"])
            keys = {k for r in ids for k in by_run.get(r, {})}
            roles = metric_roles(keys)
            scales = {}
            for k in keys:
                if direction(k) > 0:
                    vals = np.concatenate([by_run[r][k][1] for r in ids if k in by_run.get(r, {})])
                    vals = vals[np.isfinite(vals)]
                    scales[k] = 100.0 if len(vals) and vals.max() > 1.5 else 1.0
            sigs = []
            for row in er.to_dict("records"):
                s = run_signals(row, by_run.get(row["run_id"], {}), roles, scales)
                if s.last_activity_ms is None and pd.notna(row.get("last_update_time")):
                    s.last_activity_ms = float(row["last_update_time"])
                sigs.append(s)
            assign_tags(sigs, ref_now)
            n_sib = [s.n_steps for s in sigs if s.n_steps > 0]
            full_n = int(np.median(n_sib)) if len(n_sib) >= 3 else (max(n_sib) if n_sib else 0)

            ep = ptab.loc[ids]
            vary = varying_params(ep)
            nums = numeric_cols(ep[vary]) if vary else {}
            pq = {c: x.rank(pct=True) for c, x in nums.items() if _MEM_PARAM.search(c)}
            ranges = {c: (float(x.min()), float(x.max())) for c, x in nums.items() if x.notna().any()}

            # final primary metric per run
            prim = roles.primary
            d = direction(prim) if prim else 1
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
                f = classify_failure(s, row, hint, full_n)
                if f:
                    failures[row["run_id"]] = f
                    fail_rows.append((row["run_id"], f[0], f[1]))
                for t in s.tags:
                    tag_rows.append((row["run_id"], t, s.reasons.get(t.split("@")[0])))
                all_sigs[row["run_id"]] = s

            # importance on FINISHED runs (healthy final values only)
            fin_mask = (er["status"] == "FINISHED").to_numpy() & final.reindex(ids).notna().to_numpy()
            fin_ids = [r for r, m in zip(ids, fin_mask) if m and r not in failures]
            imp = importance(ep.loc[fin_ids], final.reindex(fin_ids)) if prim else []
            order = [c for c, _, _ in imp] + [c for c in vary if c not in {c for c, _, _ in imp}]

            ranked = final.reindex(fin_ids).dropna().sort_values(ascending=d < 0)
            rank_of = {r: i + 1 for i, r in enumerate(ranked.index)}
            best_id = ranked.index[0] if len(ranked) else None

            parents = {}
            exp_short = str(er["experiment_name"].iloc[0] or exp_id).split("/")[-1][:14]
            for row, s in zip(er.to_dict("records"), sigs):
                rid = row["run_id"]
                par = row["parent_run_id"]
                if par and par in ptab.index:
                    parents[rid] = par
                    lineage = f"parent {alias.get(par, par[:8])}"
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
                    lineage = f"vs best {alias.get(best_id)}"
                    diff = config_diff(ptab, rid, best_id, vary, order, ranges)
                fail = failures.get(rid)
                fi = feat_idx.get((rid, prim)) if prim else None
                ci = CardInput(
                    alias=alias[rid], exp_short=exp_short, status=row["status"], lineage=lineage, diff=diff,
                    metric=prim if fi is not None else None,
                    final=fval(rid), best=fval(rid, "best"),
                    best_step=None if fval(rid, "best_step") is None else int(fval(rid, "best_step")),
                    rank=f"#{rank_of[rid]}/{len(ranked)}" if rid in rank_of else None,
                    tags=fmt_tags(s.tags, s.overfit_severity, fail[0] if fail else None, s.p_plateau_step),
                    failure=fail[0] if fail else None, last_step=s.last_step, full_steps=full_n or None,
                    duration=s.duration, note=row["note"], silent_s=s.silent_s,
                )
                text, ntok = make_card(ci)
                card_rows.append((rid, alias[rid], text, ntok))

            tagmap = {s.run_id: s.tags for s in sigs}
            summary = build_memory(str(er["experiment_name"].iloc[0] or exp_id), str(exp_id), er, ep, prim,
                                   final, alias, failures, tagmap, imp, parents, d=d,
                                   sweeps=er.set_index("run_id")["sweep_batch"])
            mem_rows.append((str(exp_id), summary, n_tokens(summary), now))
            exp_stats.append((exp_id, len(ids), time.perf_counter() - te))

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
        "failures": len(fail_rows), "tags": len(tag_rows),
    }
    if verbose:
        for e, n, dt in exp_stats:
            print(f"  exp {e}: {n} runs, {dt:.2f}s")
    return stats


def _replace(con, table: str, df: pd.DataFrame) -> None:
    con.execute(f"DROP TABLE IF EXISTS {table}")
    con.execute(f"CREATE TABLE {table} ({DDL[table]})")
    if len(df):
        con.register("_digest_tmp", df)
        cols = ", ".join(df.columns)
        con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM _digest_tmp")
        con.unregister("_digest_tmp")
