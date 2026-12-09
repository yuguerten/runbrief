"""Experiment-level memory (`experiment_memory`): a <=300 token briefing per experiment."""
from __future__ import annotations

import math
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from .fmt import fmt_value, n_tokens, pname, sig
from .metrics import fmt_metric_list

MEMORY_BUDGET = 300


def varying_params(ptab: pd.DataFrame) -> list[str]:
    """Columns of a run x param string table whose value differs across runs (missing counts)."""
    out = []
    for c in ptab.columns:
        if ptab[c].fillna("\0").nunique() > 1:
            out.append(c)
    return out


def numeric_cols(ptab: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    for c in ptab.columns:
        x = pd.to_numeric(ptab[c], errors="coerce")
        if x.notna().sum() >= max(1, 0.9 * ptab[c].notna().sum()):
            out[c] = x
    return out


def importance(ptab: pd.DataFrame, y: pd.Series, seed: int = 0,
               min_oob_r2: float = 0.05) -> list[tuple[str, float, int]]:
    """Permutation importance of a small random forest: [(param, share, sign of spearman rho)].
    Empty when the forest cannot predict y out of bag (R2 < min_oob_r2, checked from 30 runs, below
    that OOB is too noisy): shares of an importance that explains nothing would rank noise (e.g.
    within-series ranks that no param moves)."""
    from scipy.stats import spearmanr
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance

    cols = varying_params(ptab)
    y = y.astype(float)
    ok = y.notna() & np.isfinite(y) & (y.abs() < 1e30)  # inf, NaN and sqlite's 1e308 "inf" never reach sklearn
    if len(cols) == 0 or ok.sum() < 8:
        return []
    X = pd.DataFrame(index=ptab.index)
    nums = numeric_cols(ptab[cols])
    for c in cols:
        if c in nums:
            x = nums[c].where(np.isfinite(nums[c]) & (nums[c].abs() < 1e30))  # inf / 1e308 params: unset
            X[c] = x.fillna(x.median() if x.notna().any() else 0.0)
        else:
            X[c] = ptab[c].fillna("∅").astype("category").cat.codes
    X, yy = X[ok].to_numpy(float), y[ok].to_numpy(float)
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, max_features=0.6,
                               random_state=seed, n_jobs=1, oob_score=True)
    rf.fit(X, yy)
    if len(yy) >= 30 and not rf.oob_score_ >= min_oob_r2:
        return []
    pi = permutation_importance(rf, X, yy, n_repeats=5, random_state=seed, n_jobs=1)
    imp = np.clip(pi.importances_mean, 0, None)
    tot = imp.sum() or 1.0
    out = []
    for j, c in enumerate(cols):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho = spearmanr(X[:, j], yy).statistic if c in nums else float("nan")
        sgn = 0 if not math.isfinite(rho) or abs(rho) < 0.2 else (1 if rho > 0 else -1)
        out.append((c, float(imp[j] / tot), sgn))
    out.sort(key=lambda t: -t[1])
    return out


def failure_pattern(ptab: pd.DataFrame, failed: list[str], others: list[str]) -> str | None:
    """Find a one-sided param threshold shared by all failed runs and rare among the others."""
    if len(failed) < 3 or not others:
        return None
    nums = numeric_cols(ptab[varying_params(ptab)]) if len(ptab.columns) else {}
    best = None
    for c, x in nums.items():
        xf, xo = x.reindex(failed).dropna(), x.reindex(others).dropna()
        if len(xf) < len(failed) or xo.empty:
            continue
        for op, thr, frac in ((">=", xf.min(), (xo >= xf.min()).mean()), ("<=", xf.max(), (xo <= xf.max()).mean())):
            if best is None or frac < best[3]:
                best = (c, op, thr, frac)
    for c in ptab.columns:
        if c in nums:
            continue
        vf = ptab[c].reindex(failed)
        if vf.nunique(dropna=False) == 1 and vf.notna().all():  # "param unset" is not a pattern
            v = vf.iloc[0]
            frac = float((ptab[c].reindex(others) == v).mean())
            if best is None or frac < best[3]:
                best = (c, "=", v, frac)
    if best is None or best[3] > 0.15:
        return None
    c, op, thr, frac = best
    return f"all {pname(c)} {op} {fmt_value(thr)} ({frac * 100:.0f}% of others)"


def explored(ptab: pd.DataFrame, top_ids: list[str], imp_order: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Return (ranges, barely_varied, open_directions)."""
    cols = varying_params(ptab)
    nums = numeric_cols(ptab[cols]) if cols else {}
    ranges, barely, opened = [], [], []
    order = [c for c in imp_order if c in cols] + [c for c in cols if c not in imp_order]
    for c in order:
        if c in nums:
            x = nums[c].dropna()
            lo, hi = float(x.min()), float(x.max())
            narrow = (lo > 0 and hi / lo < 1.3) or (x.std() < 0.05 * abs(x.mean()) if x.mean() else False)
            if narrow:
                barely.append(f"{pname(c)} {fmt_value(lo)}..{fmt_value(hi)}")
                continue
            ranges.append(f"{pname(c)} {fmt_value(lo)}..{fmt_value(hi)}")
            # where do the top runs sit?
            if c in imp_order[:4] and len(top_ids) >= 4 and len(x) >= 10:
                q = x.rank(pct=True)
                tq = q.reindex(top_ids).dropna()
                if len(tq) >= 4:
                    if (tq >= 0.8).mean() >= 0.75:
                        opened.append(f"top runs at high {pname(c)}: try > {fmt_value(hi)}")
                    elif (tq <= 0.2).mean() >= 0.75:
                        opened.append(f"top runs at low {pname(c)}: try < {fmt_value(lo)}")
            # largest unexplored gap (log scale for positive wide ranges)
            discrete = bool((x == x.round()).all()) and x.nunique() <= 12
            if len(x) >= 10 and c in imp_order[:4] and not discrete:
                logsc = lo > 0 and hi / lo > 20
                xs = np.sort(np.log10(x.to_numpy()) if logsc else x.to_numpy())
                gaps = np.diff(xs)
                if len(gaps) and xs[-1] > xs[0]:
                    j = int(np.argmax(gaps))
                    if gaps[j] > 0.25 * (xs[-1] - xs[0]):
                        a, b = xs[j], xs[j + 1]
                        if logsc:
                            a, b = 10 ** a, 10 ** b
                        opened.append(f"no runs with {pname(c)} in {fmt_value(a)}..{fmt_value(b)}")
        else:
            vc = ptab[c].fillna("∅").value_counts()
            if vc.iloc[0] / vc.sum() > 0.9:
                barely.append(f"{pname(c)} mostly {fmt_value(vc.index[0])}")
            else:
                ranges.append(f"{pname(c)} {{{','.join(fmt_value(v) for v in vc.index[:4])}}}")
    return ranges, barely, opened


def build_memory(exp_name: str, exp_id: str, runs: pd.DataFrame, ptab: pd.DataFrame, primary: str | None,
                 final: pd.Series, alias: dict[str, str], failures: dict[str, tuple[str, str]],
                 tags: dict[str, list[str]], imp: list[tuple[str, float, int]], parents: dict[str, str],
                 d: int = 1, sweeps: pd.Series | None = None, studies: list[str] | None = None,
                 pruned: int = 0, preempted: int = 0, ambiguous: list[str] | None = None,
                 metrics: list[str] | None = None, partition: str | None = None,
                 warnings: list[str] | None = None) -> str:
    """All inputs restricted to this experiment's runs. `final` = final primary metric per run_id.
    `alias` maps run_id -> identity string (`run_name [r12]`); `d` is the primary's direction."""
    lines: list[tuple[int, str]] = []  # (priority: lower = keep longer, text)
    st = Counter(runs["status"].fillna("UNKNOWN"))
    lines.append((0, f"{exp_name}: {len(runs)} runs (" + ", ".join(f"{n} {k}" for k, n in st.most_common()) + ")"))
    dtxt = {1: "higher is better", -1: "lower is better"}.get(d, "direction unknown")
    if not primary and ambiguous:
        lines.append((0, f"no single primary metric; evals: {fmt_metric_list(ambiguous, 6)} "
                         "(pass metric=..., or set experiment tag runbrief.primary_metric)"))
    elif not primary:
        lines.append((0, "primary metric: none inferred (set experiment tag runbrief.primary_metric)"))
    if warnings:
        lines.append((0, "WARNING " + "; ".join(warnings[:2]) + (f" (+{len(warnings) - 2} more)" if len(warnings) > 2 else "")))
    late: list[tuple[int, str]] = []  # rendered after best / importance / failures
    if studies:
        late.append((1, "structure: " + "; ".join(studies[:3]) + (f" (+{len(studies) - 3} more)" if len(studies) > 3 else "")))
    if metrics and len(metrics) > 12:
        late.append((4, f"metrics ({len(metrics)}): " + fmt_metric_list(metrics, 8)))
    if preempted:
        late.append((2, f"preempted: {preempted} run{'s' if preempted > 1 else ''} (infrastructure, not model failures)"))
    if pruned:
        late.append((2, f"pruned by tuner: {pruned} run{'s' if pruned > 1 else ''} (intended early stops, not failures)"))

    vary = varying_params(ptab)
    fin_ids = [r for r in runs.loc[runs["status"] == "FINISHED", "run_id"] if pd.notna(final.get(r))]
    if d == 0:
        fin_ids = []  # no ranking without a direction
    pm = primary or "metric"
    top_ids: list[str] = []
    if partition:
        lines.append((0, partition))
    elif fin_ids:
        f = final.reindex(fin_ids).astype(float).sort_values(ascending=d < 0)
        b = f.index[0]
        irank = {c: i for i, (c, _, _) in enumerate(imp)}
        shown_c = sorted((c for c in vary if c in ptab.columns), key=lambda c: irank.get(c, len(irank)))
        cfg = ", ".join(f"{pname(c)} {fmt_value(ptab.at[b, c])}" for c in shown_c[:6]) + \
            (f" +{len(shown_c) - 6} more" if len(shown_c) > 6 else "")
        lines.append((0, f"best {alias.get(b, b)} {pm} {sig(f.iloc[0])} ({dtxt}; {cfg}); "
                         f"median {sig(f.median())} over {len(f)} FINISHED"))
        top_ids = list(f.index[: max(5, len(f) // 10)])  # top 10% (at least 5)
    elif not primary:
        pass  # already said: no primary metric
    elif primary and d == 0:
        lines.append((0, f"primary metric {pm}: direction unknown, no ranking (set tag runbrief.direction)"))
    else:
        lines.append((0, f"no FINISHED run with a finite {pm}" + (f" ({dtxt})" if primary else "")))
        top_ids = []

    if imp:
        parts = []
        nums = numeric_cols(ptab[[c for c, _, _ in imp[:3]]])
        for c, share, sgn in imp[:3]:
            # sgn is the sign of rho(param, y); y is the metric itself (or a within-group rank where higher
            # is better), so for a lower-is-better metric the sign flips
            hint = {1: ", higher better", -1: ", lower better"}.get(sgn * (1 if partition else (d or 1)), "")
            if c in nums and len(top_ids) >= 3:
                x = nums[c].reindex(top_ids).dropna()
                if len(x):
                    hint += f", top10% {fmt_value(x.min())}..{fmt_value(x.max())}"
            parts.append(f"{pname(c)} {share:.2f}{hint}")
        on = f"within-group rank of {pm}" if partition else f"final {pm}"
        lines.append((1, f"importance (RF permutation on {on}): " + "; ".join(parts)))

    if failures:
        byc: dict[str, list[str]] = {}
        for r, (cls, _) in failures.items():
            byc.setdefault(cls, []).append(r)
        ok_ids = [r for r in runs["run_id"] if r not in failures]
        parts = []
        for cls, rs in sorted(byc.items(), key=lambda kv: -len(kv[1])):
            pat = failure_pattern(ptab, rs, ok_ids)
            ex = alias.get(rs[0], rs[0]) if len(rs) == 1 else f"e.g. {alias.get(rs[0], rs[0])}"
            parts.append(f"{len(rs)} {cls} [{ex}]" + (f": {pat}" if pat else ""))
        lines.append((1, "failures: " + "; ".join(parts)))

    lines += late
    tc = Counter(t for ts in tags.values() for t in ts)
    if tc:
        lines.append((3, "shapes: " + ", ".join(f"{n} {k}" for k, n in tc.most_common(7))))

    if parents:
        beat = sum(1 for c, p in parents.items() if pd.notna(final.get(c)) and pd.notna(final.get(p))
                   and final[c] * d > final[p] * d)
        lines.append((3, f"lineage: {len(parents)} child runs, {beat} beat their parent"))

    if sweeps is not None and sweeps.notna().any():
        sb = sweeps.dropna()
        line = f"sweeps: {sb.nunique()} batches"
        if fin_ids and not partition:
            bb = sweeps.get(f.index[0])
            if bb is not None and pd.notna(bb):
                line += f"; best run from batch {bb}"
            per = final.reindex(fin_ids).groupby(sweeps.reindex(fin_ids)).max()
            if len(per) >= 3:
                key = lambda x: pd.to_numeric(pd.Series([x]), errors="coerce").iloc[0]
                order_b = sorted(per.index, key=lambda x: (key(x) if pd.notna(key(x)) else float("inf"), str(x)))
                last = per[order_b[-3:]]
                line += f"; last 3 batches best {', '.join(sig(v) for v in last)}"
        lines.append((3, line))

    rng, barely, opened = explored(ptab, top_ids, [c for c, _, _ in imp])
    if rng:
        lines.append((1, "explored: " + "; ".join(rng[:4]) + (f" (+{len(rng) - 4} more)" if len(rng) > 4 else "")))
    if barely:
        lines.append((2, "barely varied: " + "; ".join(barely)))
    if opened:
        lines.append((1, "open: " + "; ".join(opened[:4])))
    fixed = [c for c in ptab.columns if c not in vary]
    if fixed:
        shown = ", ".join(f"{pname(c)}={fmt_value(ptab[c].iloc[0])}" for c in fixed[:4])
        more = f" (+{len(fixed) - 4} more)" if len(fixed) > 4 else ""
        lines.append((5, f"fixed: {shown}{more}"))

    def render(ls):
        return "\n".join(t for _, t in ls)

    text = render(lines)
    while n_tokens(text) > MEMORY_BUDGET and len(lines) > 1:
        worst = max(range(len(lines)), key=lambda i: (lines[i][0], i))
        lines.pop(worst)
        text = render(lines)
    if n_tokens(text) > MEMORY_BUDGET:  # last resort: hard truncate
        while n_tokens(text + "…") > MEMORY_BUDGET:
            text = text[: int(len(text) * 0.95)]
        text += "…"
    return text
