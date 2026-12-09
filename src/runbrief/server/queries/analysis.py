"""effect (matched comparisons) and analyze (experiment report with importance)."""
from __future__ import annotations

import math
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from runbrief.digest import matching as M
from runbrief.digest.wide import attr_table, name_attributes
from runbrief.server.context import Ctx, ToolError
from runbrief.server.format import did_you_mean, fmt, fmt_param, n_tokens, table
from runbrief.server.limits import BUDGETS
from runbrief.server.queries.metricline import direction_of, metric_line

SMALL_N = 10  # below this many finished runs, analyze uses matched pairs instead of a forest
TOP_Q = 0.2  # PED-ANOVA top quantile


# --------------------------------------------------------------------------- shared data
def attributes(ctx: Ctx, exp: str) -> pd.DataFrame:
    """run x name-attribute table of one experiment (digest table, else mined now)."""
    er = ctx.exp_runs(exp)
    if ctx.has("run_attributes"):
        a = ctx.df("select run_id, experiment_id, attr, value from run_attributes "
                   "where run_id in (select unnest(?))", [list(er.index)])
    else:
        a = name_attributes(er["run_name"].to_dict(), er["experiment_id"].astype(str).to_dict())
    return attr_table(a)


def factors(ctx: Ctx, exp: str, ids) -> pd.DataFrame:
    ids = list(ids)
    p = ctx.params(ids).reindex(ids)
    return M.factor_table(p, attributes(ctx, exp).reindex(ids))


def label(col: str) -> str:
    return col[5:] + " (name)" if col.startswith("name:") else col


def short(col: str) -> str:
    return col[5:] if col.startswith("name:") else col


def scope(ctx: Ctx, exp: str, metric):
    """Finished competing runs of exp with a finite final metric: (metric, direction, y)."""
    m = ctx.metric_for(exp, metric)
    d = direction_of(ctx, exp, m)
    fin = ctx.candidates(exp, "FINISHED")
    y = ctx.features(m, fin.index)["final"].astype(float) if len(fin) else pd.Series(dtype=float)
    y = y[np.isfinite(y) & (y.abs() < 1e300)]
    return m, d, y


def _runs_label(ctx: Ctx, ids, width: int = 30) -> str:
    """`run name [r12]` (+k replicates averaged with it)."""
    ids = list(ids)
    return ctx.ident(ids[0], width) + (f" +{len(ids) - 1}" if len(ids) > 1 else "")


def _sign(x: float) -> str:
    return ("+" if x > 0 else "") + fmt(x)


def val(v) -> str:
    return "unset" if v == M.MISSING else fmt_param(v)


def _ignored(cols_reps, cols_der, ids, attr) -> list[str]:
    reps = list(dict.fromkeys(short(c) for c in cols_reps))
    der = list(dict.fromkeys(short(c) for c in cols_der))
    out = ([f"{', '.join(reps)} (replicates)"] if reps else [])
    if der:
        shown = ", ".join(der[:5]) + (f" +{len(der) - 5}" if len(der) > 5 else "")
        warn = "; many: matched runs may differ in more than this factor" if len(der) > 5 else ""
        out.append(f"{shown} (change only with {short(attr)}{warn})")
    if ids:
        out.append(f"{len(ids)} per-run id params")
    return out


# --------------------------------------------------------------------------- effect
def _boolify(X: pd.DataFrame, col: str, value: str) -> tuple[pd.DataFrame, str] | None:
    want = M.canon(value)
    if not (X[col] == want).any():
        return None
    X = X.copy()
    new = f"{short(col)}={value}"
    X[new] = np.where(X[col] == want, "yes", "no")
    return X.drop(columns=[col]), new


def _resolve(ctx: Ctx, exps, attribute) -> list[tuple[str, pd.DataFrame, str]]:
    out = []
    for e in exps:
        fin = ctx.candidates(e, "FINISHED")
        if len(fin) < 2:
            continue
        X = factors(ctx, e, fin.index)
        col, value = M.find_factor(X, attribute)
        if col is None:
            continue
        if value is not None:
            r = _boolify(X, col, value)
            if r is None:
                continue
            X, col = r
        out.append((e, X, col))
    return out


def _all_factor_names(ctx: Ctx, exps) -> list[str]:
    names = set()
    for e in exps:
        X = factors(ctx, e, ctx.candidates(e).index)
        names |= {short(c) for c in X.columns}
    return sorted(names)


def _contrast_lines(ctx: Ctx, c: M.Contrast, k: int) -> list[list[str]]:
    rows = []
    order = sorted(range(len(c.deltas)), key=lambda i: -abs(c.pairs[i][3] - c.pairs[i][2]))
    for i in order[:k]:
        lo_ids, hi_ids, a, b, diffs = c.pairs[i]
        also = ("; also " + ", ".join(f"{short(col)} {val(x)}→{val(z)}" for col, x, z in diffs[:3])
                if diffs else "")
        rows.append([_runs_label(ctx, lo_ids), fmt(a), _runs_label(ctx, hi_ids), fmt(b), _sign(b - a) + also])
    return rows


def _summary(deltas, sigmas, noise, ng, d: int) -> tuple[str, str]:
    """deltas are oriented (> 0 = better); the text shows raw differences."""
    o = np.array(deltas, float)
    raw = o * d
    v, q = M.verdict(list(o), list(sigmas))
    better = int((o > 0).sum())
    noise_txt = (f"replicate noise sd {fmt(noise)} ({ng} group{'s' if ng > 1 else ''})" if noise
                 else "no replicates (noise unknown)")
    s = (f"Δ mean {_sign(float(raw.mean()))}, median {_sign(float(np.median(raw)))}; "
         f"{better}/{len(o)} better; {noise_txt}")
    return s, f"{v} ({q})" if q else v


def _effect_block(ctx: Ctx, exp: str, X: pd.DataFrame, col: str, metric, k_pairs: int):
    m, d, y = scope(ctx, exp, metric)
    if not d:
        return [f"{exp}: direction of {m} unknown; pass metric=..."], [], False
    eff = M.effect(X, y, col, d)
    lines = [f"{exp} ({label(col)}; {eff.n_runs} finished runs; values "
             + ", ".join(val(v) for v in eff.values[:6]) + ("..." if len(eff.values) > 6 else "") + ")"]
    lines.append(metric_line(ctx, exp, m, y.index))
    ign = _ignored(eff.ignored_replicates, eff.ignored_derived, eff.ignored_ids, col)
    if ign:
        lines.append("ignored: " + "; ".join(ign))
    if not eff.contrasts:
        return lines + ["no comparable runs: every pair differs in more than 3 other factors."], [], False
    if not eff.exact:
        nd = len(eff.contrasts[0].pairs[0][4])
        lines.append(f"NO exact matches: nearest configs also differ in {nd} other factor(s), listed per pair; "
                     "the effect is confounded with them.")
    found = []
    for c in eff.contrasts[:3]:
        n = len(c.deltas)
        s, v = _summary(c.deltas, c.sigmas, eff.noise, eff.noise_groups, d)
        found.append((c, eff))
        if k_pairs < 0:  # minimal: one line per value pair
            lines.append(f"{val(c.lo)} → {val(c.hi)}: {n} pair{'s' if n > 1 else ''}, "
                         f"{int(sum(x > 0 for x in c.deltas))}/{n} better: {v}"
                         + ("" if eff.exact else ", confounded"))
            continue
        lines.append(f"{val(c.lo)} → {val(c.hi)}: {n} {'matched' if eff.exact else 'nearest'} "
                     f"pair{'s' if n > 1 else ''}")
        if k_pairs:
            lines += ["  " + r for r in table(["from", "value", "to", "value", "Δ"], _contrast_lines(ctx, c, k_pairs))]
        lines.append(f"  {s}")
        lines.append(f"  verdict {val(c.hi)} vs {val(c.lo)}: {v}" + ("" if eff.exact else ", confounded"))
    if len(eff.contrasts) > 3:
        lines.append(f"(+{len(eff.contrasts) - 3} more value pairs)")
    if eff.near:
        diffs = list(dict.fromkeys(short(c) for p in eff.near for c, _, _ in p[4]))
        nd = np.array([d * (p[3] - p[2]) for p in eff.near])
        lines.append(f"not counted: {len(eff.near)} nearest pair{'s' if len(eff.near) > 1 else ''} that also differ in "
                     f"{', '.join(diffs[:4])}: {int((nd > 0).sum())}/{len(nd)} better, Δ mean "
                     f"{_sign(float(np.mean([p[3] - p[2] for p in eff.near])))}")
    if eff.numeric and len(eff.contrasts) > 1:
        s, v = _summary(eff.deltas, eff.sigmas, eff.noise, eff.noise_groups, d)
        lines.append(f"increasing {short(col)} overall: {v}")
    return lines, found, True


def effect(ctx: Ctx, attribute, experiment=None, metric=None) -> str:
    if attribute is None or not str(attribute).strip():
        raise ToolError("Give an attribute: a param key, key=value, or a run-name token.")
    exps = [ctx.experiment(experiment)] if experiment not in (None, "") else ctx.experiments
    found = _resolve(ctx, exps, attribute)
    if not found:
        sug = did_you_mean(str(attribute).split("=")[0], _all_factor_names(ctx, exps))
        where = exps[0] if len(exps) == 1 else "any experiment"
        return (f"'{attribute}' is not a varying param or run-name attribute in {where}."
                + (f" Did you mean: {', '.join(sug)}?" if sug else "") + " Use analyze(experiment) to see factors.")
    head = [f"effect of '{attribute}' on the final metric (runs identical except for it), "
            f"{len(found)} experiment{'s' if len(found) > 1 else ''}"]
    m_arg = metric if len(found) == 1 else None
    blocks, verdicts, empty = [], [], []
    for e, X, c in found:
        try:
            full, cs, ok = _effect_block(ctx, e, X, c, m_arg, 5 if len(found) == 1 else 2)
            levels = [full] + ([_effect_block(ctx, e, X, c, m_arg, k)[0] for k in (0, -1)] if ok else [])
        except ToolError as err:
            full, cs, ok = [f"{e}: {err}"], [], False
            levels = [full]
        if ok or len(found) == 1:
            blocks.append(levels)
        else:
            empty.append(e)
        verdicts += [(e, cst, eff) for cst, eff in cs]
    if len(found) > 1:
        # signs only: metrics differ in scale across experiments
        d = [x for _, cst, _ in verdicts for x in cst.deltas]
        if d:
            better = sum(x > 0 for x in d)
            v, q = M.verdict(d, [float("nan")] * len(d))
            exact = all(eff.exact for _, _, eff in verdicts)
            ne = len({e for e, _, _ in verdicts})
            head.append(f"overall: {better}/{len(d)} pairs better across {ne} experiment{'s' if ne > 1 else ''}: "
                        f"{v} ({q})" + ("" if exact else "; includes nearest (confounded) pairs"))
    tail = [f"no comparable runs (all differ in >3 other factors, or no metric direction) in: {', '.join(empty)}"] if empty else []
    budget = BUDGETS["effect"] - 25

    def size(choice):
        return n_tokens("\n".join(head + [ln for b, k in zip(blocks, choice) for ln in b[k]] + tail))
    choice = [0] * len(blocks)
    for level in (1, 2):  # drop pair tables, then details, from the last experiment backwards
        for i in reversed(range(len(blocks))):
            if size(choice) <= budget:
                break
            choice[i] = min(level, len(blocks[i]) - 1)
    out = head[:]
    for i, (b, k) in enumerate(zip(blocks, choice)):
        if n_tokens("\n".join(out + b[k] + tail)) > budget:
            out.append(f"(+{len(blocks) - i} more experiments cut at token cap; pass experiment=...)")
            break
        out += b[k]
    return "\n".join(out + tail)


# --------------------------------------------------------------------------- analyze
def _encode(X: pd.DataFrame) -> pd.DataFrame:
    enc = {}
    for c in X.columns:
        num = M.as_number(X[c])
        if num is not None:
            num = num.where(np.isfinite(num) & (num.abs() < 1e30))  # inf / 1e308 params: treated as unset
            lo, hi = num.min(), num.max()
            enc[c] = num.fillna(lo - 1 - (hi - lo) if pd.notna(lo) else -1.0)
        else:
            enc[c] = pd.Series(pd.factorize(X[c], sort=True)[0], index=X.index).astype(float)
    return pd.DataFrame(enc, index=X.index)


def fanova(X: pd.DataFrame, y: pd.Series, seed: int = 0):
    """Main-effect variance shares from a small random forest (functional ANOVA on partial dependence).
    Returns (shares: dict col -> share, best value per col, oob r2)."""
    from sklearn.ensemble import RandomForestRegressor
    E = _encode(X)
    rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=2, max_features=0.7, random_state=seed,
                               n_jobs=1, oob_score=len(y) >= 12, bootstrap=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rf.fit(E.to_numpy(), y.to_numpy(float))
    oob = float(rf.oob_score_) if len(y) >= 12 else float("nan")
    A = E.to_numpy()
    if len(A) > 300:  # partial dependence on a row sample: cost stays bounded on large experiments
        A = A[np.random.default_rng(seed).choice(len(A), 300, replace=False)]
    total = float(np.var(rf.predict(A)))
    shares, best = {}, {}
    for j, c in enumerate(E.columns):
        vals = np.unique(A[:, j])
        if len(vals) > 12:
            vals = np.unique(np.quantile(A[:, j], np.linspace(0, 1, 12)))
            w = np.ones(len(vals)) / len(vals)
        else:
            w = np.array([(A[:, j] == v).mean() for v in vals])
        pd_ = []
        for v in vals:
            B = A.copy()
            B[:, j] = v
            pd_.append(float(rf.predict(B).mean()))
        pd_ = np.array(pd_)
        mu = float((w * pd_).sum())
        shares[c] = float((w * (pd_ - mu) ** 2).sum()) / total if total > 0 else 0.0
        best[c] = (vals, pd_)
    tot = sum(shares.values())
    if tot > 1:  # correlated factors: partial dependence double counts; keep shares a partition
        shares = {c: v / tot for c, v in shares.items()}
    return shares, best, oob


def _decode_best(X: pd.DataFrame, col: str, vals, pd_, d: int) -> str:
    i = int(np.argmax(pd_ * d))
    num = M.as_number(X[col])
    if num is None:
        codes = sorted(X[col].unique())
        v = codes[int(vals[i])] if 0 <= int(vals[i]) < len(codes) else "?"
        return f"best {val(v)}"
    lo, hi = num.min(), num.max()
    v = vals[i]
    if pd.notna(lo) and v < lo:
        return "best when unset"
    pos = "low" if i <= len(vals) // 3 else ("high" if i >= len(vals) - 1 - len(vals) // 3 else "middle")
    return f"best {pos} (~{fmt_param(v)})"


def ped_anova(X: pd.DataFrame, y: pd.Series, d: int, n_perm: int = 100) -> list[tuple[str, float, str]]:
    """What distinguishes the top-quantile runs (PED-ANOVA idea): Pearson divergence between each factor's
    distribution in the top runs and in all runs (numbers in 5 quantile bins). Only factors whose
    divergence beats 95% of random top sets of the same size are kept. [(col, share, text)] sorted."""
    n = len(y)
    k = max(3, int(math.ceil(TOP_Q * n)))
    if n < 2 * k:
        return []
    order = (y * d).sort_values(ascending=False).index
    top = order[:k]
    pos = {r: i for i, r in enumerate(X.index)}
    rng = np.random.default_rng(0)
    perms = [rng.choice(n, k, replace=False) for _ in range(n_perm)]
    res = []
    for c in X.columns:
        num = M.as_number(X[c])
        if num is not None and num.nunique() > 5:
            b = pd.qcut(num.rank(method="first"), 5, labels=False).astype("Int64").astype(str)
            b[num.isna()] = M.MISSING
        else:
            b = X[c]
        codes, uniq = pd.factorize(b)
        p_all = np.bincount(codes, minlength=len(uniq)) / n

        def div(idx):
            p_top = np.bincount(codes[idx], minlength=len(uniq)) / k
            return float((p_top ** 2 / p_all).sum() - 1)
        obs = div(np.array([pos[r] for r in top]))
        null = np.array([div(p) for p in perms])
        if obs <= np.quantile(null, 0.95):
            continue
        if num is not None:
            t = num[top].dropna()
            rg = (f"{fmt_param(t.min())}–{fmt_param(t.max())}" if t.min() != t.max() else fmt_param(t.min())) \
                if len(t) else "unset"
            all_rg = f"{fmt_param(num.min())}–{fmt_param(num.max())}" if num.min() != num.max() else fmt_param(num.min())
            set_top = f", set in {len(t)}/{k}" if len(t) < k else ""
            set_all = f", set in {int(num.notna().sum())}/{n}" if num.isna().any() else ""
            txt = f"top runs {rg}{set_top} (all {all_rg}{set_all})"
        else:
            v = X.loc[top, c].value_counts()
            share_all = (X[c] == v.index[0]).mean()
            txt = f"top runs {val(v.index[0])} {v.iloc[0]}/{k} (all {share_all:.0%})"
        res.append((c, obs - float(np.median(null)), txt))
    tot = sum(r[1] for r in res) or 1.0
    res = [(c, v / tot, t) for c, v, t in res]
    return sorted(res, key=lambda r: -r[1])


def _failures_line(ctx: Ctx, er: pd.DataFrame) -> str:
    f = ctx.failures(er.index)
    if f.empty:
        return "failures: none"
    cnt = f["failure_class"].value_counts()
    parts = []
    for cls, n in cnt.head(3).items():
        ex = ", ".join(ctx.ident(r, 24) for r in f.index[f["failure_class"] == cls][:1])
        parts.append(f"{cls} {n} ({ex})")
    more = f", +{len(cnt) - 3} other causes" if len(cnt) > 3 else ""
    return f"failures {len(f)}: " + ", ".join(parts) + more + f"; details: failures('{er['experiment_name'].iloc[0]}')"


def _curve_flags(ctx: Ctx, ids) -> str:
    tags = ctx.tags(ids)
    cnt = Counter(t.split("@")[0] for ts in tags.values() for t in ts)
    keep = [(t, n) for t, n in cnt.most_common() if t in ("overfit", "diverged", "still_improving", "plateau",
                                                        "unstable", "no_learning", "nonfinite_loss")]
    return ("curves: " + ", ".join(f"{t} {n}" for t, n in keep)) if keep else ""


def analyze(ctx: Ctx, experiment, metric=None) -> str:
    exp = ctx.experiment(experiment)
    er = ctx.exp_runs(exp)
    counts = er["status"].value_counts()
    lines = [f"{exp}: {len(er)} runs (" + ", ".join(f"{s} {int(n)}" for s, n in counts.items()) + ")",
             _failures_line(ctx, er)]
    m, d, y = scope(ctx, exp, metric)
    lines.append(metric_line(ctx, exp, m, y.index))
    if not d:
        lines.append(f"direction of {m} unknown: importance needs a direction; pass metric=...")
        return "\n".join(lines)
    if len(y) < 2:
        lines.append(f"only {len(y)} finished runs with a finite {m}: nothing to analyze.")
        return "\n".join(lines)
    X = factors(ctx, exp, y.index)
    ids = M.identifiers(X)
    X = X.drop(columns=ids)
    reps = M.replicates(X, y) if len(X.columns) else []
    Xf, names = M.merge_aliased(X.drop(columns=reps))
    best = y.idxmax() if d > 0 else y.idxmin()
    noise, ng = M.pooled_sd(y, M._groups(X, list(Xf.columns)))
    lines.append(f"best: {ctx.ident(best)} {m}={fmt(y[best])}; median {fmt(y.median())}"
                 + (f"; replicate noise sd {fmt(noise)} ({ng} group{'s' if ng > 1 else ''})" if noise else ""))
    ign = _ignored(reps, [], ids, "")

    def lab(c):
        return names.get(c, short(c))
    sections: list[list[list[str]]] = []  # each: alternative renderings, longest first
    if not len(Xf.columns):
        sections.append([["no varying params or name attributes: nothing explains the differences."]])
    elif len(y) < SMALL_N:
        rows = []
        for c in Xf.columns:
            eff = M.effect(X, y, c, d)
            if not eff.contrasts:
                rows.append([lab(c), "0", "-", "no comparable runs"])
                continue
            dd = eff.deltas
            v, q = M.verdict(dd, eff.sigmas)
            c0 = eff.contrasts[0]
            rows.append([lab(c), f"{len(dd)} {'exact' if eff.exact else 'nearest'}", _sign(float(np.mean(dd))),
                         f"{val(c0.hi)} vs {val(c0.lo)}: {v}"])
        rows.sort(key=lambda r: (r[1] == "0", -abs(float(r[2])) if r[2] != "-" else 0))
        head = f"{len(y)} finished runs (<{SMALL_N}): matched-pair effect per factor instead of importance"
        sections.append([[head] + table(["factor", "pairs", "mean Δ (+ better)", "verdict"], rows[:k])
                         + ([f"(+{len(rows) - k} more factors)"] if len(rows) > k else []) for k in (8, 5, 3)])
    else:
        cols = list(Xf.columns)
        if len(cols) > 40:  # most balanced factors first
            cols = sorted(cols, key=lambda c: -Xf[c].value_counts(normalize=True).iloc[1:].sum())[:40]
        shares, bestv, oob = fanova(Xf[cols], y)
        order = sorted(shares, key=lambda c: -shares[c])
        rel = "" if math.isnan(oob) else f", forest OOB R2 {oob:.2f}"
        head = [f"importance (main-effect variance share, random-forest fANOVA, {len(y)} runs{rel}):"]
        if not math.isnan(oob) and oob < 0.1:
            head.append("  low OOB R2: the params barely predict the metric; shares are unreliable.")
        rows = [[lab(c), f"{shares[c]:.2f}", _decode_best(Xf, c, *bestv[c], d)]
                for c in order if shares[c] >= 0.01]
        rest = max(1 - sum(shares.values()), 0)

        def imp(k):
            body = ["  " + r for r in table(["factor", "share", "effect"], rows[:k])] if rows else ["  none above 1%"]
            below = len(order) - min(k, len(rows))
            return head + body + [f"  interactions/unexplained {rest:.2f}"
                                  + (f"; +{below} factors below" if below else "")]
        sections.append([imp(k) for k in (6, 4, 2)])
        ped = ped_anova(Xf[cols], y, d)
        k_top = max(3, int(math.ceil(TOP_Q * len(y))))
        if ped:
            ph = f"top {k_top} runs vs all (PED-ANOVA, share of divergence beyond chance):"
            sections.append([[ph] + ["  " + r for r in table(["factor", "share", "where top runs sit"],
                                                            [[lab(c), f"{s_:.2f}", t] for c, s_, t in ped[:k]])]
                             for k in (4, 2)] + [[]])
        elif len(y) >= 2 * k_top:
            sections.append([[f"top {k_top} runs: no factor sets them apart beyond chance"]])
    tail = []
    if ign:
        tail.append("ignored: " + "; ".join(ign))
    cf = _curve_flags(ctx, er.index)
    if cf:
        tail.append(cf)
    tail.append("next: effect(factor, experiment) checks one factor with matched runs")
    choice = [0] * len(sections)

    def render():
        return "\n".join(lines + [ln for sec, k in zip(sections, choice) for ln in sec[k]] + tail)
    for i in reversed(range(len(sections))):
        while n_tokens(render()) > BUDGETS["analyze"] and choice[i] < len(sections[i]) - 1:
            choice[i] += 1
    return render()
