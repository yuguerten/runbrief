"""Noise estimate for one-seed experiments (used by compare and what_matters)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from runbrief.digest.groups import REPEAT_PARAM
from runbrief.server.context import Ctx
from runbrief.server.format import fmt
from runbrief.server.limits import MAX_NOISE_RUNS
from runbrief.server.params import typed, varying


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

    Runs usually have one seed per config. Exact duplicate configs give true seed noise; otherwise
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
