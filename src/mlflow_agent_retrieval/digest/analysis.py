"""Shape tags (`run_tags_derived`) and failure classification (`run_failures`).

Every rule is deterministic and produces a human-readable reason, so the card / evidence
string can say *why* a tag was assigned. Accuracy-like metrics are normalised to [0, 1]
(LCBench accuracies are in percent) before absolute thresholds are applied; thresholds that
depend on "what is normal" are taken relative to sibling runs in the same experiment.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import slope, tail_window
from .metrics import ExperimentMetrics, family_rank, infer_metrics, parse_name
from .fmt import fmt_duration, sig

# ---------------------------------------------------------------------------- metric roles


@dataclass
class Roles:
    primary: str | None  # the experiment's primary metric (any direction)
    val_loss: str | None  # lower-is-better validation metric (may be the primary itself)
    train_acc: str | None  # train counterpart of a higher-is-better primary
    train_loss: str | None  # lower-is-better train metric
    val_alt: str | None = None  # secondary higher-is-better validation metric (balanced accuracy)
    dirs: dict = field(default_factory=dict)  # metric -> +1 / -1 / 0
    splits: dict = field(default_factory=dict)  # metric -> validation / train / test / None

    def d(self, metric: str | None) -> int:
        return self.dirs.get(metric, 0) if metric else 0


def metric_roles(keys: set[str], em: ExperimentMetrics | None = None) -> Roles:
    """Pick the curves used by the shape rules from per-experiment metric semantics."""
    if em is None:
        em = infer_metrics({"_": set(keys)})
    keys = set(keys) & set(em.infos) if em.infos else set(keys)
    dirs = {k: em.d(k) for k in keys}
    splits = {k: em.split(k) for k in keys}
    role = {k: (em.infos[k].role if k in em.infos else None) for k in keys}
    prim = em.primary if em.primary in keys else None
    base = lambda k: parse_name(k).base

    def pick(pred, prefer=None):
        c = [k for k in keys if pred(k)]
        if not c:
            return None
        return min(c, key=lambda k: (0 if prefer and prefer(k) else 1, family_rank(k), len(k), k))
    lossy = lambda k: family_rank(k) >= family_rank("val_logloss")  # loss/logloss/error families
    val_loss = pick(lambda k: splits[k] == "validation" and dirs[k] < 0 and k != prim, lossy)
    if val_loss is None and prim and dirs.get(prim, 0) < 0 and splits.get(prim) == "validation":
        val_loss = prim
    train_acc = None
    if prim and dirs[prim] > 0:
        train_acc = pick(lambda k: role[k] == "train" and dirs[k] > 0 and "balanced" not in k.lower(),
                         lambda k: base(k) == base(prim))
    train_loss = pick(lambda k: role[k] == "train" and dirs[k] < 0,
                      lambda k: (prim is not None and base(k) == base(prim)) or k.lower() == "loss")
    val_alt = pick(lambda k: splits[k] == "validation" and dirs[k] > 0 and k != prim)
    return Roles(prim, val_loss, train_acc, train_loss, val_alt, dirs, splits)


# ---------------------------------------------------------------------------- per-run signals


@dataclass
class RunSignals:
    run_id: str
    experiment_id: str
    status: str
    n_steps: int = 0  # logged points of the reference curve (after downsampling)
    last_step: int | None = None
    span: int = 0  # last_step + 1: progress in steps, independent of the logging interval
    first_nonfinite: tuple[str, int] | None = None  # (metric, step): serious (val metrics / unrecovered)
    transient_nonfinite: tuple[str, int] | None = None  # train-only non-finite values the run recovered from
    # primary (normalised to fraction when accuracy-like, sign so that higher = better)
    p_gain: float = float("nan")  # best - first
    alt_gain: float = float("nan")  # same for the secondary val metric
    vl_gain_rel: float = float("nan")  # relative drop of val loss from its first value to its min
    p_tail_gain: float = float("nan")  # slope * tail span (higher = better)
    p_best_step: int | None = None
    p_plateau_step: int | None = None
    p_final: float = float("nan")  # tail mean of the normalised primary (higher = better)
    p_rough: float = float("nan")  # residual std around a rolling median
    p_drop_from_best: float = float("nan")
    # overfitting signals
    vl_rise_rel: float = float("nan")  # (final - min) / (first - min) of val loss
    vl_min_step: int | None = None
    gap_growth: float = float("nan")  # train-val accuracy gap growth (fraction)
    # divergence
    train_loss_ratio: float = float("nan")  # final / first train loss
    # timing (seconds)
    duration: float | None = None
    epoch_interval: float | None = None
    last_activity_ms: float | None = None
    silent_s: float | None = None  # RUNNING runs: seconds since the last logged point
    tags: list[str] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)
    overfit_severity: str | None = None
    eval_drops: list = field(default_factory=list)  # (metric, best, final, best_step) for other eval curves
    pruned: str | None = None  # evidence when a tuner pruned this run (intended early stop)
    preempted: str | None = None  # evidence of an infrastructure preemption (not a model failure)
    segment_of: str | None = None  # set when a later run resumed this one (one logical training)


def _norm(values: np.ndarray, scale: float, d: int) -> np.ndarray:
    return values / scale * (1 if d >= 0 else -1)


def _rolling_median(v: np.ndarray, w: int = 5) -> np.ndarray:
    return pd.Series(v).rolling(w, center=True, min_periods=1).median().to_numpy()


def run_signals(run: dict, curves: dict, roles: Roles, scales: dict[str, float]) -> RunSignals:
    rid = run["run_id"]
    sig_ = RunSignals(rid, run["experiment_id"], run["status"] or "UNKNOWN")
    mine = curves  # metric key -> (steps, values, timestamps) for this run only
    if not mine:
        return sig_
    # the reference curve: the primary, else the longest training-time curve (metrics logged "by horizon" /
    # "by class" use the step as an index, not as training progress)
    timed = {k: c for k, c in mine.items() if not re.search(r"_by_|by_horizon|per_(class|horizon|layer)", k, re.I)}
    ref = mine.get(roles.primary) or max((timed or mine).values(), key=lambda c: len(c[0]))
    sig_.n_steps = len(ref[0])
    sig_.last_step = int(ref[0][-1]) if len(ref[0]) else None
    sig_.span = (sig_.last_step + 1) if sig_.last_step is not None and sig_.last_step >= 0 else sig_.n_steps
    # first non-finite value across all metrics
    # "serious" = in a validation metric / the primary, or still non-finite at the last step;
    # a train loss that briefly hits inf and recovers (happens in real LCBench runs) is only transient
    nf, nf_tr = [], []
    for k, (s, v, _) in mine.items():
        bad = np.flatnonzero(~np.isfinite(v))
        if len(bad):
            serious = k == roles.primary or roles.splits.get(k) == "validation" or not np.isfinite(v[-1])
            (nf if serious else nf_tr).append((int(s[bad[0]]), k))
    if nf:
        st, k = min(nf)
        sig_.first_nonfinite = (k, st)
    if nf_tr:
        st, k = min(nf_tr)
        sig_.transient_nonfinite = (k, st)
    # timing
    ts = np.concatenate([c[2] for c in mine.values()])
    ts = ts[np.isfinite(ts)]
    if len(ts):
        sig_.last_activity_ms = float(ts.max())
    s, v, t = ref
    if len(t) >= 3:
        dt = np.diff(t[np.isfinite(t)])
        dt = dt[dt > 0]
        if len(dt):
            sig_.epoch_interval = float(np.median(dt)) / 1000.0

    # ---- primary curve
    if roles.primary in mine and roles.d(roles.primary) != 0:
        s, v, _ = mine[roles.primary]
        d = roles.d(roles.primary)
        ok = np.isfinite(v)
        s, v = s[ok].astype(float), _norm(v[ok], scales.get(roles.primary, 1.0), d)
        if len(v) >= 2:
            ib = int(np.argmax(v))
            sig_.p_best_step = int(s[ib])
            sig_.p_gain = float(v[ib] - v[0])
            sig_.p_final = float(np.mean(v[-tail_window(len(v)):]))
            sig_.p_drop_from_best = float(v[ib] - sig_.p_final)
            tol = max(0.002, 0.02 * max(sig_.p_gain, 0.0))
            reach = np.flatnonzero(v >= v[ib] - tol)
            sig_.p_plateau_step = int(s[reach[0]])
        if len(v) >= 4:
            w = tail_window(len(v))
            sl = slope(s[-w:], v[-w:])
            sig_.p_tail_gain = sl * float(s[-1] - s[-w]) if math.isfinite(sl) else float("nan")
        if len(v) >= 15:
            skip = max(1, len(v) // 10)
            vv = v[skip:]
            # interior points only: edge windows of a rolling median are biased on steep curves
            sig_.p_rough = float(np.std((vv - _rolling_median(vv))[2:-2]))

    if roles.val_alt in mine:
        v = mine[roles.val_alt][1]
        v = _norm(v[np.isfinite(v)], scales.get(roles.val_alt, 1.0), 1)
        if len(v) >= 2:
            sig_.alt_gain = float(v.max() - v[0])

    # ---- other validation metrics (one per eval set) that fell clearly after their best
    used = {roles.primary, roles.val_loss, roles.val_alt}
    for k, (st_, v_, _) in mine.items():
        dk = roles.d(k)
        if k in used or dk == 0 or roles.splits.get(k) != "validation":
            continue
        ok = np.isfinite(v_)
        st_, v_ = st_[ok], v_[ok]
        if len(v_) < 5:
            continue
        g = v_ * dk
        ib = int(np.argmax(g))
        tail = float(np.mean(g[-tail_window(len(g)):]))
        span = float(st_[-1] - st_[0]) or 1.0
        rel = (g[ib] - tail) / max(abs(g[ib]), 1e-12)
        if rel > 0.03 and (st_[ib] - st_[0]) < 0.7 * span and ib >= 2:
            sig_.eval_drops.append((k, float(v_[ib]), float(np.mean(v_[-tail_window(len(v_)):])), int(st_[ib])))

    # ---- val loss rising after its minimum
    if roles.val_loss in mine:
        s, v, _ = mine[roles.val_loss]
        ok = np.isfinite(v)
        s, v = s[ok], v[ok]
        if len(v) >= 5:
            im = int(np.argmin(v))
            sig_.vl_min_step = int(s[im])
            sig_.vl_gain_rel = float((v[0] - v[im]) / abs(v[0])) if v[0] else float("nan")
            denom = v[0] - v[im]
            if im == 0 or denom < 0.02 * abs(v[0]):
                denom = float("inf")  # never really decreased: rising val loss is not overfitting
            # use the tail mean rather than the single last point (robust to one noisy epoch)
            w = tail_window(len(v))
            sig_.vl_rise_rel = float((np.mean(v[-w:]) - v[im]) / denom) if im < len(v) - w else 0.0

    # ---- train/val accuracy gap widening
    if roles.train_acc in mine and roles.primary in mine and roles.d(roles.primary) > 0:
        s1, v1, _ = mine[roles.train_acc]
        s2, v2, _ = mine[roles.primary]
        common, i1, i2 = np.intersect1d(s1, s2, return_indices=True)
        g = v1[i1] / scales.get(roles.train_acc, 1.0) - v2[i2] / scales.get(roles.primary, 1.0)
        g = g[np.isfinite(g)]
        if len(g) >= 8:
            w = tail_window(len(g))
            gs = _rolling_median(g)
            early = gs[max(1, len(g) // 10): max(2, len(g) // 3)]
            sig_.gap_growth = float(np.mean(g[-w:]) - np.min(early))

    # ---- training loss explosion
    if roles.train_loss in mine:
        s, v, _ = mine[roles.train_loss]
        ok = np.isfinite(v)
        if ok.sum() >= 3 and v[ok][0] > 0:
            sig_.train_loss_ratio = float(v[ok][-1] / v[ok][0])

    # duration
    st, en = run.get("start_ms"), run.get("end_ms")
    if st is not None and en is not None and en >= st:
        sig_.duration = (en - st) / 1000.0
    elif "time" in mine and np.isfinite(mine["time"][1]).any():  # cumulative training seconds
        sig_.duration = float(np.nanmax(np.where(np.isfinite(mine["time"][1]), mine["time"][1], np.nan)))
    elif len(ts) >= 2:  # still RUNNING: span of logged points
        sig_.duration = float(ts.max() - ts.min()) / 1000.0
    return sig_


# ---------------------------------------------------------------------------- tags


def _robust_hi(values: list[float], k: float = 4.0) -> float:
    a = np.array([x for x in values if x is not None and math.isfinite(x)])
    if len(a) < 5:
        return float("inf")
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med))) * 1.4826
    return med + k * max(mad, 1e-9)


def assign_tags(sigs: list[RunSignals], ref_now_ms: float | None) -> None:
    """Assign derived tags in place. `sigs` are all runs of ONE experiment."""
    n_sib = [s.span for s in sigs if s.span > 0]
    full_n = float(np.median(n_sib)) if len(n_sib) >= 3 else (max(n_sib) if n_sib else 0)
    rough_hi = _robust_hi([s.p_rough for s in sigs])
    gap_hi = _robust_hi([s.gap_growth for s in sigs], k=3.0)
    fin = [s for s in sigs if s.status == "FINISHED"]
    durs = [s.duration for s in fin if s.duration]
    med_dur = float(np.median(durs)) if durs else None
    good = [s.p_final for s in fin if math.isfinite(s.p_final)]
    med_final = float(np.median(good)) if len(good) >= 3 else float("nan")
    eps = [s.epoch_interval for s in sigs if s.epoch_interval]
    med_ep = float(np.median(eps)) if eps else None

    for s in sigs:
        t, why = [], {}
        # an early-stopped FINISHED run (boosting, early stopping) is not truncated
        truncated = s.status != "FINISHED" and full_n > 0 and s.span < 0.9 * full_n
        if truncated:
            t.append("truncated")
            why["truncated"] = f"{s.span}/{int(full_n)} steps"

        # stalled: RUNNING and no updates for much longer than siblings take
        if s.status == "RUNNING":
            gap = (ref_now_ms - s.last_activity_ms) / 1000.0 if (ref_now_ms and s.last_activity_ms) else None
            limit = max(5 * med_ep if med_ep else 0.0, 0.5 * med_dur if med_dur else 0.0)
            s.silent_s = gap
            if gap is not None and limit > 0 and gap > limit:
                t.append("stalled")
                why["stalled"] = f"no update for {fmt_duration(gap)} (siblings finish in {fmt_duration(med_dur)})" \
                    if med_dur else f"no update for {fmt_duration(gap)}"
            elif truncated or s.span == 0:
                t.append("stalled")
                why["stalled"] = f"RUNNING, stuck at {s.span}/{int(full_n)} steps"

        diverged = False
        if s.first_nonfinite:
            k, st = s.first_nonfinite
            diverged = True
            why["diverged"] = f"{k} non-finite @step {st}"
        elif (math.isfinite(s.train_loss_ratio) and s.train_loss_ratio > 1.5
              and (s.p_drop_from_best > 0.05 or s.p_gain < 0.01)):
            diverged = True
            why["diverged"] = f"train loss ended {sig(s.train_loss_ratio, 2)}x its initial value"
        if diverged:
            t.append("diverged")
        elif s.transient_nonfinite:
            k, st = s.transient_nonfinite
            t.append("nonfinite_loss")
            why["nonfinite_loss"] = f"{k} non-finite @step {st}, val metrics stayed finite"

        # no learning: neither the primary, the secondary val metric nor the val loss improved
        no_learning = (math.isfinite(s.p_gain) and s.p_gain < 0.01 and s.n_steps >= 5
                       and not (math.isfinite(s.alt_gain) and s.alt_gain >= 0.02)
                       and not (math.isfinite(s.vl_gain_rel) and s.vl_gain_rel >= 0.05))
        if no_learning and not diverged:
            t.append("no_learning")
            why["no_learning"] = f"val metric gained {sig(s.p_gain * 100, 2)} pts"

        # overfit
        if not diverged:
            ovf = []
            if math.isfinite(s.vl_rise_rel) and s.vl_rise_rel > 0.15:
                ovf.append(f"val loss +{s.vl_rise_rel * 100:.0f}% of its drop since min @{s.vl_min_step}")
            if math.isfinite(s.gap_growth) and s.gap_growth > max(0.03, gap_hi):
                ovf.append(f"train-val gap +{s.gap_growth * 100:.1f}pts")
            span = s.last_step or 0
            noise = s.p_rough if math.isfinite(s.p_rough) else 0.0
            if (math.isfinite(s.p_drop_from_best) and s.p_drop_from_best > max(0.02, 3 * noise)
                    and s.p_best_step is not None and max(3, 0.1 * span) <= s.p_best_step < 0.7 * span
                    and not truncated):
                ovf.append(f"val metric fell {s.p_drop_from_best * 100:.1f}pts after best @{s.p_best_step}")
            for k, b, f, bs in s.eval_drops[:2]:
                ovf.append(f"{k} fell {sig(b)}→{sig(f)} after best @{bs}")
            if ovf:
                t.append("overfit")
                why["overfit"] = "; ".join(ovf)
                strong = (s.vl_rise_rel > 0.5) or (s.gap_growth > 0.08) or (s.p_drop_from_best > 0.02)
                s.overfit_severity = "strong" if strong else "mild"

        # unstable: val metric much noisier than siblings
        if math.isfinite(s.p_rough) and s.p_rough > max(0.01, rough_hi) and not no_learning:
            t.append("unstable")
            why["unstable"] = f"val noise {s.p_rough * 100:.1f}pts (siblings ~{(rough_hi / 4) * 100:.1f})"

        # convergence family (only meaningful when the primary curve exists)
        if math.isfinite(s.p_tail_gain) and not diverged and not no_learning:
            thr_imp = max(0.005, 0.05 * max(s.p_gain, 0.0))
            thr_flat = max(0.005, 0.03 * max(s.p_gain, 0.0))
            span = (s.last_step or 0)
            if s.p_tail_gain > thr_imp and s.p_best_step is not None and s.p_best_step >= 0.8 * span:
                t.append("still_improving")
                why["still_improving"] = f"tail gain +{s.p_tail_gain * 100:.1f}pts"
            else:
                if abs(s.p_tail_gain) <= thr_flat and not truncated:
                    t.append("converged")
                    why["converged"] = f"tail change {s.p_tail_gain * 100:+.2f}pts"
                tol = max(0.002, 0.02 * max(s.p_gain, 0.0))
                stays = not math.isfinite(s.p_drop_from_best) or s.p_drop_from_best <= max(2 * tol, 0.01)
                # plateau = flattened early AND stuck clearly below the experiment's typical result
                # (a run that flattens early at a good value is just "converged")
                if (s.p_plateau_step is not None and span > 0 and stays and not truncated
                        and (span - s.p_plateau_step) >= 0.4 * span
                        and math.isfinite(med_final) and s.p_final < med_final - 0.005):
                    t.append("plateau")
                    why["plateau"] = (f"flat from step {s.p_plateau_step}; ends {(med_final - s.p_final) * 100:.1f}pts "
                                      f"below the median FINISHED run")
        s.tags, s.reasons = t, why


# ---------------------------------------------------------------------------- failures

_PATTERNS = [
    ("oom", re.compile(r"out of memory|\boom\b|outofmemory|memoryerror|cannot allocate memory|"
                       r"failed to allocate|resource ?exhausted|oom-kill", re.I)),
    # the run was configured wrong (rejected before training): not a model or infra failure
    ("invalid_params", re.compile(
        r"invalidparametererror|invalid (hyper)?param|invalid (value|argument|choice) for|"
        r"unexpected keyword argument|supports only .{0,40}(penalt|solver|loss)|"
        r"parameter of \w+ must be|unknown (parameter|hyperparameter)", re.I)),
    ("nan_divergence", re.compile(
        # a bare "inf" is not evidence: validation messages say "in the range [1, inf)"
        r"\bnan\b|(loss|value|gradient|grad)s? (is|are|became|=|of) ?[-+]?inf|\binfinite (loss|value)|diverg|"
        r"non-?finite|overflow|exploding|floatingpoint", re.I)),
    # distributed communication failures say "timeout" but are not wall-clock limits
    ("crash", re.compile(r"nccl|collective operation|distbackenderror|process group|gloo", re.I)),
    ("time_limit", re.compile(r"time ?limit|time.?budget|timeout|timed ?out|wall ?time|walltime|deadline|"
                              r"time_limit|max(imum)? (run)?time", re.I)),
    ("stalled", re.compile(r"stall|\bhang|\bhung\b|heartbeat|no progress|unresponsive|deadlock", re.I)),
]

FAILURE_CLASSES = ("oom", "invalid_params", "nan_divergence", "time_limit", "stalled", "crash", "killed")

_PRUNE_RE = re.compile(r"prun", re.I)
_TRUE = {"1", "true", "yes", "y", "pruned"}


_PREEMPT_RE = re.compile(r"preempt|spot (instance )?(interruption|reclaim)|node[_ ]fail|evicted|eviction", re.I)


def preempted_evidence(tags: dict, error_text: str = "") -> str | None:
    """Evidence that the infrastructure stopped the run (Slurm PREEMPTED, spot reclaim, eviction)."""
    for k, v in tags.items():
        kl = k.lower()
        if kl.startswith(("mlflow.source", "mlflow.note", "runbrief.")):
            continue
        if re.search(r"state|status|reason|slurm|job|termination|preempt", kl) and _PREEMPT_RE.search(str(v)):
            return f"tag {k}={str(v)[:30]}"
        if "preempt" in kl and str(v).strip().lower() in _TRUE:
            return f"tag {k}={v}"
    if error_text and _PREEMPT_RE.search(error_text):
        return "error text mentions preemption"
    return None


def pruned_evidence(tags: dict) -> str | None:
    """Evidence that a tuner (Optuna, Ray Tune, ...) pruned the run, from its tags."""
    for k, v in tags.items():
        kl, vs = k.lower(), str(v)
        if kl.startswith(("mlflow.source", "mlflow.note", "runbrief.")):
            continue
        if _PRUNE_RE.search(kl) and vs.strip().lower() in _TRUE:
            return f"tag {k}={vs}"
        if re.search(r"state|status", kl) and _PRUNE_RE.search(vs):
            return f"tag {k}={vs[:30]}"
        if re.search(r"error|exception", kl) and re.search(r"TrialPruned", vs):
            return f"tag {k}: TrialPruned"
    return None


def _classify_text(text: str) -> str | None:
    for cls, pat in _PATTERNS:
        if pat.search(text):
            return cls
    return None


def _short(text: str, n: int = 70) -> str:
    if "Traceback" in text:  # keep the actual exception line, not the stack
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            text = lines[-1]
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def classify_failure(s: RunSignals, run: dict, mem_hint: str | None, full_n: int,
                     long_run_s: float | None = None) -> tuple[str, str] | None:
    """Return (failure_class, evidence) or None for healthy (or tuner-pruned) runs.
    long_run_s: duration of the longest FINISHED sibling, to tell a time limit from a manual kill."""
    status = s.status
    if s.pruned or s.preempted or s.segment_of:
        return None  # intended early stop, infrastructure event, or continued by a resumed run
    et, em = run.get("error_type"), run.get("error_message")
    et = et.strip() if isinstance(et, str) else ""
    em = em.strip() if isinstance(em, str) else ""
    at = f"@step {s.last_step}" if s.last_step is not None else "before first step"
    prog = f"{s.span}/{full_n} steps" if full_n else f"{s.span} steps"

    if et or em:
        cls = None
        if et:
            cls = (et.lower() if et.lower() in FAILURE_CLASSES else None) or _classify_text(et)
        cls = cls or _classify_text(em)
        if cls is None:
            cls = "killed" if status == "KILLED" and re.search(r"keyboardinterrupt|sigterm|sigint|cancel", et + em, re.I) \
                else "crash"
        # curves contradicting the text: NaNs beat a generic crash message
        if cls == "crash" and s.first_nonfinite:
            cls = "nan_divergence"
        msg = _short(em) if em else ""
        src = _short(f"{et}: {msg}" if et and msg and not msg.startswith(et) else (msg or et), 90)
        return cls, f"{status} {at} ({prog}); error: {src}"

    if status == "RUNNING" and "stalled" in s.tags:
        return "stalled", f"RUNNING, {s.reasons.get('stalled', '')}; last step {s.last_step}"
    if s.first_nonfinite:
        k, st = s.first_nonfinite
        return "nan_divergence", f"{status}; {k} non-finite from step {st}; no error tag"
    if "diverged" in s.tags and status in ("FAILED", "KILLED"):
        return "nan_divergence", f"{status} {at}; {s.reasons['diverged']}; no error tag"
    if status == "KILLED":
        if s.duration and long_run_s and s.duration >= 0.8 * long_run_s:
            return "time_limit", (f"KILLED {at} ({prog}) after {fmt_duration(s.duration)}, as long as the longest "
                                  "runs; no error tag (likely time limit)")
        return "killed", (f"KILLED {at} ({prog})" + (f" after {fmt_duration(s.duration)}" if s.duration else "")
                          + "; no error info, cause unknown (manual stop or scheduler)")
    if status == "FAILED":
        if s.n_steps <= 2 and mem_hint:
            return "oom", f"FAILED {at} ({prog}), died at start with {mem_hint}; no error tag (likely OOM)"
        return "crash", f"FAILED {at} ({prog}); no error info in tags (details may be in the run's artifacts)"
    return None
