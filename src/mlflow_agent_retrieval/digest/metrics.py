"""Metric semantics per experiment (the `experiment_metrics` table).

For every metric an experiment logs we infer
  * a direction: +1 higher is better, -1 lower is better, 0 unknown (never guessed silently),
  * a role: primary / validation / train / test / system / other,
  * a short human-readable reason.

Sources, in order of precedence:
  1. explicit overrides: experiment (or run) tag ``runbrief.primary_metric``; ``runbrief.direction``
     (applies to the primary) and ``runbrief.direction.<metric>``;
  2. an Optuna-style study direction tag (``direction`` = MINIMIZE / MAXIMIZE) for the objective
     metric (``value`` / ``objective``);
  3. the metric name: split prefixes/suffixes real tools use (``val_``, ``validation_0-``,
     ``training_``, ``_X_test`` ...) and a vocabulary (accuracy, auc, r2 ... up; loss, rmse ... down);
  4. data, when the name says nothing: the trend of the curves (a metric that falls during training in
     almost every run is reported as "lower is better (inferred from curves)").
The primary metric is chosen among metrics with a known direction: the split (validation first),
coverage (logged by most runs) and a family ranking (accuracy > auc > f1 > rmse > r2 > ...).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

UP_TOKENS = {
    "accuracy", "acc", "auc", "aucpr", "auprc", "roc", "f1", "fbeta", "precision", "recall", "r2",
    "map", "ndcg", "bleu", "rouge", "iou", "miou", "dice", "score", "mcc", "kappa", "ap", "top1", "top5",
    "sensitivity", "specificity", "tpr", "mrr", "psnr", "ssim", "jaccard", "explained", "hits", "hit",
    "average", "rew", "reward", "rewards", "return", "returns", "success", "win", "meteor", "cider", "spice", "chrf",
    "sacrebleu", "exact", "pass", "auroc", "mAP".lower(),
}
DOWN_TOKENS = {
    "loss", "error", "err", "rmse", "mse", "mae", "mape", "smape", "rmsle", "msle", "logloss", "mlogloss",
    "nll", "nloglik", "entropy", "crossentropy", "perplexity", "ppl", "wer", "cer", "deviance", "brier",
    "l1", "l2", "huber", "hamming", "kullback", "fid", "kid", "lpips", "mase", "rmsse", "wape", "wql", "crps", "pinball", "msis", "mqloss", "eer", "ece", "bpb", "bpd", "mpjpe", "merror", "regret", "fpr", "fnr", "mad", "medae",
}
# names of things that are tracked but are not quality metrics
OTHER_TOKENS = {
    "lr", "learning", "rate_lr", "epoch", "epochs", "step", "steps", "time", "duration", "seconds", "secs",
    "runtime", "iteration", "iterations", "iter", "best_iteration", "momentum", "grad", "norm", "throughput",
    "samples", "count", "size", "n", "num", "trial", "number", "memory", "fit", "predict",
}
# Words that hint a direction only as an evaluated split ("val_score", sklearn's "training_score").
# On their own they are ambiguous ("score" of an anomaly detector, RL policy "entropy",
# "epoch_time_average"), so a bare one gives no direction.
WEAK_TOKENS = {"score", "average", "entropy"}
SYSTEM_TOKENS = {"cpu", "gpu", "disk", "network", "utilization", "ram", "swap", "power", "temperature"}

# family ranking used to pick the primary among same-split candidates (lower = preferred)
_FAMILIES = [
    ("accuracy", {"accuracy", "acc"}), ("auc", {"auc", "roc", "aucpr", "auprc"}), ("f1", {"f1", "fbeta"}),
    ("rmse", {"rmse", "rmsle"}), ("r2", {"r2"}), ("mae", {"mae", "l1", "medae"}), ("mse", {"mse", "l2", "msle"}), ("map", {"map", "ndcg", "mrr"}),
    ("bleu", {"bleu", "rouge"}), ("logloss", {"logloss", "mlogloss", "entropy", "crossentropy", "nll"}),
    ("error", {"error", "merror", "err"}), ("score", {"score"}), ("loss", {"loss"}),
]
_SPLIT_PREFIX = [
    (re.compile(r"^(val|valid|validation|eval|dev)(_\d+)?(?=[-_/.])[-_/.]?", re.I), "validation"),
    (re.compile(r"^(test|holdout)(_\d+)?[-_/.]", re.I), "test"),
    (re.compile(r"^(train|training)(_\d+)?[-_/.]", re.I), "train"),
]
_SPLIT_SUFFIX = [
    (re.compile(r"[-_/.](x_)?(val|valid|validation|eval|dev)(_\d+)?$", re.I), "validation"),
    (re.compile(r"[-_/.](x_)?(test|holdout)(_\d+)?$", re.I), "test"),
    (re.compile(r"[-_/.](x_)?(train|training)(_\d+)?$", re.I), "train"),
]
# multi-word metric names (sklearn, mlflow.evaluate) folded to one token before matching
_COMPOUND = [
    ("root_mean_squared_log_error", "rmsle"), ("root_mean_squared_error", "rmse"),
    ("mean_squared_log_error", "msle"), ("mean_squared_error", "mse"),
    ("mean_absolute_percentage_error", "mape"), ("mean_absolute_error", "mae"),
    ("median_absolute_error", "medae"), ("log_loss", "logloss"), ("cross_entropy", "crossentropy"),
    ("roc_auc", "auc"), ("r2_score", "r2"), ("accuracy_score", "accuracy"), ("f1_score", "f1"),
    ("precision_score", "precision"), ("recall_score", "recall"),
]
_EVAL_SET = re.compile(r"^(validation_\d+|valid_\d+|eval_\d+|val_\d+)[-_/.](.+)$", re.I)
SPLIT_RANK = {"validation": 0, None: 1, "test": 2, "train": 3}
_DIR_WORDS = {"up": 1, "higher": 1, "max": 1, "maximize": 1, "maximise": 1, "+1": 1, "1": 1,
              "down": -1, "lower": -1, "min": -1, "minimize": -1, "minimise": -1, "-1": -1}
OBJECTIVE_NAMES = ("value", "objective", "objective_value")


def parse_direction_word(v) -> int | None:
    if v is None:
        return None
    s = str(v).strip().lower()
    s = s.split(".")[-1]  # "StudyDirection.MINIMIZE"
    if s in _DIR_WORDS:
        return _DIR_WORDS[s]
    for w in ("maxim", "higher"):
        if w in s:
            return 1
    for w in ("minim", "lower"):
        if w in s:
            return -1
    return None


@dataclass
class NameInfo:
    split: str | None  # validation / test / train / None
    base: str
    tokens: list[str]
    system: bool = False
    split_reason: str = ""


def parse_name(metric: str) -> NameInfo:
    k = metric.strip()
    low = k.lower()
    if low.startswith("system/") or low.startswith("sys/"):
        return NameInfo(None, low, low.split("/")[-1].split("_"), True, "system/ prefix")
    split, why, base = None, "", low
    for pat, sp in _SPLIT_PREFIX:
        m = pat.match(base)
        if m and len(base) > m.end():
            split, why, base = sp, f"prefix '{k[:m.end()]}'", base[m.end():]
            break
    if split is None:
        for pat, sp in _SPLIT_SUFFIX:
            m = pat.search(base)
            if m and m.start() > 0:
                split, why, base = sp, f"suffix '{k[m.start():]}'", base[:m.start()]
                break
    folded = base
    for a, b in _COMPOUND:
        folded = folded.replace(a, b)
    toks = [t for t in re.split(r"[-_/.@\s:]+", folded) if t]
    system = bool(set(toks) & SYSTEM_TOKENS) and not (set(toks) & (UP_TOKENS | DOWN_TOKENS))
    return NameInfo(split, base, toks, system, why)


def name_direction(metric: str) -> tuple[int, str]:
    """Direction from the name alone: (+1/-1/0, reason)."""
    ni = parse_name(metric)
    if ni.system:
        return 0, "system metric"
    toks = list(ni.tokens)
    neg = bool(toks) and toks[0] in ("neg", "negative", "minus")
    if neg:
        toks = toks[1:]
    norm = []
    for t in toks:
        norm.append(t)
        stripped = re.sub(r"\d+$", "", t)
        if stripped and stripped != t:
            norm.append(stripped)
    # compound names: "cross_entropy", "log_loss", "mean_squared_error" are covered by single tokens
    if (not ni.split or set(norm) & OTHER_TOKENS) and set(norm) & WEAK_TOKENS:
        weak = set(norm) & WEAK_TOKENS
        norm = [t for t in norm if t not in WEAK_TOKENS]
        if not norm:
            return 0, f"'{'/'.join(sorted(weak))}' alone is ambiguous (no split)"
    down = [t for t in norm if t in DOWN_TOKENS]
    up = [t for t in norm if t in UP_TOKENS]
    if not down and not up:
        if set(norm) & OTHER_TOKENS:
            return 0, "not a quality metric (" + "/".join(sorted(set(norm) & OTHER_TOKENS)) + ")"
        return 0, "name not in vocabulary"
    if down:
        d, why = -1, f"'{down[0]}' → lower is better"
    else:
        d, why = 1, f"'{up[0]}' → higher is better"
    if neg:
        d, why = -d, why.split(" →")[0] + f" with neg_ prefix → {'higher' if d < 0 else 'lower'} is better"
    return d, why


def family_rank(metric: str) -> int:
    ni = parse_name(metric)
    toks = set(ni.tokens)
    if "balanced" in toks:
        return len(_FAMILIES)  # balanced accuracy: secondary to plain accuracy
    for i, (_, words) in enumerate(_FAMILIES):
        if toks & words:
            return i
    return len(_FAMILIES) + 1


@dataclass
class MetricInfo:
    metric: str
    direction: int  # +1 up, -1 down, 0 unknown
    role: str  # primary / validation / train / test / system / other
    split: str | None
    reason: str
    n_runs: int = 0

    @property
    def direction_word(self) -> str:
        return {1: "up", -1: "down"}.get(self.direction, "unknown")


@dataclass
class ExperimentMetrics:
    infos: dict[str, MetricInfo] = field(default_factory=dict)
    primary: str | None = None
    ambiguous: list[str] = field(default_factory=list)  # equally good candidates when no single primary
    warnings: list[str] = field(default_factory=list)  # runbrief.* override tags that were ignored

    def d(self, metric: str | None) -> int:
        if metric is None:
            return 0
        i = self.infos.get(metric)
        return i.direction if i else name_direction(metric)[0]

    def split(self, metric: str | None) -> str | None:
        i = self.infos.get(metric) if metric else None
        return i.split if i else (parse_name(metric).split if metric else None)

    def rows(self, experiment_id: str) -> list[tuple]:
        return [(str(experiment_id), m, i.direction_word, i.role, i.reason, i.n_runs)
                for m, i in sorted(self.infos.items())]


def _trend(curves: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, int]:
    """Fraction of runs (with >= 5 finite points) whose curve ends lower than it starts."""
    n = down = 0
    for _, v in curves:
        v = v[np.isfinite(v)]
        if len(v) < 5:
            continue
        a, b = float(np.median(v[:2])), float(np.median(v[-2:]))
        if a == b:
            continue
        n += 1
        down += b < a
    return (down / n if n else float("nan")), n


def infer_metrics(keys_by_run: dict[str, set[str]], curves: dict[str, list] | None = None,
                  tags: dict[str, str] | None = None, run_tags: list[dict] | None = None) -> ExperimentMetrics:
    """Infer per-metric direction/role and the primary metric of ONE experiment.

    keys_by_run: run_id -> metric keys, for the runs that compete on metrics (study parents excluded).
    curves: metric -> list of (steps, values) over runs, used only for data-driven direction checks.
    tags: experiment tags; run_tags: the runs' tag dicts (overrides may be set on runs too).
    """
    curves = curves or {}
    tags = dict(tags or {})
    # run-level overrides count only when no experiment tag says otherwise (majority value)
    for key in [k for rt in (run_tags or []) for k in rt if k.startswith("runbrief.")]:
        if key not in tags:
            vals = [rt[key] for rt in run_tags if rt.get(key)]
            if vals:
                tags[key] = max(set(vals), key=vals.count)
    n_runs = len(keys_by_run)
    cover: dict[str, int] = {}
    for ks in keys_by_run.values():
        for k in ks:
            cover[k] = cover.get(k, 0) + 1

    # study direction (Optuna MLflowCallback logs tag direction=MINIMIZE|MAXIMIZE and metric "value")
    study_dir = None
    for rt in run_tags or []:
        for key in ("direction", "optuna.direction", "study_direction", "optuna.study.direction"):
            if rt.get(key) and parse_direction_word(rt[key]) is not None:
                study_dir = (parse_direction_word(rt[key]), key, rt[key])
                break
        if study_dir:
            break

    out = ExperimentMetrics()
    out.warnings = _override_warnings(tags, cover)
    for k in sorted(cover):
        ni = parse_name(k)
        d, why = name_direction(k)
        if ni.system:
            role = "system"
        elif ni.split:
            role = ni.split
        elif k.lower() == "loss":
            role, why_r = "train", "bare 'loss' is the training loss (Keras/Lightning convention)"
        else:
            role = "other"
        if d == 0 and why.startswith("not a quality metric"):
            role = "other"
        tag_d = parse_direction_word(tags.get(f"runbrief.direction.{k}"))
        if tag_d is not None:
            d, why = tag_d, f"tag runbrief.direction.{k}"
        elif study_dir and k.lower() in OBJECTIVE_NAMES:
            d, why = study_dir[0], f"study tag {study_dir[1]}={study_dir[2]}"
        elif d == 0 and not ni.system and "vocabulary" in why:
            # data-driven: a quality-looking metric whose name says nothing
            frac, n = _trend(curves.get(k, []))
            if n >= 5 and frac >= 0.9:
                d, why = -1, f"inferred from curves: falls during training in {frac:.0%} of {n} runs"
            elif n >= 5 and frac <= 0.1:
                d, why = 1, f"inferred from curves: rises during training in {1 - frac:.0%} of {n} runs"
            else:
                why = (why + "; direction unknown") if why else "direction unknown"
        elif d != 0:
            frac, n = _trend(curves.get(k, []))
            if n >= 10 and ((d > 0 and frac >= 0.9) or (d < 0 and frac <= 0.1)):
                why += f" (but it {'falls' if d > 0 else 'rises'} in {max(frac, 1 - frac):.0%} of runs: check)"
        if role == "train" and k.lower() == "loss":
            why = why_r + "; " + why
        elif ni.split_reason and role in ("validation", "test", "train"):
            why = f"{ni.split_reason} → {role}; {why}"
        out.infos[k] = MetricInfo(k, d, role, ni.split if role != "system" else None, why, cover[k])

    # ---- primary
    forced = tags.get("runbrief.primary_metric")
    if forced:
        forced = str(forced).strip()
        match = next((k for k in out.infos if k == forced), None) or \
            next((k for k in out.infos if k.lower() == forced.lower()), None)
        if match:
            i = out.infos[match]
            td = parse_direction_word(tags.get("runbrief.direction"))
            if td is not None:
                i.direction, i.reason = td, "tag runbrief.direction"
            i.reason = f"tag runbrief.primary_metric; {i.reason}"
            i.role, out.primary = "primary", match
            return out
    cands = [i for i in out.infos.values() if i.direction != 0 and i.role in ("validation", "test", "train", "other")]
    if not cands:
        return out
    top_cov = max(i.n_runs for i in cands)
    cands = [i for i in cands if i.n_runs >= 0.5 * top_cov]
    obj = [i for i in cands if i.metric.lower() in OBJECTIVE_NAMES and study_dir]

    def rank(i: MetricInfo):
        return (SPLIT_RANK.get(i.split if i.role != "other" else None, 1), family_rank(i.metric),
                -i.n_runs, len(i.metric), i.metric)
    best = obj[0] if obj else min(cands, key=rank)
    if not obj:
        # booster eval sets (validation_0-rmse, validation_1-rmse): the same metric on several datasets.
        # Training code often passes the training set first; a set that scores much better than its peers
        # looks like the training data, so it is demoted (data-driven, with the evidence in the reason).
        peers = [i for i in cands if rank(i)[:2] == rank(best)[:2]]
        by_base: dict[str, list[MetricInfo]] = {}
        demoted: set[str] = set()
        for i in peers:
            m_ = _EVAL_SET.match(i.metric)
            if m_:
                by_base.setdefault(m_.group(2).lower(), []).append(i)
        for base, grp in by_base.items():
            if len(grp) < 2:
                continue
            med = {}
            for i in grp:
                last = [v[np.isfinite(v)][-1] for _, v in curves.get(i.metric, []) if np.isfinite(v).any()]
                if last:
                    med[i.metric] = float(np.median(last)) * i.direction  # higher = better
            if len(med) < 2:
                continue
            worst = min(med, key=med.get)
            for i in grp:
                if i.metric == worst or i.metric not in med:
                    continue
                gap = med[i.metric] - med[worst]
                if gap > 0.2 * max(abs(med[worst]), 1e-12):
                    i.role, i.split = "train", "train"
                    demoted.add(i.metric)
                    i.reason = (f"scores much better than {worst} (median final {abs(med[i.metric]):.3g} vs "
                                f"{abs(med[worst]):.3g}): likely the training set; " + i.reason)
            cands = [i for i in cands if i.metric not in demoted]
            if best not in cands:
                best = min(cands, key=rank)
        # many equally ranked candidates (one per eval set / horizon / class) and no aggregate: say so
        peers = sorted((i for i in cands if rank(i)[:2] == rank(best)[:2]), key=rank)
        if len(peers) >= 3:
            toks = {i.metric: set(parse_name(i.metric).tokens) for i in peers}
            agg = [i for i in peers if all(toks[i.metric] < toks[j.metric] for j in peers if j is not i)]
            if agg:
                best = agg[0]
            else:
                out.ambiguous = [i.metric for i in peers]
                for i in peers:
                    i.reason = f"one of {len(peers)} equally ranked candidates, no single primary; " + i.reason
                return out
    split_txt = {None: "no split in name", "validation": "validation split", "test": "test split",
                 "train": "train split (no validation metric found)"}[best.split if best.role != "other" else None]
    td = parse_direction_word(tags.get("runbrief.direction"))
    if td is not None:
        best.direction, best.reason = td, "tag runbrief.direction"
    best.reason = (f"{'study objective' if obj else split_txt}, logged by {best.n_runs}/{n_runs} runs; "
                   + best.reason)
    best.role, out.primary = "primary", best.metric
    return out


def _override_warnings(tags: dict[str, str], logged) -> list[str]:
    """runbrief.* tags that cannot be applied: say so instead of silently falling back to inference."""
    low = {k.lower() for k in logged}
    out = []
    for key, val in sorted(tags.items()):
        if not key.startswith("runbrief."):
            continue
        v = str(val).strip()
        if key == "runbrief.primary_metric":
            if v.lower() not in low:
                out.append(f"tag {key}={v!r} ignored: no such metric logged")
        elif key == "runbrief.direction" or key.startswith("runbrief.direction."):
            m = key[len("runbrief.direction."):] if key != "runbrief.direction" else None
            if parse_direction_word(v) is None:
                out.append(f"tag {key}={v!r} ignored: not a direction (use max/min or up/down)")
            elif m is not None and m.lower() not in low:
                out.append(f"tag {key} ignored: no metric {m!r} logged")
    return out


def collapse_metrics(names, min_prefix: int = 5) -> list[tuple[str, list[str]]]:
    """Group metric families for display: digits become '*' (mape_h7 -> mape_h*, layer_3/grad -> layer_*/grad,
    precision@10 -> precision@*); then >= min_prefix names sharing everything but their last token
    (val_f1/cat, val_f1/dog ...) become val_f1/*. Returns [(display, members)] in name order."""
    names = sorted(set(names))
    by_pat: dict[str, list[str]] = {}
    for n in names:
        by_pat.setdefault(re.sub(r"\d+", "*", n), []).append(n)
    out, singles = [], []
    for pat, ms in by_pat.items():
        (out.append((pat, ms)) if len(ms) > 1 else singles.extend(ms))
    by_pre: dict[str, list[str]] = {}
    for n in singles:
        m = re.match(r"^(.*[/_.\-])[^/_.\-]+$", n)
        by_pre.setdefault(m.group(1) if m else n, []).append(n)
    for pre, ms in by_pre.items():
        if len(ms) >= min_prefix:
            out.append((pre + "*", ms))
        else:
            out.extend((n, [n]) for n in ms)
    return sorted(out, key=lambda t: t[0])


def fmt_metric_list(names, limit: int = 12) -> str:
    """'a, b, mape_h* (x28), ...' with families collapsed and a '+N more' tail."""
    groups = collapse_metrics(names)
    parts = [d if len(ms) == 1 else f"{d} (x{len(ms)})" for d, ms in groups]
    more = len(parts) - limit
    return ", ".join(parts[:limit]) + (f" (+{more} more)" if more > 0 else "")
