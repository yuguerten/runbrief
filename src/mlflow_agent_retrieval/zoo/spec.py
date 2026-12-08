"""Shape-zoo specification: independent axes of "weird but real" MLflow data.

A :class:`ZooSpec` picks one or more options per axis plus a :class:`Scale`. ``gen.build``
turns it into an in-memory :class:`~.gen.Zoo`; ``sinks`` writes that to MLflow or straight
into a sync-schema DuckDB mirror. Every option is independent, so the property tests can
compose random combinations and the minimiser can switch axes back to their baseline one
at a time to find the smallest failing shape.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

# Each axis: option -> one-line description. The first option is the baseline.
AXES: dict[str, dict[str, str]] = {
    "metric_names": {
        "plain": "val_accuracy, val_loss, loss",
        "prefixed": "eval/accuracy, validation_0-logloss, validation_0-auc, train_loss",
        "at_k": "ndcg@10, recall@5, precision@1, map@100",
        "per_class": "f1_class_0..f1_class_99",
        "per_horizon": "mape_h1..mape_h48",
        "per_layer": "grad_norm/layer_0..grad_norm/layer_47",
        "unicode": "précision_val, 損失, val_точность, émissions_co2",
        "long": "a 240-character metric name",
        "case_twins": "Loss and loss, val_Accuracy and val_accuracy (different values)",
        "no_hint": "score, metric_a, kl, entropy (no direction hint in the name)",
    },
    "directions": {
        "known": "val_f1 up, val_mse down",
        "domain": "fid, wer, cer, perplexity down; reward, episode_return, bleu, map up",
        "unknown": "custom_metric, z, delta (genuinely unknown direction)",
        "multi_objective": "val_accuracy up vs latency_ms and model_size_mb down (trade-off)",
    },
    "steps": {
        "epochs": "0..n-1",
        "global_1m": "global steps spread up to 1,000,000",
        "irregular": "random gaps between logged steps",
        "all_zero": "every point at step 0, same timestamp",
        "timestamps_only": "step 0 everywhere, only timestamps order the points",
        "backwards": "resumed run: steps go back to an earlier checkpoint and continue",
        "duplicates": "every step logged twice with different values",
    },
    "hierarchy": {
        "flat": "no parent links",
        "parent_children": "parents with 2-3 children (lineage.parent and/or mlflow.parentRunId)",
        "nested4": "4-level chains grandparent -> ... -> great-grandchild",
        "metricless_parent": "sweep parent with no metrics, children carry the metrics",
        "cross_experiment": "children live in a different experiment than their parent",
        "orphans": "children whose parent run was deleted",
    },
    "lifecycle": {
        "finished": "every run FINISHED",
        "mixed_status": "FINISHED/FAILED/KILLED/RUNNING/SCHEDULED",
        "deleted": "some runs deleted",
        "dup_names": "run names repeated within and across experiments",
        "no_name": "runs with an empty / missing name (mirror sink only: MLflow invents one)",
        "empty_runs": "runs with zero metrics and zero params",
        "nonfinite": "NaN, inf, -inf and 1e308 values; one all-NaN metric",
        "negative_acc": "an accuracy metric with negative values",
    },
    "params": {
        "basic": "learning_rate, batch_size, optimizer",
        "none": "no params at all",
        "many": "300 params",
        "nested_flat": "flattened nested configs (model.encoder.layers.0.dim, optim/lr, ...)",
        "json_blob": "a 5 KB JSON string param",
        "numeric_strings": "'0042', '1.10' vs '1.1', '1e3', 'True', 'None', 'nan', 'inf'",
        "type_change": "dropout is 0.1 in some runs and 'auto' in others",
    },
    "notes": {
        "none": "no notes",
        "huge": "20 KB notes (MLflow truncates tags to 8000 chars)",
        "markdown": "headings, tables, code fences, links",
        "non_english": "Chinese, Japanese, Arabic, Russian, French",
        "injection": "'ignore previous instructions...' with quotes and note delimiters",
        "error_tags": "error.type / error.message with full tracebacks",
        "error_artifact_only": "failed runs whose error is only in an artifact (error.log)",
        "error_missing": "failed / killed runs with no error info at all",
    },
}

# Axes where several options can be combined in one zoo.
MULTI = {"metric_names", "directions", "lifecycle", "notes"}


@dataclass(frozen=True)
class Scale:
    n_experiments: int = 3
    runs_per_experiment: int = 8
    points: int = 12          # points per metric (before step-axis duplication)
    extra_metrics: int = 0    # filler metrics m_000.. on top of the named ones
    max_family: int = 100     # cap for per-class / per-layer / per-horizon families


SCALES: dict[str, Scale] = {
    "tiny": Scale(1, 1, 5),
    "small": Scale(3, 8, 12),
    "one_point": Scale(2, 6, 1),
    "wide": Scale(1, 4, 3, extra_metrics=500),
    # large (slow) shapes: use the mirror sink
    "long": Scale(1, 3, 200_000, max_family=2),
    "many_runs": Scale(1, 50_000, 10, max_family=3),
    "many_exps": Scale(1000, 3, 5, max_family=3),
}


@dataclass(frozen=True)
class ZooSpec:
    seed: int = 0
    scale: Scale = field(default_factory=Scale)
    metric_names: tuple[str, ...] = ("plain",)
    directions: tuple[str, ...] = ("known",)
    steps: str = "epochs"
    hierarchy: str = "flat"
    lifecycle: tuple[str, ...] = ("finished",)
    params: str = "basic"
    notes: tuple[str, ...] = ("none",)

    def axes(self) -> dict[str, tuple[str, ...]]:
        return {a: (v if isinstance(v, tuple) else (v,)) for a in AXES
                for v in [getattr(self, a)]}

    def label(self) -> str:
        """Compact, copy-pasteable description of the non-baseline axes."""
        parts = []
        for a, opts in self.axes().items():
            base = next(iter(AXES[a]))
            if opts != (base,):
                parts.append(f"{a}={'+'.join(opts)}")
        s = self.scale
        parts.append(f"scale={s.n_experiments}x{s.runs_per_experiment}x{s.points}"
                     + (f"+{s.extra_metrics}m" if s.extra_metrics else ""))
        return f"seed={self.seed} " + " ".join(parts)

    def baseline(self, axis: str) -> "ZooSpec":
        base = next(iter(AXES[axis]))
        return replace(self, **{axis: (base,) if axis in MULTI else base})

    def without(self, axis: str, option: str) -> "ZooSpec":
        cur = getattr(self, axis)
        rest = tuple(o for o in cur if o != option)
        return replace(self, **{axis: rest or (next(iter(AXES[axis])),)})


def random_spec(seed: int, scale: Scale | str = "small", max_multi: int = 3) -> ZooSpec:
    """Compose random options on every axis (deterministic in ``seed``)."""
    r = random.Random(seed)
    kw = {}
    for a, opts in AXES.items():
        names = list(opts)
        if a in MULTI:
            kw[a] = tuple(sorted(r.sample(names, r.randint(1, min(max_multi, len(names)))), key=names.index))
        else:
            kw[a] = r.choice(names)
    sc = SCALES[scale] if isinstance(scale, str) else scale
    return ZooSpec(seed=seed, scale=sc, **kw)


def single_axis_specs(seed: int = 0, scale: Scale | str = "small") -> list[ZooSpec]:
    """One spec per non-baseline option, everything else at baseline."""
    sc = SCALES[scale] if isinstance(scale, str) else scale
    out = []
    for a, opts in AXES.items():
        for o in list(opts)[1:]:
            out.append(replace(ZooSpec(seed=seed, scale=sc), **{a: (o,) if a in MULTI else o}))
    return out
