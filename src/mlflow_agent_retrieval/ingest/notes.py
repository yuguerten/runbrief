"""Human-style hypothesis notes (`mlflow.note.content`), derived from the diff with the parent run."""
from __future__ import annotations

import numpy as np

from .lcbench import LOG_HPS

SHORT = {"learning_rate": "lr", "batch_size": "bs", "weight_decay": "wd", "momentum": "momentum",
         "max_units": "width", "num_layers": "layers", "max_dropout": "dropout"}
LONG = {"learning_rate": "learning rate", "batch_size": "batch size", "weight_decay": "weight decay",
        "momentum": "momentum", "max_units": "max_units", "num_layers": "num layers", "max_dropout": "dropout"}


def fmt(param: str, v: float) -> str:
    if param in ("batch_size", "max_units", "num_layers"):
        return str(int(round(v)))
    if param in ("learning_rate", "weight_decay") and v < 0.01:
        m, e = f"{v:.0e}".split("e")
        return f"{m}e{int(e)}"
    if v < 0.1:
        return f"{v:.3f}".rstrip("0")
    return f"{v:.2f}"


def symptoms(curve: dict[str, np.ndarray] | None, kind: str | None) -> dict:
    """What a person would have noticed when looking at the parent run."""
    s = {"kind": kind}
    if not curve or "val_accuracy" not in curve or len(curve["val_accuracy"]) < 6:
        return s
    va, ta = curve["val_accuracy"], curve.get("train_accuracy")
    vce = curve.get("val_cross_entropy")
    s["val_acc"] = float(np.nanmax(va)) if np.isfinite(va).any() else None
    if ta is not None and np.isfinite(ta[-1]) and np.isfinite(va[-1]):
        s["gap"] = float(ta[-1] - va[-1])
    tail = va[-12:]
    if np.isfinite(tail).all() and len(tail) >= 6:
        slope = np.polyfit(np.arange(len(tail)), tail, 1)[0]
        s["improving"] = slope > 0.05
        s["noisy"] = float(np.std(np.diff(tail))) > 0.6
    if vce is not None:
        f = vce[np.isfinite(vce)]
        if len(f) > 5 and f[-1] > 1.15 * f.min():
            s["val_loss_up"] = True
    return s


def _reasons(param: str, up: bool, s: dict) -> list[str]:
    kind = s.get("kind")
    gap, noisy, improving = s.get("gap"), s.get("noisy"), s.get("improving")
    overfit = (gap is not None and gap > 3) or s.get("val_loss_up")
    r: list[str] = []
    if param == "learning_rate":
        if up:
            if improving: r += ["parent was still improving at epoch 50, converging too slowly", "curve still going up at the end"]
            r += ["converging too slow", "lr might be too conservative", "see if we can get there faster"]
        else:
            if kind == "nan_divergence": r += ["parent went NaN", "loss blew up last time", "diverged with the higher lr"]
            if noisy: r += ["val loss was noisy", "val curve super jumpy"]
            if s.get("val_loss_up"): r += ["val loss creeping up late in training"]
            r += ["more stable training hopefully", "lr probably too high"]
    elif param == "batch_size":
        if up:
            if noisy: r += ["val loss was noisy", "smoother gradients"]
            r += ["faster epochs", "better GPU utilization", "bigger batches should be smoother"]
        else:
            if kind == "oom": r += ["parent OOM'd", "OOM on the last one", "ran out of GPU memory"]
            r += ["smaller batches might generalize better", "more updates per epoch", "more gradient noise as regularizer"]
    elif param in ("weight_decay", "max_dropout"):
        if up:
            if overfit: r += [f"overfitting (train/val gap {gap:.0f} pts)" if gap and gap > 3 else "overfitting",
                              "val loss going up while train keeps dropping", "clearly overfitting"]
            r += ["more regularization", "maybe it overfits"]
        else:
            if s.get("val_acc") is not None: r += [f"underfitting, val acc stuck around {s['val_acc']:.0f}%"]
            r += ["too much regularization?", "less reg", "model seems underfit"]
    elif param in ("max_units", "num_layers"):
        if up:
            r += ["more capacity", "model seems too small", "underfitting?"]
        else:
            if kind == "oom": r += ["parent OOM'd, shrinking the model", "smaller net to fit in memory"]
            if overfit: r += ["overfitting, smaller net", "too much capacity"]
            r += ["cheaper model", "smaller model, faster", "check if we need that much capacity"]
    elif param == "momentum":
        r += (["more momentum to speed things up", "try heavier momentum"] if up
              else ["momentum too high? oscillating", "less momentum, curve was bouncy"])
    return r or ["just exploring"]


def _verb(param: str, up: bool) -> str:
    if param in ("max_units", "num_layers"):
        return "bigger" if up else "smaller"
    return "higher" if up else "lower"


def make_note(child: dict, parent: dict | None, parent_name: str | None, parent_symptoms: dict,
              norm_diff: dict[str, float], dataset: str, rng: np.random.Generator) -> str:
    """norm_diff: param -> signed normalized difference child - parent (in lineage space)."""
    if parent is None:
        return str(rng.choice([
            "baseline", "baseline sweep", f"first random-search batch on {dataset}",
            "sanity check, default-ish ranges", f"{dataset}: initial sweep, nothing fancy",
            "random config from the sweep", "baseline for comparison", "rs sweep v1",
            "just getting a feel for the lr range",
        ]))
    order = sorted(norm_diff, key=lambda k: -abs(norm_diff[k]))
    p = order[0]
    p2 = order[1] if len(order) > 1 else None
    up = norm_diff[p] > 0
    reason = str(rng.choice(_reasons(p, up, parent_symptoms)))
    old, new = fmt(p, parent[p]), fmt(p, child[p])
    s, l, v = SHORT[p], LONG[p], _verb(p, up)
    arrow = str(rng.choice(["->", "->", "→", "to"]))
    templates = [
        f"trying {v} {s} {old} {arrow} {new} since {reason}",
        f"{s} {old}->{new}. {reason[0].upper() + reason[1:]}.",
        f"hypothesis: {reason}, so a {v} {l} ({old} {arrow} {new}) should help",
        f"same as {parent_name} but {s}={new}",
        f"{s} {new}",
        f"{v} {s}",
        f"{reason}... try {s} {new}",
        f"{v} {l} {arrow} {new}, {reason}? lets see",
        f"rerun of {parent_name} w/ {s}={new}",
        f"Following up on {parent_name}: {reason}. Changing {l} from {old} to {new}.",
        f"{s}: {old} -> {new} ({reason})",
    ]
    if p2 is not None and abs(norm_diff[p2]) > 0.15:
        u2 = norm_diff[p2] > 0
        templates += [
            f"{v} {s} ({new}) + {_verb(p2, u2)} {SHORT[p2]} ({fmt(p2, child[p2])}), {reason}",
            f"follow-up on {parent_name}: {reason}. changing {s} {old}->{new}, also {SHORT[p2]} "
            f"{fmt(p2, parent[p2])}->{fmt(p2, child[p2])}",
        ]
    note = str(rng.choice(templates))
    if rng.random() < 0.15:   # sloppy: lowercase, no trailing punctuation, typo
        note = note.lower().rstrip(".")
        note = note.replace("the ", "teh ", 1) if rng.random() < 0.3 else note
    return note


def lineage_space(configs, params: list[str]) -> np.ndarray:
    """Configs -> matrix in [0,1]^d (log scale for LOG_HPS), constant params dropped by caller."""
    cols = []
    for p in params:
        x = configs[p].astype(float).to_numpy()
        if p in LOG_HPS:
            x = np.log(np.maximum(x, 1e-12))
        lo, hi = x.min(), x.max()
        cols.append((x - lo) / (hi - lo) if hi > lo else np.zeros_like(x))
    return np.stack(cols, axis=1) if cols else np.zeros((len(configs), 0))
