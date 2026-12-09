"""Synthetic mirror with known effects, for effect / analyze / query / metric-family tests.

* `ablation` (id 30): a name token `aug` adds +0.05 to val_acc in every config; configs vary lr (big effect)
  and depth (none); 3 seeds per config (replicates, noise sd 0.004); `use_aug` re-encodes the token;
  `out_dir` is unique per run; one crashed run.
* `confounded` (id 31): the token `big` always comes with a larger lr: no exact matched pairs.
* `autonamed` (id 32): MLflow-style generated names (adjective-animal-n) whose words recur by chance.
* `metrics2` (id 33): two plausible main metrics that disagree on the best run (val_loss vs val_f1),
  aliases of one quantity under two keys (eval/wer vs eval_wer), and a metric without a direction word
  that co-moves with val_f1.
* `sweep` (id 34): 60 random-search runs where only `lr` matters (quadratic in log lr), `width` and `opt`
  are noise; for importance.
"""
from __future__ import annotations

import numpy as np

from generic_data import ADJ, ANIMALS, Mirror

ABL = ("30", "ablation")
CONF = ("31", "confounded")
AUTO = ("32", "autonamed")
MET = ("33", "metrics2")
SWEEP = ("34", "sweep")


def curve(final: float, n: int = 6, up: bool = True) -> list[float]:
    start = final - 0.3 if up else final + 0.3
    return list(np.linspace(start, final, n))


def build(path=":memory:") -> Mirror:
    rng = np.random.default_rng(11)
    m = Mirror(path)
    k = 0
    for lr in (0.01, 0.001):
        for depth in (2, 4):
            for aug in (False, True):
                for seed in (1, 2, 3):
                    k += 1
                    acc = 0.70 + (0.05 if aug else 0) + (0.08 if lr == 0.001 else 0) + rng.normal(0, 0.004)
                    name = f"net{'-aug' if aug else ''}-lr{lr}-depth{depth}-s{seed}"
                    m.add(f"a{k}", ABL, name, {"val_acc": curve(acc), "train_loss": curve(0.5 - acc / 2, up=False)},
                          params={"lr": lr, "depth": depth, "seed": seed, "use_aug": str(aug),
                                  "out_dir": f"/scratch/job{1000 + k}"})
    m.add("a_crash", ABL, "net-aug-lr0.1-depth2-s1", {}, params={"lr": 0.1, "depth": 2, "seed": 1,
                                                                  "use_aug": "True", "out_dir": "/scratch/x"},
          status="FAILED", err=("RuntimeError", "CUDA out of memory"))
    # confounded: `big` always with lr 0.1 (others lr 0.01); depth varies on both sides
    for i, (big, depth) in enumerate([(False, 2), (False, 3), (True, 4), (True, 5), (False, 6), (True, 7)]):
        acc = 0.6 + (0.1 if big else 0) + 0.001 * depth
        m.add(f"c{i}", CONF, f"model{'-big' if big else ''}-v{i}", {"val_acc": curve(acc)},
              params={"lr": 0.1 if big else 0.01, "depth": depth})
    # auto-named: generated names, two params, one effect
    for i in range(12):
        name = f"{ADJ[i % len(ADJ)]}-{ANIMALS[(i * 5) % len(ANIMALS)]}-{100 + i}"
        m.add(f"n{i}", AUTO, name, {"val_acc": curve(0.5 + 0.01 * i)}, params={"lr": 0.001 * (1 + i % 3),
                                                                                "bs": 16 * (1 + i % 2)})
    # two main metrics that disagree; aliases; co-moving metric without a direction word
    for i in range(8):
        f1 = 0.5 + 0.05 * i
        loss = 0.9 - 0.05 * ((i + 4) % 8)  # best loss at i=3, best f1 at i=7
        mets = {"val_f1": curve(f1), "val_loss": curve(loss, up=False), "zeta_val": curve(2 * f1 + 1)}
        mets["eval/wer" if i % 2 else "eval_wer"] = curve(1 - f1, up=False)
        m.add(f"m{i}", MET, f"run-{i}", mets, params={"lr": 0.001 * (i + 1)})
    # random search: only lr matters
    for i in range(60):
        lr = float(10 ** rng.uniform(-4, -1))
        width = int(rng.choice([64, 128, 256]))
        opt = str(rng.choice(["adam", "sgd"]))
        acc = 0.9 - 0.08 * (np.log10(lr) + 2.5) ** 2 + rng.normal(0, 0.005)
        m.add(f"s{i}", SWEEP, f"trial-{i}", {"val_acc": curve(acc)},
              params={"lr": f"{lr:.4g}", "width": width, "opt": opt})
    return m
