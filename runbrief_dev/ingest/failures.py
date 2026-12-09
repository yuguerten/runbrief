"""Failure injection: choosing victims, mutating curves, and realistic error messages."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .lcbench import ACC_METRICS, BAL_ACC_METRICS, LOSS_METRICS

KINDS = ["oom", "nan_divergence", "time_limit", "stalled", "crash"]
KIND_WEIGHTS = {"oom": 0.25, "nan_divergence": 0.25, "time_limit": 0.2, "stalled": 0.1, "crash": 0.2}
STATUS = {"oom": "FAILED", "nan_divergence": "FAILED", "time_limit": "KILLED", "stalled": "RUNNING", "crash": "FAILED"}


@dataclass
class Injection:
    kind: str
    epoch: int                 # first epoch affected (first missing epoch, or first NaN epoch)
    last_epoch: int            # last epoch that is logged (-1 = nothing logged)
    status: str
    error_type: str | None = None
    error_message: str | None = None
    details: dict = field(default_factory=dict)


def allocate_counts(n_total: int, rng: np.random.Generator) -> dict[str, int]:
    """Split n_total over KINDS: multinomial draw around KIND_WEIGHTS (so experiments differ a bit)."""
    counts = rng.multinomial(n_total, [KIND_WEIGHTS[k] for k in KINDS])
    return dict(zip(KINDS, counts.tolist()))


def _rank_weights(values: np.ndarray, power: float) -> np.ndarray:
    r = pd.Series(values).rank(method="average").to_numpy() / len(values)
    w = r ** power
    return w / w.sum()


def choose_victims(configs: pd.DataFrame, eligible: list[int], failure_rate: float,
                   rng: np.random.Generator, durations: dict[int, float] | None = None) -> dict[int, str]:
    """Map config_id -> kind. oom is biased toward big batch_size*max_units, NaN toward high lr,
    time_limit toward the longest-running configs (when `durations` is given)."""
    n_total = int(rng.binomial(len(eligible), failure_rate))  # ~failure_rate, varies per experiment
    counts = allocate_counts(n_total, rng)
    pool = list(eligible)
    out: dict[int, str] = {}

    def take(kind: str, weights: np.ndarray | None):
        nonlocal pool
        n = min(counts[kind], len(pool))
        if n <= 0:
            return
        idx = rng.choice(len(pool), size=n, replace=False, p=weights)
        for i in idx:
            out[pool[i]] = kind
        chosen = set(idx.tolist())
        pool = [c for j, c in enumerate(pool) if j not in chosen]

    def col(name, default=1.0):
        if name in configs.columns:
            return configs.loc[pool, name].astype(float).to_numpy()
        return np.full(len(pool), default)

    take("oom", _rank_weights(col("batch_size") * col("max_units"), 6) if pool else None)
    take("nan_divergence", _rank_weights(col("learning_rate") * (1 + col("momentum", 0.0)), 5) if pool else None)
    if durations and pool:
        take("time_limit", _rank_weights(np.array([durations.get(c, 0.0) for c in pool]), 3))
    for kind in (["stalled", "crash"] if durations else ["time_limit", "stalled", "crash"]):
        take(kind, None)
    return out


# ---------------------------------------------------------------- messages

_CRASHES = [
    ("RuntimeError",
     '  File "/home/{user}/proj/train.py", line 214, in train_epoch\n    for xb, yb in loader:\n'
     '  File "/opt/conda/lib/python3.11/site-packages/torch/utils/data/dataloader.py", line 1329, in _next_data\n'
     '    idx, data = self._get_data()\n',
     "DataLoader worker (pid {pid}) is killed by signal: Killed. "),
    ("ValueError",
     '  File "/home/{user}/proj/train.py", line 221, in train_epoch\n    loss = criterion(out, yb)\n'
     '  File "/opt/conda/lib/python3.11/site-packages/torch/nn/functional.py", line 3104, in cross_entropy\n'
     '    return torch._C._nn.cross_entropy_loss(input, target, weight, _Reduction.get_enum(reduction), ignore_index, label_smoothing)\n',
     "Expected input batch_size ({bs}) to match target batch_size ({bs_m1})."),
    ("OSError",
     '  File "/home/{user}/proj/train.py", line 260, in main\n    save_checkpoint(model, opt, epoch, ckpt_dir)\n'
     '  File "/home/{user}/proj/utils.py", line 41, in save_checkpoint\n    torch.save(state, path)\n',
     "[Errno 28] No space left on device: '/scratch/{user}/ckpt/{run}/epoch_{epoch:03d}.pt'"),
    ("KeyError",
     '  File "/home/{user}/proj/train.py", line 248, in main\n    sched_state = ckpt["scheduler"]\n',
     "'scheduler'"),
    ("RuntimeError",
     '  File "/home/{user}/proj/train.py", line 225, in train_epoch\n    loss.backward()\n'
     '  File "/opt/conda/lib/python3.11/site-packages/torch/_tensor.py", line 581, in backward\n'
     '    torch.autograd.backward(\n',
     "CUDA error: an illegal memory access was encountered\nCUDA kernel errors might be asynchronously reported "
     "at some other API call, so the stacktrace below might be incorrect.\nFor debugging consider passing CUDA_LAUNCH_BLOCKING=1"),
    ("ConnectionResetError",
     '  File "/home/{user}/proj/train.py", line 233, in train_epoch\n    logger.log_metrics(stats, step=epoch)\n'
     '  File "/opt/conda/lib/python3.11/site-packages/urllib3/connectionpool.py", line 789, in urlopen\n'
     '    response = self._make_request(\n',
     "[Errno 104] Connection reset by peer"),
]


def _fmt_ts(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def oom_message(params: dict, rng: np.random.Generator) -> str:
    total = float(rng.choice([10.75, 15.77, 23.65, 39.39]))
    bs, units = float(params.get("batch_size", 256)), float(params.get("max_units", 512))
    tried = max(0.05, bs * units / 512 / 1024 * float(rng.uniform(4, 12)))
    free = float(rng.uniform(0.1, 0.9)) * min(tried, 1.0) * 1024
    used = total - free / 1024
    alloc = used * float(rng.uniform(0.82, 0.95))
    tried_s = f"{tried:.2f} GiB" if tried >= 1 else f"{tried * 1024:.2f} MiB"
    return (f"CUDA out of memory. Tried to allocate {tried_s}. GPU 0 has a total capacity of {total:.2f} GiB "
            f"of which {free:.2f} MiB is free. Including non-PyTorch memory, this process has {used:.2f} GiB "
            f"memory in use. Of the allocated memory {alloc:.2f} GiB is allocated by PyTorch, and "
            f"{used - alloc:.2f} GiB is reserved by PyTorch but unallocated. If reserved but unallocated memory "
            "is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  "
            "See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)")


def slurm_message(end_ms: int, rng: np.random.Generator) -> str:
    job = int(rng.integers(41000, 59000))
    node = f"gpu-node-{int(rng.integers(1, 17)):02d}"
    return f"slurmstepd: error: *** JOB {job} ON {node} CANCELLED AT {_fmt_ts(end_ms)} DUE TO TIME LIMIT ***"


def crash_message(params: dict, epoch: int, run_name: str, rng: np.random.Generator) -> tuple[str, str]:
    etype, frames, msg = _CRASHES[int(rng.integers(len(_CRASHES)))]
    bs = int(params.get("batch_size", 64))
    fill = dict(user="mlexp", pid=int(rng.integers(2000, 60000)), bs=bs, bs_m1=max(1, bs - int(rng.integers(1, 9))),
                run=run_name, epoch=epoch)
    tb = ("Traceback (most recent call last):\n"
          '  File "/home/{user}/proj/train.py", line 301, in <module>\n    main(args)\n' + frames).format(**fill)
    return etype, tb + f"{etype}: " + msg.format(**fill)


# ---------------------------------------------------------------- planning one injection

def plan_injection(kind: str, n_epochs: int, rng: np.random.Generator) -> Injection:
    last = n_epochs - 1
    if kind == "oom":
        k = int(rng.choice([0, 1, 2], p=[0.5, 0.3, 0.2]))
        return Injection(kind, k, k - 1, STATUS[kind])
    if kind == "nan_divergence":
        k = int(rng.integers(3, max(4, last - 5)))
        extra = int(rng.integers(0, 4))   # a few NaN epochs get logged before the NaN guard fires
        return Injection(kind, k, min(last, k + extra), STATUS[kind])
    if kind == "time_limit":
        k = int(rng.integers(min(8, last), max(9, last - 5)))
        return Injection(kind, k, k - 1, STATUS[kind])
    if kind == "stalled":
        k = int(rng.integers(min(2, last), max(3, last - 2)))
        return Injection(kind, k, k - 1, STATUS[kind])
    if kind == "crash":
        k = int(rng.integers(1, max(2, last)))
        return Injection(kind, k, k - 1, STATUS[kind])
    raise ValueError(kind)


def apply_injection(curve: dict[str, np.ndarray], inj: Injection | None, n_classes: int,
                    rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Return the curve as it would be logged (truncated / corrupted). Never mutates the input."""
    if inj is None:
        return {m: v.copy() for m, v in curve.items()}
    n = inj.last_epoch + 1
    out = {m: v[:n].copy() for m, v in curve.items()}
    if inj.kind == "nan_divergence" and n > inj.epoch:
        sl = slice(inj.epoch, n)
        m = n - inj.epoch
        chance = 100.0 / max(n_classes, 2)
        for k in LOSS_METRICS:
            if k in out:
                out[k][sl] = np.nan
        for k in ACC_METRICS:
            if k in out:
                out[k][sl] = np.clip(chance + rng.normal(0, chance * 0.03, m), 0, 100)
        for k in BAL_ACC_METRICS:
            if k in out:
                out[k][sl] = 1.0 / max(n_classes, 2)
    return out
