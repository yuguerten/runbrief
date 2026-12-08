"""Deterministic import plan: which configs, in which order and when, with which failures, parents and notes.

Everything here is pure (no MLflow), so it can be tested and is reproducible for a given seed.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from .failures import Injection, STATUS, apply_injection, choose_victims, crash_message, oom_message, \
    plan_injection, slurm_message
from .lcbench import NUMERIC_HPS, DatasetData, first_inf_epoch
from .notes import lineage_space, make_note, symptoms

BASE_TIME = datetime(2026, 11, 23, 9, 0, tzinfo=timezone.utc)   # a Monday morning
N_GPUS = 4
LINEAGE_RATE = 0.70
NOTE_RATE_WITH_PARENT = 0.50
NOTE_RATE_NO_PARENT = 0.20


@dataclass
class RunPlan:
    dataset: str
    experiment_name: str
    config_id: int
    run_name: str
    params: dict
    batch: int
    status: str = "FINISHED"
    injection: Injection | None = None
    real_divergence_epoch: int | None = None
    parent: int | None = None          # index into the experiment's plan list
    note: str | None = None
    curve: dict = field(default_factory=dict)     # metric -> logged values (epoch = position)
    start_ms: int = 0
    end_ms: int | None = None
    epoch_ts: list[int] = field(default_factory=list)  # timestamp per logged epoch

    @property
    def error_type(self):
        return self.injection.error_type if self.injection else None

    @property
    def error_message(self):
        return self.injection.error_message if self.injection else None


def experiment_name(dataset: str) -> str:
    return f"lcbench/{dataset}"


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _rngs(seed: int, dataset: str, n: int) -> list[np.random.Generator]:
    ss = np.random.SeedSequence([seed, zlib.crc32(dataset.encode())])
    return [np.random.default_rng(s) for s in ss.spawn(n)]


def plan_dataset(data: DatasetData, runs: int, seed: int, failure_rate: float, exp_index: int = 0) -> list[RunPlan]:
    r_sel, r_batch, r_fail, r_time, r_lin, r_note = _rngs(seed, data.name, 6)
    all_ids = data.configs.index.to_numpy()
    real_div = {int(c): e for c in all_ids if (e := first_inf_epoch(data.curves[int(c)])) is not None}

    # 1. sample configs; LCBench's real divergences are always included (they are rare and valuable).
    n = min(runs, len(all_ids))
    forced = sorted(real_div)[:n]
    rest = np.array([c for c in all_ids if c not in real_div])
    picked = forced + r_sel.choice(rest, size=n - len(forced), replace=False).tolist()
    picked = [int(picked[i]) for i in r_sel.permutation(len(picked))]

    # 2. split into sweep batches
    batches, b, i = [], 0, 0
    while i < n:
        size = int(r_batch.integers(8, 31)) if b else int(r_batch.integers(10, 21))
        batches += [b] * min(size, n - i)
        i += size
        b += 1

    plans = []
    for cid, bt in zip(picked, batches):
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in data.configs.loc[cid, data.param_names].items()}
        plans.append(RunPlan(data.name, experiment_name(data.name), cid, f"cfg-{cid}", params, bt,
                             real_divergence_epoch=real_div.get(cid)))

    # 3. failures (real divergences are left untouched)
    eligible = [p.config_id for p in plans if p.real_divergence_epoch is None]
    durations = {c: float(np.nanmax(data.curves[c]["time"])) for c in eligible if "time" in data.curves[c]}
    victims = choose_victims(data.configs, eligible, failure_rate, r_fail, durations)
    for p in plans:
        full = data.curves[p.config_id]
        n_ep = len(full["time"]) if "time" in full else len(next(iter(full.values())))
        if p.config_id in victims:
            p.injection = plan_injection(victims[p.config_id], n_ep, r_fail)
            p.status = p.injection.status
        p.curve = apply_injection(full, p.injection, data.n_classes, r_fail)

    # 4. schedule: batches launched by a person over a few days, N_GPUS runs in parallel per batch
    t = BASE_TIME + timedelta(days=float(r_time.uniform(0, 1.5)) + 0.25 * exp_index, hours=float(r_time.uniform(0, 3)))
    for bt in range(b):
        members = [p for p in plans if p.batch == bt]
        slots = [t] * N_GPUS
        for p in members:
            s = int(np.argmin(slots))
            start = slots[s] + timedelta(seconds=float(r_time.uniform(1, 15)))
            setup = float(r_time.uniform(3, 25))
            times = p.curve.get("time", np.zeros(0))
            p.start_ms = _ms(start)
            p.epoch_ts = [p.start_ms + int((setup + float(x)) * 1000) for x in times]
            last = p.epoch_ts[-1] if p.epoch_ts else p.start_ms + int(setup * 1000)
            kind = p.injection.kind if p.injection else None
            if kind == "time_limit":
                ep_dur = float(np.median(np.diff(data.curves[p.config_id]["time"])))
                last += int(ep_dur * float(r_time.uniform(0.2, 0.95)) * 1000)
            p.end_ms = None if kind == "stalled" else last + int(float(r_time.uniform(0.3, 4.0)) * 1000)
            slots[s] = datetime.fromtimestamp((p.end_ms or last) / 1000, tz=timezone.utc)
        makespan = max(slots) - t
        nxt = t + makespan * float(r_time.uniform(1.0, 1.3)) + timedelta(hours=float(r_time.uniform(0.5, 6)))
        if not (8 <= nxt.hour < 23) and r_time.random() < 0.75:   # usually wait for the next morning
            day = nxt.date() if nxt.hour < 8 else nxt.date() + timedelta(days=1)
            nxt = datetime(day.year, day.month, day.day, 8, 30, tzinfo=timezone.utc) + \
                timedelta(minutes=float(r_time.uniform(0, 120)))
        t = nxt

    # 5. error messages (need end times)
    for p in plans:
        inj = p.injection
        if inj is None:
            continue
        if inj.kind == "oom":
            inj.error_type, inj.error_message = "torch.cuda.OutOfMemoryError", oom_message(p.params, r_fail)
        elif inj.kind == "nan_divergence":
            inj.error_type = "FloatingPointError"
            inj.error_message = str(r_fail.choice([
                f"Loss is NaN at epoch {inj.last_epoch}, stopping training.",
                f"Loss is NaN (epoch {inj.last_epoch}). Aborting.",
                "Loss is NaN",
            ]))
        elif inj.kind == "time_limit":
            inj.error_type, inj.error_message = "SlurmTimeLimit", slurm_message(p.end_ms, r_fail)
        elif inj.kind == "crash":
            inj.error_type, inj.error_message = crash_message(p.params, inj.epoch, p.run_name, r_fail)
        inj.details = {"error_type": inj.error_type, "last_logged_epoch": inj.last_epoch}
        if inj.kind == "oom":
            inj.details.update(batch_size=p.params.get("batch_size"), max_units=p.params.get("max_units"))
        if inj.kind == "nan_divergence":
            inj.details.update(learning_rate=p.params.get("learning_rate"))

    # 6. lineage: nearest earlier-batch config in normalized hyperparameter space
    hps = [h for h in NUMERIC_HPS if h in data.configs.columns and data.configs[h].nunique() > 1]
    X = lineage_space(data.configs.loc[[p.config_id for p in plans]], hps)
    later = [i for i, p in enumerate(plans) if p.batch > 0]
    p_parent = min(1.0, LINEAGE_RATE * n / max(1, len(later)))
    for i in later:
        if r_lin.random() >= p_parent:
            continue
        cand = [j for j in range(i) if plans[j].batch < plans[i].batch]
        d = np.linalg.norm(X[cand] - X[i], axis=1)
        plans[i].parent = cand[int(np.argmin(d))]

    # 7. notes
    for i, p in enumerate(plans):
        has_parent = p.parent is not None
        if r_note.random() >= (NOTE_RATE_WITH_PARENT if has_parent else NOTE_RATE_NO_PARENT):
            continue
        if has_parent:
            par = plans[p.parent]
            diff = {h: float(X[i, k] - X[p.parent, k]) for k, h in enumerate(hps)}
            sym = symptoms(par.curve, par.injection.kind if par.injection else None)
            p.note = make_note(p.params, par.params, par.run_name, sym, diff, data.name, r_note)
        else:
            p.note = make_note(p.params, None, None, {}, {}, data.name, r_note)
    return plans
