"""SIMULATED vision-language-model training runs, logged exactly like a real HPC fine-tuning job.

Nothing here trains a model. Metric VALUES come from simple parametric dynamics (power-law
loss, warmup + cosine LR, saturating eval curves, injected loss spikes, divergence, overfitting).
Everything else is real MLflow: experiments, runs with explicit start/end times, params as an
HF-Trainer/LLaVA script logs them, ``log_batch`` with per-point timestamps and global steps,
MLflow-style ``system/*`` metrics on their own sample counter, terminal statuses, and the tags a
SLURM wrapper would set. Every experiment carries ``dataset.simulated=true``.

Experiments:
* ``vlm/pretrain-projector``: stage-1 projector alignment, MLflow default run names.
* ``vlm/sft-llava-style``: stage-2 full fine-tuning, descriptive run names, most failure events.
* ``vlm/lora-ablation``: LoRA rank / lr ablation with ``runbrief.primary_metric=eval/mmmu_acc``.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np  # noqa: E402
from mlflow.entities import Metric, Param, RunTag  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from .domain_common import create_experiment, log_metrics, prepare_store, write_ground_truth  # noqa: E402

EXP_PT = "vlm/pretrain-projector"
EXP_SFT = "vlm/sft-llava-style"
EXP_LORA = "vlm/lora-ablation"
NOW_MS = 1795_000_000_000  # 2026-11-17 ~08:53 UTC: the dataset's "now"
HOUR = 3_600_000

# eval suite: (final value at quality 0, sensitivity to quality, start fraction, unit scale)
EVALS = {
    "eval/vqav2_acc": (76.0, 3.0, 0.55),
    "eval/textvqa_acc": (56.0, 6.0, 0.45),
    "eval/gqa_acc": (61.0, 2.5, 0.6),
    "eval/coco_caption_cider": (1.08, 0.08, 0.5),
    "eval/mmmu_acc": (34.0, 2.5, 0.85),
    "eval/pope_f1": (0.855, 0.015, 0.8),
}
BASE_Q = {"lmsys/vicuna-7b-v1.5": 0.0, "mistralai/Mistral-7B-Instruct-v0.2": 0.25, "Qwen/Qwen2-7B-Instruct": 0.5,
          "lmsys/vicuna-13b-v1.5": 0.45}
ENC_Q = {"openai/clip-vit-large-patch14-336": 0.0, "google/siglip-so400m-patch14-384": 0.3}
MIX_Q = {"llava-pretrain-558k": 0.0, "sharegpt4v-pt-1.2m": 0.3, "llava-665k": 0.0,
         "llava-665k+sharegpt4v-sft": 0.25, "llava-665k+docvqa+chartqa": 0.2}


@dataclass
class Spec:
    exp: str
    name: str | None  # None -> MLflow generates a random name
    params: dict
    max_steps: int
    seed: int
    stage: str = "sft"  # pretrain | sft | lora
    start_step: int = 0  # resumed runs continue the global step
    stop_at: int | None = None  # last logged step for runs that do not finish
    outcome: str = "finished"  # finished | preempted | timeout | nccl | oom | diverged | zombie | user_killed
    error_tags: bool = True
    spikes: list[int] = field(default_factory=list)
    overfit_on: str | None = None  # eval metric that peaks and declines
    resume_of: int | None = None  # index into the spec list
    start_ms: int = 0
    note: str | None = None
    quality_bonus: float = 0.0


# ----------------------------------------------------------------------------- dynamics


def quality(p: dict) -> float:
    q = BASE_Q.get(p.get("base_model"), 0) + ENC_Q.get(p.get("vision_encoder"), 0) + MIX_Q.get(p.get("data_mix"), 0)
    res = int(p.get("image_resolution", 336))
    q += 0.25 * math.log2(res / 336)
    lr = float(p["learning_rate"])
    opt = {"pretrain": 1e-3, "sft": 2e-5, "lora": 2e-4}[p["_stage"]]
    q -= 0.35 * abs(math.log10(lr / opt))
    if p["_stage"] == "lora":
        r = int(p["lora_r"])
        q += 0.3 * min(math.log2(r / 8), 3) / 3 - 0.15
    if str(p.get("freeze_vision_tower")) == "False":
        q += 0.1
    return q


def lr_at(s: np.ndarray, peak: float, warmup: int, total: int, min_ratio: float = 0.0) -> np.ndarray:
    warm = peak * np.minimum(1.0, (s + 1) / max(1, warmup))
    prog = np.clip((s - warmup) / max(1, total - warmup), 0, 1)
    cos = peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + np.cos(np.pi * prog)))
    return np.where(s < warmup, warm, cos)


def train_curves(sp: Spec, steps: np.ndarray, q: float, rng) -> dict[str, np.ndarray]:
    T = sp.max_steps
    p = sp.params
    if sp.stage == "pretrain":
        init, floor, tau = 5.6, 2.15 - 0.15 * q, 150
    else:
        init, floor, tau = 1.9, 0.92 - 0.08 * q, 400
    loss = floor + (init - floor) * (1 + steps / tau) ** -0.6
    loss -= 0.04 * floor * (steps / T) ** 2  # LR annealing bonus at the end of cosine
    loss *= np.exp(rng.normal(0, 0.035, len(steps)))
    gn = (0.35 + 1.6 * np.exp(-steps / (0.05 * T))) * np.exp(rng.normal(0, 0.25, len(steps)))
    for s0 in sp.spikes:  # loss spike + grad-norm burst, then recovery over ~300 steps
        d = steps - s0
        dd = np.clip(d, 0, None)
        loss += 1.8 * floor * np.where(d >= 0, np.exp(-dd / 120.0), 0.0)
        gn += 25 * np.where(d >= 0, np.exp(-dd / 40.0), 0.0)
    if sp.outcome == "diverged":
        d0 = sp.stop_at - 900
        x = np.clip(steps - d0, 0, None)
        loss = loss + 0.01 * (np.exp(x / 150.0) - 1)
        gn = gn * np.exp(x / 120.0)
        bad = steps >= sp.stop_at - 20
        loss[bad] = np.nan
        gn[bad] = np.inf
    warm = int(float(p.get("warmup_ratio", 0.03)) * T)
    lr = lr_at(steps.astype(float), float(p["learning_rate"]), warm, T)
    return {"train/loss": loss, "train/grad_norm": gn, "train/lr": lr,
            "train/epoch": steps / (T / float(p.get("num_train_epochs", 1)))}


def eval_curves(sp: Spec, steps: np.ndarray, q: float, rng) -> dict[str, np.ndarray]:
    T = sp.max_steps
    prog = steps / T
    out = {}
    sat = (1 - np.exp(-4 * prog)) / (1 - np.exp(-4))
    names = list(EVALS) if sp.stage != "pretrain" else ["eval/coco_caption_cider"]
    for k in names:
        base, sens, start = EVALS[k]
        final = base + sens * q
        if sp.stage == "pretrain":
            final *= 0.55
        v = final * (start + (1 - start) * sat)
        if sp.overfit_on == k:
            peak = 0.55
            v = v - final * 0.11 * (np.clip(prog - peak, 0, None) / (1 - peak)) ** 1.3
        noise = 0.004 * final
        out[k] = v + rng.normal(0, noise, len(steps))
    floor = (1.05 if sp.stage != "pretrain" else 2.2) - 0.06 * q
    el = floor + 0.9 * (1 + steps / 500) ** -0.7
    if sp.overfit_on:
        el = el + 0.25 * np.clip(prog - 0.5, 0, None) ** 1.5
    out["eval/loss"] = el + rng.normal(0, 0.004, len(steps))
    if sp.outcome == "diverged":
        late = steps > sp.stop_at - 1500
        for k in out:
            out[k] = np.where(late, out[k] * (0.85 if k != "eval/loss" else 1.6), out[k])
    return out


def sec_per_step(p: dict) -> float:
    full = p["_stage"] == "sft"
    return (6.0 * (int(p["global_batch_size"]) / 128) * (int(p.get("image_resolution", 336)) / 336) ** 2
            / (int(p["num_gpus"]) / 8) * (1.7 if full else 1.0) * (0.6 if p["_stage"] == "pretrain" else 1.0))


def log_interval(T: int) -> int:
    return 10 if T <= 20_000 else 25


# ----------------------------------------------------------------------------- specs


def _hf(stage: str, **kw) -> dict:
    p = {"_stage": stage, "base_model": "lmsys/vicuna-7b-v1.5", "vision_encoder": "openai/clip-vit-large-patch14-336",
         "mm_projector_type": "mlp2x_gelu", "image_resolution": 336, "global_batch_size": 64, "num_gpus": 8,
         "per_device_train_batch_size": 8, "gradient_accumulation_steps": 1, "learning_rate": 2e-5,
         "lr_scheduler_type": "cosine", "warmup_ratio": 0.03, "weight_decay": 0.0, "bf16": True,
         "deepspeed": "zero3.json", "model_max_length": 2048, "num_train_epochs": 1,
         "data_mix": "llava-665k", "freeze_vision_tower": True, "save_steps": 1000, "seed": 42,
         "gradient_checkpointing": True}
    if stage == "pretrain":
        p.update(learning_rate=1e-3, global_batch_size=128, data_mix="llava-pretrain-558k",
                 tune_mm_mlp_adapter=True, deepspeed="zero2.json", per_device_train_batch_size=32)
    if stage == "lora":
        p.update(learning_rate=2e-4, lora_enable=True, lora_r=64, lora_alpha=128, lora_dropout=0.05,
                 deepspeed="zero2.json")
    p.update(kw)
    gb, ng = int(p["global_batch_size"]), int(p["num_gpus"])
    p["gradient_accumulation_steps"] = max(1, gb // (ng * int(p["per_device_train_batch_size"])))
    return p


def _short(m: str) -> str:
    return {"lmsys/vicuna-7b-v1.5": "vicuna7b", "mistralai/Mistral-7B-Instruct-v0.2": "mistral7b",
            "Qwen/Qwen2-7B-Instruct": "qwen2-7b", "lmsys/vicuna-13b-v1.5": "vicuna13b",
            "openai/clip-vit-large-patch14-336": "clip336",
            "google/siglip-so400m-patch14-384": "siglip384"}.get(m, m)


def _lrs(x: float) -> str:
    return f"{x:.0e}".replace("e-0", "e-")


def build_specs(small: bool = False) -> list[Spec]:
    rng = np.random.default_rng(7)
    S: list[Spec] = []

    def add(sp: Spec) -> int:
        S.append(sp)
        return len(S) - 1

    # ---- stage 1: projector pretraining (default names)
    pt = [
        dict(), dict(learning_rate=2e-3), dict(vision_encoder="google/siglip-so400m-patch14-384", image_resolution=384),
        dict(mm_projector_type="linear"), dict(data_mix="sharegpt4v-pt-1.2m"),
        dict(base_model="Qwen/Qwen2-7B-Instruct"), dict(base_model="mistralai/Mistral-7B-Instruct-v0.2"),
        dict(base_model="Qwen/Qwen2-7B-Instruct", vision_encoder="google/siglip-so400m-patch14-384",
             image_resolution=384),
    ]
    for i, kw in enumerate(pt):
        p = _hf("pretrain", **kw)
        T = 9_300 if p["data_mix"] == "sharegpt4v-pt-1.2m" else 4_400
        sp = Spec(EXP_PT, None, p, T, 100 + i, stage="pretrain")
        if i == 3:  # NCCL timeout, nothing but status=FAILED
            sp.outcome, sp.stop_at, sp.error_tags = "nccl", 2_730, False
        if i == 4:  # preempted, then resumed from the last checkpoint
            sp.outcome, sp.stop_at = "preempted", 5_480
        j = add(sp)
        if i == 4:
            add(Spec(EXP_PT, None, p, T, 200 + i, stage="pretrain", start_step=5_000, resume_of=j))
    if small:
        S = S[:3]

    # ---- stage 2: full SFT (descriptive names)
    def sft_name(p):
        return (f"llava-{_short(p['base_model'])}-{_short(p['vision_encoder'])}-r{p['image_resolution']}"
                f"-lr{_lrs(p['learning_rate'])}-{p['data_mix'].replace('llava-', '').replace('+', '_')}")
    sft = [
        dict(),
        dict(learning_rate=1e-5),
        dict(learning_rate=5e-5),
        dict(learning_rate=2e-4),  # diverges
        dict(vision_encoder="google/siglip-so400m-patch14-384", image_resolution=384),
        dict(image_resolution=448),
        dict(image_resolution=672),  # OOM
        dict(data_mix="llava-665k+sharegpt4v-sft", num_train_epochs=2),  # long: preempted chain
        dict(data_mix="llava-665k+docvqa+chartqa", num_gpus=16),
        dict(base_model="Qwen/Qwen2-7B-Instruct", vision_encoder="google/siglip-so400m-patch14-384",
             image_resolution=384, data_mix="llava-665k+sharegpt4v-sft", num_gpus=16, num_train_epochs=3),
        dict(base_model="mistralai/Mistral-7B-Instruct-v0.2"),
        dict(freeze_vision_tower=False, learning_rate=2e-5),
        dict(base_model="lmsys/vicuna-13b-v1.5", num_gpus=16),  # NCCL timeout with tags
        dict(base_model="Qwen/Qwen2-7B-Instruct", global_batch_size=128, num_gpus=32, num_train_epochs=4),  # zombie
        dict(base_model="Qwen/Qwen2-7B-Instruct", image_resolution=448, num_gpus=16),  # timeout + resume
        dict(learning_rate=2e-5, seed=43),
    ]
    if small:
        sft = [sft[0], sft[3], sft[6], sft[7], sft[13]]
    for i, kw in enumerate(sft):
        p = _hf("sft", **kw)
        ep = int(p["num_train_epochs"])
        mix_n = {"llava-665k": 665_000, "llava-665k+sharegpt4v-sft": 1_020_000, "llava-665k+docvqa+chartqa": 760_000}
        T = int(round(mix_n[p["data_mix"]] * ep / int(p["global_batch_size"]), -2))
        if small:
            T = min(T, 6_000)
        nm = sft_name(p)
        spikes = sorted(rng.choice(np.arange(int(0.1 * T), int(0.9 * T)), size=rng.integers(0, 3), replace=False).tolist())
        sp = Spec(EXP_SFT, nm, p, T, 300 + i, spikes=[int(x) for x in spikes])
        lr = p["learning_rate"]
        if lr == 2e-4:
            sp.outcome, sp.stop_at, sp.spikes = "diverged", int(0.31 * T), [int(0.12 * T), int(0.2 * T)]
            sp.note = "lr 2e-5 -> 2e-4 to see if 10x speeds up convergence on the 665k mix."
        elif p["image_resolution"] == 672:
            sp.outcome, sp.stop_at = "oom", 0
            sp.note = "Bump resolution 336 -> 672 (anyres-style) for TextVQA/OCR; same batch."
        elif p["data_mix"] == "llava-665k+sharegpt4v-sft" and ep == 2 and not small or (small and i == 3):
            # preempted twice, the third segment finishes; the second segment reuses the same run name
            stop1 = int(0.37 * T) // 10 * 10 + 7 * 10
            sp.outcome, sp.stop_at = "preempted", stop1
            j = add(sp)
            ck1 = stop1 // 1000 * 1000
            stop2 = int(0.71 * T) // 10 * 10 + 430
            sp2 = Spec(EXP_SFT, nm, p, T, 400 + i, start_step=ck1, resume_of=j, outcome="preempted",
                       stop_at=stop2, note=f"Resume from checkpoint-{ck1} after preemption.")
            k = add(sp2)
            add(Spec(EXP_SFT, nm + "-resume2", p, T, 500 + i, start_step=stop2 // 1000 * 1000, resume_of=k,
                     note=f"Second resume, from checkpoint-{stop2 // 1000 * 1000}."))
            continue
        elif p["base_model"] == "lmsys/vicuna-13b-v1.5":
            sp.outcome, sp.stop_at = "nccl", int(0.58 * T) // 10 * 10
        elif int(p["num_gpus"]) == 32:
            sp.outcome, sp.stop_at = "zombie", int(0.44 * T) // 20 * 20
        elif p["image_resolution"] == 448 and p["base_model"].startswith("Qwen"):
            sp.outcome, sp.stop_at = "timeout", int(0.83 * T) // 10 * 10
            j = add(sp)
            add(Spec(EXP_SFT, nm + "-cont", p, T, 600 + i, start_step=sp.stop_at // 1000 * 1000, resume_of=j,
                     note="Continue after hitting the SLURM time limit."))
            continue
        elif i == 4:
            sp.note = "SigLIP so400m @384 instead of CLIP-L @336; everything else as the 665k baseline."
        elif i == 11:
            sp.note = "Unfreeze the vision tower in stage 2 (same lr)."
        elif i == 15:
            sp.note = "Seed rerun of the 665k baseline (seed 42 -> 43) to size run-to-run noise."
        add(sp)

    # ---- LoRA ablation (descriptive names, primary metric declared)
    lora = [(8, 2e-4, 1), (16, 2e-4, 1), (32, 2e-4, 1), (64, 2e-4, 1), (128, 2e-4, 1), (256, 2e-4, 1),
            (64, 1e-4, 1), (64, 5e-4, 1), (128, 1e-4, 1), (256, 5e-4, 3), (128, 2e-4, 3), (64, 2e-4, 1)]
    if small:
        lora = [lora[0], lora[3], lora[9]]
    for i, (r, lr, ep) in enumerate(lora):
        p = _hf("lora", lora_r=r, lora_alpha=2 * r, learning_rate=lr, num_train_epochs=ep,
                seed=42 if i != 11 else 7)
        T = int(round(665_000 * ep / 64, -2))
        if small:
            T = min(T, 6_000)
        nm = f"llava-7b-lora-r{r}-lr{_lrs(lr)}" + (f"-ep{ep}" if ep > 1 else "") + ("-seed7" if i == 11 else "")
        sp = Spec(EXP_LORA, nm, p, T, 700 + i, stage="lora")
        if ep == 3 and r == 256:
            sp.overfit_on = "eval/textvqa_acc"
            sp.note = "3 epochs at r=256, lr 5e-4: does more capacity + longer training keep helping MMMU?"
        if r == 128 and lr == 1e-4:
            sp.outcome, sp.stop_at = "user_killed", int(0.4 * T) // 10 * 10
            sp.note = "Killed by hand: lr 1e-4 clearly slower than 2e-4 at the same step, not worth the GPUs."
        if r == 128 and ep == 3:
            sp.outcome, sp.stop_at = "preempted", int(0.52 * T) // 10 * 10
            j = add(sp)
            add(Spec(EXP_LORA, nm, p, T, 800 + i, stage="lora", start_step=sp.stop_at // 1000 * 1000,
                     resume_of=j))
            continue
        if i == 11:
            sp.note = "Seed rerun of r64 lr2e-4 (seed 42 -> 7)."
        add(sp)

    # ---- schedule: start times over ~3 weeks before NOW; resumed runs start after their predecessor
    t = NOW_MS - 24 * 24 * HOUR
    for i, sp in enumerate(S):
        if sp.resume_of is not None:
            prev = S[sp.resume_of]
            sp.start_ms = run_end_ms(prev) + int(rng.uniform(0.3, 6) * HOUR)
        else:
            sp.start_ms = t
            t += int(rng.uniform(4, 14) * HOUR)
    # the zombie starts ~3 days before the last run ends, so later runs keep logging after it went silent
    for sp in S:
        if sp.outcome == "zombie":
            sp.start_ms = max(run_end_ms(o) for o in S if o is not sp) - 3 * 24 * HOUR
    return S


def run_end_ms(sp: Spec) -> int:
    last = sp.stop_at if sp.stop_at is not None else sp.max_steps
    dur = (last - sp.start_step) * sec_per_step(sp.params) * 1000
    extra = {"nccl": 1_800_000, "preempted": 60_000, "timeout": 30_000}.get(sp.outcome, 120_000)
    return int(sp.start_ms + 600_000 + dur + extra)


# ----------------------------------------------------------------------------- logging

ERRORS = {
    "oom": ("torch.OutOfMemoryError",
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.52 GiB. GPU 0 has a total capacity "
            "of 79.15 GiB of which 1.21 GiB is free. Including non-PyTorch memory, this process has 77.93 GiB "
            "memory in use. Of the allocated memory 74.10 GiB is allocated by PyTorch, and 2.31 GiB is reserved "
            "by PyTorch but unallocated."),
    "nccl": ("torch.distributed.DistBackendError",
             "[Rank 11] Watchdog caught collective operation timeout: WorkNCCL(SeqNum={seq}, OpType=ALLREDUCE, "
             "NumelIn=12582912, NumelOut=12582912, Timeout(ms)=1800000) ran for 1800094 milliseconds before "
             "timing out."),
    "diverged": ("FloatingPointError", "Loss is nan at step {step}, stopping training (grad_norm=inf)."),
}
STATUS = {"finished": "FINISHED", "preempted": "KILLED", "timeout": "KILLED", "user_killed": "KILLED",
          "nccl": "FAILED", "oom": "FAILED", "diverged": "FAILED", "zombie": "RUNNING"}


def log_run(client: MlflowClient, exp_ids: dict, sp: Spec, run_ids: list[str]) -> tuple[str, int]:
    rng = np.random.default_rng(sp.seed)
    p = sp.params
    q = quality(p) + sp.quality_bonus
    job = int(rng.integers(4_100_000, 4_900_000))
    tags = {"mlflow.user": "svc-vlm-train", "mlflow.source.name": "llava/train/train_mem.py",
            "mlflow.source.type": "JOB", "mlflow.source.git.commit": "%040x" % int(rng.integers(0, 2**62)),
            "slurm.job_id": str(job), "slurm.partition": "gpu-h100", "slurm.nodes": str(max(1, p["num_gpus"] // 8)),
            "host": f"gpu{int(rng.integers(101, 164))}"}
    if sp.resume_of is not None:
        tags["resumed_from"] = run_ids[sp.resume_of]
        tags["resume.checkpoint"] = f"checkpoint-{sp.start_step}"
    if sp.note:
        tags["mlflow.note.content"] = sp.note
    run = client.create_run(exp_ids[sp.exp], start_time=sp.start_ms, run_name=sp.name,
                            tags={k: str(v) for k, v in tags.items()})
    rid = run.info.run_id
    params = [Param(k, str(v)) for k, v in p.items() if not k.startswith("_")]
    params.append(Param("max_steps", str(sp.max_steps)))
    if sp.resume_of is not None:
        params.append(Param("resume_from_checkpoint", f"output/{sp.name or 'run'}/checkpoint-{sp.start_step}"))
    client.log_batch(rid, params=params, synchronous=True)

    spst = sec_per_step(p)
    t0 = sp.start_ms + 600_000  # model load + dataloader warmup
    last = sp.stop_at if sp.stop_at is not None else sp.max_steps
    every = log_interval(sp.max_steps)
    steps = np.arange(sp.start_step + every if sp.start_step else every, last + 1, every)
    if sp.outcome == "oom":
        steps = steps[:0]

    def ts(s):  # wall clock of a global step: steady throughput with a slow, monotonic wobble
        s = np.asarray(s, dtype=float)
        return (t0 + 1000 * spst * ((s - sp.start_step) + 30 * np.sin(s / 300.0))).astype(np.int64)

    ms: list[Metric] = []
    if len(steps):
        tc = train_curves(sp, steps, q, rng)
        tt = ts(steps)
        for k, v in tc.items():
            ms += [Metric(k, float(x), int(t), int(s)) for x, t, s in zip(v, tt, steps)]
        ev_every = 1000 if sp.max_steps <= 20_000 else 2000
        es = np.arange((sp.start_step // ev_every + 1) * ev_every, last + 1, ev_every)
        if sp.stage == "pretrain":
            es = np.arange((sp.start_step // 500 + 1) * 500, last + 1, 500)
        if sp.outcome in ("finished",) and (not len(es) or es[-1] != last):
            es = np.append(es, last)  # final evaluation
        if len(es):
            ec = eval_curves(sp, es, q, rng)
            et = ts(es) + 240_000  # eval runs a few minutes after the checkpoint
            for k, v in ec.items():
                ms += [Metric(k, float(x), int(t), int(s)) for x, t, s in zip(v, et, es)]
    # MLflow system metrics: own sample counter as step, one sample every ~250 training steps (time based)
    span_ms = (last - sp.start_step) * spst * 1000 if sp.outcome != "oom" else 90_000
    n_sys = max(2, int(span_ms / (250 * spst * 1000)) if sp.outcome != "oom" else 3)
    sys_t = (t0 - 300_000 + np.linspace(0, span_ms + 300_000, n_sys)).astype(np.int64)
    mem_base = 62 + 18 * (int(p.get("image_resolution", 336)) / 336 - 1) + (12 if sp.stage == "sft" else 0)
    mem = np.clip(mem_base + rng.normal(0, 1.5, n_sys), 0, 99.6)
    util = np.clip(93 + rng.normal(0, 3, n_sys), 0, 100)
    util[:2] = [3.0, 41.0]
    if sp.outcome == "oom":
        mem = np.array([45.0, 88.0, 99.7])
    if sp.outcome == "nccl":
        util[-6:] = 100.0  # NCCL hang: kernels spin at 100% until the watchdog fires
    for i, (t, m_, u) in enumerate(zip(sys_t, mem, util)):
        ms += [Metric("system/gpu_0_memory_usage_percentage", float(m_), int(t), i),
               Metric("system/gpu_0_utilization_percentage", float(u), int(t), i),
               Metric("system/cpu_utilization_percentage", float(np.clip(18 + rng.normal(0, 4), 0, 100)), int(t), i)]
    log_metrics(client, rid, ms)

    status = STATUS[sp.outcome]
    end = run_end_ms(sp)
    if sp.outcome in ERRORS and sp.error_tags:
        et, msg = ERRORS[sp.outcome]
        client.log_batch(rid, tags=[RunTag("error.type", et),
                                    RunTag("error.message", msg.format(step=last, seq=40_000 + last * 3))],
                         synchronous=True)
    if sp.outcome in ("preempted", "timeout"):
        client.set_tag(rid, "slurm.job_state", "PREEMPTED" if sp.outcome == "preempted" else "TIMEOUT")
    if status != "RUNNING":
        client.set_terminated(rid, status, end_time=end)
    return rid, len(ms)


def generate(out_dir: Path, *, small: bool = False, reset: bool = False, tracking_uri: str | None = None) -> dict:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    uri = prepare_store(out_dir, tracking_uri, reset=reset, dataset="vlm_sim")
    client = MlflowClient(uri)
    t0 = time.perf_counter()
    common = {"dataset.simulated": "true",
              "dataset.simulated.note": "Metric values are simulated (parametric dynamics); MLflow logging is real."}
    exp_ids = {
        EXP_PT: create_experiment(client, uri, EXP_PT, {**common, "stage": "1-projector-alignment"}),
        EXP_SFT: create_experiment(client, uri, EXP_SFT, {**common, "stage": "2-full-sft"}),
        EXP_LORA: create_experiment(client, uri, EXP_LORA, {**common, "stage": "2-lora",
                                                             "runbrief.primary_metric": "eval/mmmu_acc"}),
    }
    specs = build_specs(small)
    run_ids: list[str] = []
    n_points = 0
    for sp in specs:
        rid, n = log_run(client, exp_ids, sp, run_ids)
        run_ids.append(rid)
        n_points += n
    gt = []
    for sp, rid in zip(specs, run_ids):
        name = client.get_run(rid).info.run_name
        if sp.outcome != "finished":
            gt.append({"kind": "run", "experiment_name": sp.exp, "run_id": rid, "run_name": name,
                       "status": STATUS[sp.outcome], "cause": sp.outcome,
                       "details": {"stopped_at_step": sp.stop_at, "max_steps": sp.max_steps,
                                   "error_tags": sp.outcome in ERRORS and sp.error_tags,
                                   "resumed_by": [run_ids[j] for j, s in enumerate(specs) if s.resume_of == specs.index(sp)]}})
        if sp.resume_of is not None:
            gt.append({"kind": "structure", "experiment_name": sp.exp, "run_id": rid, "run_name": name,
                       "status": STATUS[sp.outcome], "cause": "resumed_from",
                       "details": {"resumed_from": run_ids[sp.resume_of], "start_step": sp.start_step,
                                   "previous_stopped_at": specs[sp.resume_of].stop_at}})
        if sp.overfit_on:
            gt.append({"kind": "event", "experiment_name": sp.exp, "run_id": rid, "run_name": name,
                       "status": STATUS[sp.outcome], "cause": "overfit",
                       "details": {"metric": sp.overfit_on, "peak_fraction": 0.55, "also": "eval/loss rises late"}})
        if sp.spikes:
            gt.append({"kind": "event", "experiment_name": sp.exp, "run_id": rid, "run_name": name,
                       "status": STATUS[sp.outcome], "cause": "loss_spike_recovered" if sp.outcome != "diverged"
                       else "loss_spike_then_divergence", "details": {"steps": sp.spikes}})
    gt += [
        {"kind": "experiment", "experiment_name": EXP_PT, "cause": "primary_metric",
         "details": {"metric": "eval/loss", "direction": "min", "declared": False}},
        {"kind": "experiment", "experiment_name": EXP_SFT, "cause": "primary_metric",
         "details": {"metric": None, "direction": "max", "declared": False,
                     "note": "benchmark suite, no single primary: vqav2/textvqa/gqa/mmmu/pope (max), "
                             "coco_caption_cider (max), eval/loss (min)"}},
        {"kind": "experiment", "experiment_name": EXP_LORA, "cause": "primary_metric",
         "details": {"metric": "eval/mmmu_acc", "direction": "max", "declared": True,
                     "tag": "runbrief.primary_metric"}},
    ]
    write_ground_truth(out_dir, gt)
    statuses: dict[str, int] = {}
    for sp in specs:
        statuses[STATUS[sp.outcome]] = statuses.get(STATUS[sp.outcome], 0) + 1
    return {"runs": len(specs), "metric_points": n_points, "seconds": round(time.perf_counter() - t0, 1), **statuses}
