"""Real training logs from public Hugging Face Hub model repos, replayed into MLflow.

Each experiment is a family of repos fine-tuned from the same base model for the same task
(e.g. every public ``openai/whisper-small`` fine-tune with TensorBoard logs). Each repo becomes
one MLflow run named after the repo id. Only log files are downloaded (TensorBoard event files,
``trainer_state.json``, ``README.md``), never weights.

Mapping (one repo -> one run)
-----------------------------
* metrics: TensorBoard scalars with their original tags (``train/loss``, ``eval/wer``, ...),
  ``step`` = the logged global step, timestamps = event wall times. Repos without event files
  fall back to ``trainer_state.json`` ``log_history`` (original keys: ``loss``, ``eval_wer``);
  those have no per-point time, so every point gets the repo's creation time.
* params: the "Training hyperparameters" bullet list of the model card, then the HF Trainer's
  ``TrainingArguments`` JSON logged to TensorBoard as ``args`` (what ``MLflowCallback`` logs too).
* tags: ``source.repo``, ``source.url``, ``source.license``, ``source.log_format``, model-card facts
  (``hf.base_model``, ``hf.datasets``, ``hf.language``, ``hf.pipeline_tag``) and ``mlflow.user``.
* start/end time: min/max event wall time.

Choosing event files: repos often hold several logdirs. Files are grouped by the directory that
contains their logdir (``runs/``, ``run_2/tensorboard_logs/``, ...). We keep one group (``runs/`` if
present, else the largest) and merge all its files; for a repeated (tag, step) the latest wall
time wins, which is how resumed HF runs behave.

The network side (``fetch_*``) uses ``huggingface_hub`` anonymously and caches everything under
the download dir; the parsing side is pure and covered by offline tests.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .hub_tfevents import EventLog, read_event_files

# ----------------------------------------------------------------------------- experiments


@dataclass(frozen=True)
class Spec:
    name: str                 # MLflow experiment name
    filters: tuple[str, ...]  # HfApi.list_models(filter=...)
    n: int                    # runs wanted
    task: str
    primary: tuple[str, ...]  # candidate primary metric names (first one present wins)
    direction: str            # "min" or "max" for the primary metric


EXPERIMENTS: tuple[Spec, ...] = (
    Spec("hf/asr-whisper-small", ("base_model:finetune:openai/whisper-small",), 70,
         "automatic-speech-recognition", ("eval/wer", "eval_wer"), "min"),
    Spec("hf/summarization-t5-small", ("base_model:finetune:google-t5/t5-small", "summarization"), 40,
         "summarization", ("eval/rouge1", "eval_rouge1", "eval/rougeL", "eval_rougeL"), "max"),
    Spec("hf/translation-opus-mt-en-fr", ("base_model:finetune:Helsinki-NLP/opus-mt-en-fr",), 60,
         "translation", ("eval/bleu", "eval_bleu"), "max"),
    Spec("hf/textcls-distilbert-base-uncased",
         ("base_model:finetune:distilbert/distilbert-base-uncased", "text-classification"), 60,
         "text-classification", ("eval/f1", "eval_f1", "eval/accuracy", "eval_accuracy"), "max"),
    Spec("hf/ner-bert-base-cased", ("base_model:finetune:google-bert/bert-base-cased", "token-classification"), 60,
         "token-classification", ("eval/f1", "eval_f1"), "max"),
    Spec("hf/imgcls-vit-base-in21k",
         ("base_model:finetune:google/vit-base-patch16-224-in21k", "image-classification"), 60,
         "image-classification", ("eval/accuracy", "eval_accuracy"), "max"),
    Spec("hf/detection-detr-resnet-50", ("base_model:finetune:facebook/detr-resnet-50", "object-detection"), 50,
         "object-detection", ("eval/map", "eval_map", "eval/loss", "eval_loss"), "max"),
    Spec("hf/segmentation-segformer-mit-b0", ("base_model:finetune:nvidia/mit-b0", "image-segmentation"), 50,
         "image-segmentation", ("eval/mean_iou", "eval_mean_iou"), "max"),
    Spec("hf/audiocls-wav2vec2-base", ("base_model:finetune:facebook/wav2vec2-base", "audio-classification"), 50,
         "audio-classification", ("eval/accuracy", "eval_accuracy"), "max"),
    Spec("hf/sft-qwen2.5-0.5b-instruct", ("sft", "base_model:finetune:Qwen/Qwen2.5-0.5B-Instruct"), 50,
         "llm-sft", ("eval/loss", "eval_loss", "train/loss", "loss"), "min"),
    Spec("hf/dpo-zephyr-7b-sft-full", ("dpo", "base_model:finetune:alignment-handbook/zephyr-7b-sft-full"), 50,
         "llm-dpo", ("eval/rewards/accuracies", "eval_rewards/accuracies"), "max"),
    Spec("hf/diffusion-text-to-image-lora", ("diffusers", "text-to-image", "lora", "tensorboard"), 40,
         "text-to-image-diffusion", ("loss", "train_loss", "train/loss"), "min"),
)

MAX_FILE_BYTES = 40 * 2**20      # skip any single log file larger than this
MAX_REPO_BYTES = 80 * 2**20      # skip repos whose selected logs exceed this
HP_KEYS_DROP = {"hub_token", "push_to_hub_token", "_n_gpu", "deepspeed_plugin"}
MAX_PARAM_LEN = 500
MAX_POINTS = 2000                # per metric; longer series are stride-downsampled (first and last kept)

# ----------------------------------------------------------------------------- pure parsing


def downsample(pts: list, max_points: int | None = None) -> list:
    """Evenly spaced subset of a sorted series, always keeping the first and last point."""
    max_points = max_points or MAX_POINTS
    n = len(pts)
    if n <= max_points:
        return pts
    idx = sorted({round(i * (n - 1) / (max_points - 1)) for i in range(max_points)})
    return [pts[i] for i in idx]


def _logdir_group(path: str) -> str:
    """Directory that contains this file's logdir; HF's numeric hparams subdir folds into its parent."""
    parts = list(PurePosixPath(path).parts[:-1])
    if parts and re.fullmatch(r"\d+(\.\d+)?", parts[-1]):
        parts = parts[:-1]  # runs/<date_host>/<unix_ts>/events... holds the args text
    return "/".join(parts[:-1])


def select_event_files(files: dict[str, int | None]) -> list[str]:
    """Pick one group of event files to merge (see module docstring). files: path -> size."""
    ev = {p: s for p, s in files.items()
          if "tfevents" in PurePosixPath(p).name and not re.search(r"(^|/)checkpoint-\d+/", p)}
    if not ev:
        return []
    groups: dict[str, list[str]] = {}
    for p in ev:
        groups.setdefault(_logdir_group(p), []).append(p)
    if "runs" in groups:
        best = "runs"
    else:
        best = max(groups, key=lambda g: (sum(ev[p] or 0 for p in groups[g]), g == ""))
    return sorted(groups[best])


def parse_card(text: str) -> tuple[dict, dict[str, str]]:
    """(YAML front matter, training hyperparameters) from a model card README."""
    meta: dict = {}
    body = text
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
    if m:
        try:
            import yaml
            meta = yaml.safe_load(m.group(1)) or {}
            if not isinstance(meta, dict):
                meta = {}
        except Exception:
            meta = {}
        body = text[m.end():]
    hp: dict[str, str] = {}
    sec = re.search(r"#+\s*Training hyperparameters\s*\n(.*?)(?:\n#+\s|\Z)", body, re.S | re.I)
    if sec:
        for line in sec.group(1).splitlines():
            mm = re.match(r"\s*[-*]\s*([A-Za-z_][\w .-]*?)\s*:\s*(.+?)\s*$", line)
            if mm:
                k = mm.group(1).strip().replace(" ", "_")
                hp.setdefault(k, mm.group(2).strip())
    return meta, hp


def parse_trainer_state(obj: dict) -> dict[str, dict[int, float]]:
    """log_history -> {key: {step: value}}; ``step`` is the index, everything numeric is a metric."""
    out: dict[str, dict[int, float]] = {}
    for entry in obj.get("log_history") or []:
        if not isinstance(entry, dict) or "step" not in entry:
            continue
        try:
            step = int(entry["step"])
        except (TypeError, ValueError):
            continue
        for k, v in entry.items():
            if k == "step" or isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            out.setdefault(k, {})[step] = float(v)
    return out


def text_hyperparams(texts: dict[str, str]) -> dict:
    """Hyperparameters logged as TensorBoard text: HF Trainer ``args`` (JSON) or CleanRL's
    ``hyperparameters`` markdown table (``|param|value|``)."""
    for tag, text in texts.items():
        head = tag.split("/")[0]
        if head == "args":
            try:
                obj = json.loads(text)
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj
        if head == "hyperparameters":
            out = {}
            for line in text.splitlines():
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) == 2 and cells[0] and cells[0] != "param" and not set(cells[0]) <= set("-: "):
                    out[cells[0]] = cells[1]
            if out:
                return out
    return {}


def _as_list(x) -> list[str]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [str(i) for i in x if i is not None]
    return [str(x)]


def _clip(s: str, n: int = MAX_PARAM_LEN) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 3] + "..."


@dataclass
class RunRecord:
    """A repo turned into an MLflow run (pure data, no MLflow objects)."""
    experiment: str
    name: str
    params: dict[str, str]
    tags: dict[str, str]
    # key -> list of (step, value, timestamp_ms), sorted by step
    metrics: dict[str, list[tuple[int, float, int]]]
    start_ms: int
    end_ms: int
    facts: dict = field(default_factory=dict)  # provenance for ground truth


def build_run(spec: Spec, repo: dict, event_log: EventLog | None, trainer_state: dict | None,
              readme: str | None) -> RunRecord:
    """repo: {id, author, created_at_ms, license, tags, event_files, sha}."""
    meta, card_hp = parse_card(readme) if readme else ({}, {})
    params: dict[str, str] = {k: _clip(v) for k, v in card_hp.items()}
    metrics: dict[str, list[tuple[int, float, int]]] = {}
    created = int(repo.get("created_at_ms") or 0)
    log_format = "none"
    n_raw: dict[str, int] = {}
    args: dict = {}
    if event_log is not None and (event_log.scalars or event_log.texts):
        log_format = "tensorboard"
        for tag, d in event_log.scalars.items():
            metrics[tag] = [(s, v, int(w * 1000)) for s, (w, v) in sorted(d.items())]
        n_raw = {k: len(v) for k, v in metrics.items()}
        args = text_hyperparams(event_log.texts)
    if not metrics and trainer_state is not None:
        ts = parse_trainer_state(trainer_state)
        if ts:
            log_format = "trainer_state"
            metrics = {k: [(s, v, created) for s, v in sorted(d.items())] for k, d in ts.items()}
            n_raw = {k: len(v) for k, v in metrics.items()}
    downsampled = sorted(k for k, n in n_raw.items() if n > MAX_POINTS)
    metrics = {k: downsample(v) for k, v in metrics.items()}
    for k, v in args.items():
        if k in HP_KEYS_DROP or k in params:
            continue
        params[k] = _clip(json.dumps(v) if isinstance(v, (dict, list)) else v)
    params = {k[:250]: v for k, v in params.items() if v is not None and str(v) != ""}

    walls = [t for pts in metrics.values() for (_, _, t) in pts if t > 0]
    if event_log is not None and event_log.wall_min:
        start = int(event_log.wall_min * 1000)
        end = int((event_log.wall_max or event_log.wall_min) * 1000)
    elif walls:
        start, end = min(walls), max(walls)
    else:
        start = end = created
    lic = meta.get("license") or next((t.split(":", 1)[1] for t in repo.get("tags", []) if t.startswith("license:")), "")
    base = _as_list(meta.get("base_model")) or [t.split(":")[-1] for t in repo.get("tags", [])
                                                if t.startswith("base_model:") and t.count(":") == 1]
    tags = {
        "source.repo": repo["id"],
        "source.url": f"https://huggingface.co/{repo['id']}",
        "source.license": _clip(",".join(_as_list(lic)) or "unknown", 200),
        "source.log_format": log_format,
        "source.revision": repo.get("sha") or "",
        "mlflow.user": repo.get("author") or repo["id"].split("/")[0],
        "hf.task": spec.task,
    }
    if downsampled:
        tags["source.downsampled"] = _clip(f"{len(downsampled)} metrics stride-sampled to <= {MAX_POINTS} points: "
                                           + ",".join(downsampled), 1000)
    if repo.get("event_files"):
        tags["source.event_files"] = _clip(";".join(repo["event_files"]), 1000)
    for key, val in (("hf.base_model", base), ("hf.datasets", _as_list(meta.get("datasets"))),
                     ("hf.language", _as_list(meta.get("language"))), ("hf.pipeline_tag", _as_list(meta.get("pipeline_tag")))):
        if val:
            tags[key] = _clip(",".join(val), 300)
    tags = {k: v for k, v in tags.items() if v != ""}
    facts = {"log_format": log_format, "downsampled": downsampled, "args": args, "card_hp": card_hp,
             "event_truncated": bool(event_log and event_log.truncated)}
    return RunRecord(spec.name, repo["id"], params, tags, metrics, start, end, facts)


# ----------------------------------------------------------------------------- ground truth


def _num(x) -> float | None:
    try:
        v = float(str(x).split()[0])
        return v if math.isfinite(v) else None
    except (ValueError, IndexError):
        return None


def planned_length(rec: RunRecord) -> tuple[float | None, float | None]:
    """(planned max_steps, planned epochs) from TrainingArguments or the card, when stated."""
    a, hp = rec.facts.get("args") or {}, rec.facts.get("card_hp") or {}
    steps = _num(a.get("max_steps")) if a.get("max_steps") not in (None, -1, 0) else None
    if steps is None:
        steps = _num(hp.get("training_steps")) or _num(a.get("total_timesteps"))
    epochs = _num(a.get("num_train_epochs")) if steps is None else None
    if epochs is None and steps is None:
        epochs = _num(hp.get("num_epochs"))
    return steps, epochs


def ground_truth(rec: RunRecord, spec: Spec) -> tuple[dict, list[dict]]:
    """Per-run facts plus per-metric facts, computed straight from the imported points."""
    per_metric = []
    for k, pts in rec.metrics.items():
        vals = [v for _, v, _ in pts]
        fin = [v for v in vals if math.isfinite(v)]
        nonfin = [s for s, v, _ in pts if not math.isfinite(v)]
        per_metric.append({
            "run_name": rec.name, "experiment_name": rec.experiment, "metric": k, "n_points": len(pts),
            "first_step": pts[0][0], "last_step": pts[-1][0],
            "final": vals[-1], "min": min(fin) if fin else None, "max": max(fin) if fin else None,
            "n_nonfinite": len(nonfin), "first_nonfinite_step": nonfin[0] if nonfin else None,
        })
    primary = next((m for m in spec.primary if m in rec.metrics), None)
    direction = "min" if primary in {"eval/loss", "eval_loss"} else spec.direction
    row = {
        "run_name": rec.name, "experiment_name": rec.experiment, "task": spec.task,
        "log_format": rec.facts["log_format"], "n_metrics": len(rec.metrics), "n_params": len(rec.params),
        "has_metrics": bool(rec.metrics),
        "eval_logged": any(k.startswith(("eval/", "eval_")) for k in rec.metrics),
        "primary_metric": primary, "direction": direction if primary else None,
        "best": None, "best_step": None, "final": None, "final_step": None, "n_eval_points": 0,
        "last_step": max((p[-1][0] for p in rec.metrics.values()), default=None),
        "last_eval_step": None, "nonfinite_metrics": ",".join(sorted(k for k, pts in rec.metrics.items()
                                                                     if any(not math.isfinite(v) for _, v, _ in pts))),
        "planned_steps": None, "planned_epochs": None, "last_epoch": None, "stopped_early": None,
        "event_file_truncated": rec.facts.get("event_truncated", False),
        "notes": "",
    }
    notes = []
    if primary:
        pts = [(s, v) for s, v, _ in rec.metrics[primary] if math.isfinite(v)]
        row["n_eval_points"] = len(rec.metrics[primary])
        if pts:
            sign = 1 if direction == "min" else -1
            bs, bv = min(pts, key=lambda p: (sign * p[1], p[0]))  # earliest step on ties
            row.update(best=bv, best_step=bs, final=pts[-1][1], final_step=pts[-1][0])
    evals = [pts[-1][0] for k, pts in rec.metrics.items() if k.startswith(("eval/", "eval_"))]
    row["last_eval_step"] = max(evals) if evals else None
    for key in ("train/epoch", "epoch"):
        if key in rec.metrics:
            row["last_epoch"] = rec.metrics[key][-1][1]
            break
    steps, epochs = planned_length(rec)
    row["planned_steps"], row["planned_epochs"] = steps, epochs
    if steps and row["last_step"] is not None:
        row["stopped_early"] = row["last_step"] < 0.95 * steps
    elif epochs and row["last_epoch"] is not None:
        row["stopped_early"] = row["last_epoch"] < 0.95 * epochs
    if not rec.metrics:
        notes.append("no metrics logged")
    elif not row["eval_logged"]:
        notes.append("no eval logged")
    elif primary is None:
        notes.append("eval logged but none of the task's primary metric names " + "/".join(spec.primary))
    if row["last_eval_step"] is not None and row["last_step"] is not None and row["last_eval_step"] < row["last_step"]:
        notes.append(f"eval stops at step {row['last_eval_step']}, training at {row['last_step']}")
    if row["stopped_early"]:
        planned = f"{steps:g} steps" if steps else f"{epochs:g} epochs"
        notes.append(f"stopped before planned length ({planned})")
    if row["nonfinite_metrics"]:
        notes.append("non-finite values in " + row["nonfinite_metrics"])
    if row["event_file_truncated"]:
        notes.append("event file truncated")
    row["notes"] = "; ".join(notes)
    return row, per_metric


# ----------------------------------------------------------------------------- MLflow writing


def write_run(client, exp_id: str, rec: RunRecord) -> str:
    from mlflow.entities import Metric, Param, RunTag

    run = client.create_run(exp_id, start_time=rec.start_ms, run_name=rec.name,
                            tags={k: v for k, v in rec.tags.items()})
    rid = run.info.run_id
    params = [Param(k, v) for k, v in rec.params.items()]
    for i in range(0, len(params), 100):
        client.log_batch(rid, params=params[i:i + 100])
    batch: list = []
    for key, pts in rec.metrics.items():
        for step, v, ts in pts:
            batch.append(Metric(key, v, ts, step))
            if len(batch) == 1000:
                client.log_batch(rid, metrics=batch)
                batch = []
    if batch:
        client.log_batch(rid, metrics=batch)
    client.set_terminated(rid, status="FINISHED", end_time=max(rec.end_ms, rec.start_ms))
    return rid


def normalise_metric_keys(rec: RunRecord) -> dict[str, str]:
    """Make source metric names legal in MLflow and retain a reversible source-name map."""
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for key in sorted(rec.metrics):
        safe = re.sub(r"[^A-Za-z0-9_./ :\\-]", "_", key)
        candidate, suffix = safe, 2
        while candidate in used:
            candidate = f"{safe}__{suffix}"
            suffix += 1
        used.add(candidate)
        mapping[key] = candidate
    rec.metrics = {mapping[key]: points for key, points in rec.metrics.items()}
    changed = {source: target for source, target in mapping.items() if source != target}
    if changed:
        rec.tags["source.metric_key_map"] = json.dumps(changed, sort_keys=True)
    return mapping


def ensure_experiment(client, name: str, tags: dict | None = None) -> str:
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    return client.create_experiment(name, tags=tags or {})


# ----------------------------------------------------------------------------- network (cached)


def _repo_dir(root: Path, repo_id: str) -> Path:
    return root / "repos" / repo_id.replace("/", "__")


class Budget:
    def __init__(self, max_bytes: int, used: int = 0):
        self.max_bytes, self.used = max_bytes, used

    def ok(self, n: int) -> bool:
        return self.used + n <= self.max_bytes


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def fetch_listing(api, spec: Spec, root: Path, pool: int = 600, sleep: float = 1.0) -> list[dict]:
    """Candidate repos (sorted by downloads) that hold event files or a root trainer_state.json."""
    cache = root / "listings" / (spec.name.replace("/", "__") + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    out = []
    for m in api.list_models(filter=list(spec.filters), sort="downloads", limit=pool,
                             expand=["siblings", "tags", "createdAt", "author", "sha", "downloads"]):
        files = [s.rfilename for s in (m.siblings or [])]
        has_ev = any("tfevents" in f for f in files)
        has_ts = "trainer_state.json" in files
        if not (has_ev or has_ts):
            continue
        out.append({"id": m.id, "author": m.author, "sha": m.sha, "tags": list(m.tags or []),
                    "created_at_ms": int(m.created_at.timestamp() * 1000) if m.created_at else 0,
                    "downloads": m.downloads, "files": [f for f in files if "tfevents" in f
                                                        or f in ("trainer_state.json", "README.md")]})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    time.sleep(sleep)
    return out


def fetch_repo(api, repo: dict, root: Path, budget: Budget, sleep: float = 0.3) -> dict | None:
    """Download the repo's selected log files (cached). Returns a manifest or None if skipped."""
    from huggingface_hub import hf_hub_download

    d = _repo_dir(root, repo["id"])
    man_path = d / "_manifest.json"
    if man_path.exists():
        return json.loads(man_path.read_text())
    paths = [f for f in repo["files"]]
    sizes: dict[str, int | None] = {}
    if paths:
        for info in api.get_paths_info(repo["id"], paths, revision=repo.get("sha")):
            sizes[info.path] = getattr(info, "size", None)
        time.sleep(sleep)
    events = select_event_files({p: s for p, s in sizes.items() if "tfevents" in p})
    events = [p for p in events if (sizes.get(p) or 0) <= MAX_FILE_BYTES]
    want = list(events)
    if not events and "trainer_state.json" in sizes:
        want.append("trainer_state.json")
    if "README.md" in sizes:
        want.append("README.md")
    total = sum(sizes.get(p) or 0 for p in want)
    manifest = {"repo": repo, "event_files": events, "skipped": None, "bytes": total}
    if total > MAX_REPO_BYTES:
        manifest["skipped"] = f"logs too large ({total} bytes)"
    elif not budget.ok(total):
        return None
    else:
        for p in want:
            hf_hub_download(repo["id"], p, revision=repo.get("sha"), local_dir=d / "files", token=False)
            time.sleep(sleep)
        budget.used += total
    d.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(manifest))
    return manifest


def load_repo(root: Path, manifest: dict) -> tuple[EventLog | None, dict | None, str | None]:
    d = _repo_dir(root, manifest["repo"]["id"]) / "files"
    ev = None
    if manifest["event_files"]:
        ev = read_event_files([d / p for p in manifest["event_files"] if (d / p).exists()])
    ts = None
    tsp = d / "trainer_state.json"
    if tsp.exists():
        try:
            ts = json.loads(tsp.read_text())
        except ValueError:
            ts = None
    rp = d / "README.md"
    readme = rp.read_text(errors="replace") if rp.exists() else None
    return ev, ts, readme


def listing_path(root: Path, spec: Spec) -> Path:
    return root / "listings" / (spec.name.replace("/", "__") + ".json")


def fetch_specs(api, specs, root: Path, budget: Budget, listing_fn=None, log=print) -> None:
    """Download logs for each spec until spec.n repos are cached (or the budget runs out)."""
    for spec in specs:
        listing = (listing_fn or fetch_listing)(api, spec, root)
        got = skipped = 0
        t0 = time.time()
        for repo in listing:
            if got >= spec.n:
                break
            try:
                man = fetch_repo(api, repo, root, budget)
            except Exception as e:  # noqa: BLE001 - one bad repo must not stop the crawl
                log(f"  ! {repo['id']}: {type(e).__name__}: {str(e)[:120]}")
                skipped += 1
                time.sleep(2)
                continue
            if man is None:
                log("download budget exhausted")
                return
            if man["skipped"]:
                skipped += 1
            else:
                got += 1
        log(f"{spec.name}: {got} repos ({skipped} skipped) from {len(listing)} candidates "
            f"in {time.time() - t0:.0f}s; total {budget.used / 2**20:.0f} MiB")


def import_from_cache(client, specs, root: Path, exp_tags: dict, log=print):
    """Write cached repos as MLflow runs. Returns (ground_truth rows, per-metric rows)."""
    gt_rows, gt_metrics = [], []
    t0 = time.time()
    for spec in specs:
        cache = listing_path(root, spec)
        if not cache.exists():
            log(f"{spec.name}: no listing cached, run fetch first")
            continue
        exp_id = ensure_experiment(client, spec.name, dict(exp_tags, **{"hf.task": spec.task}))
        n = 0
        for repo in json.loads(cache.read_text()):
            if n >= spec.n:
                break
            mp = _repo_dir(root, repo["id"]) / "_manifest.json"
            if not mp.exists():
                continue
            man = json.loads(mp.read_text())
            if man["skipped"]:
                continue
            ev, ts, readme = load_repo(root, man)
            rec = build_run(spec, dict(man["repo"], event_files=man["event_files"]), ev, ts, readme)
            metric_key_map = normalise_metric_keys(rec)
            rid = write_run(client, exp_id, rec)
            row, per_metric = ground_truth(rec, spec)
            row["run_id"] = rid
            row["source_metric_key_map"] = json.dumps(
                {source: target for source, target in metric_key_map.items() if source != target}, sort_keys=True)
            row["source_url"] = rec.tags["source.url"]
            row["source_license"] = rec.tags["source.license"]
            row["source_revision"] = rec.tags.get("source.revision", "")
            row["source_retrieved_on"] = datetime.fromtimestamp(mp.stat().st_mtime, timezone.utc).date().isoformat()
            for m in per_metric:
                m["run_id"] = rid
            gt_rows.append(row)
            gt_metrics += per_metric
            n += 1
        log(f"{spec.name}: {n} runs ({time.time() - t0:.0f}s)")
    return gt_rows, gt_metrics


def write_sources(path: Path, rows: list[dict]) -> None:
    """Record the exact public repo revisions and original license metadata."""
    lines = ["# Public log sources", "",
             "Only model cards and training logs were downloaded. Model weights and predictions were excluded.",
             "Licenses below reflect repository metadata. Unknown license status does not establish redistribution permission.",
             "", "| Experiment | Source | Revision | License | Cache date (UTC) |",
             "| --- | --- | --- | --- | --- |"]
    for row in rows:
        license_name = row["source_license"].replace("|", r"\|").replace("\n", " ")
        lines.append(f"| {row['experiment_name']} | [{row['run_name']}]({row['source_url']}) "
                     f"| {row['source_revision'] or 'unknown'} | {license_name} | {row['source_retrieved_on']} |")
    path.write_text("\n".join(lines) + "\n")
