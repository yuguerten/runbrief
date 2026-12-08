"""Offline tests for the Hugging Face Hub log importer (synthetic tfevents / trainer_state)."""
from __future__ import annotations

import json
import math

import pytest

from mlflow_agent_retrieval.datasets import hub_logs as H
from mlflow_agent_retrieval.datasets.hub_tfevents import encode_event, read_event_bytes, read_event_files

SPEC = H.Spec("hf/asr-test", ("x",), 10, "automatic-speech-recognition", ("eval/wer", "eval_wer"), "min")
ARGS = {"learning_rate": 1e-5, "max_steps": 400, "num_train_epochs": 3.0, "hub_token": "<HUB_TOKEN>",
        "per_device_train_batch_size": 16, "report_to": ["tensorboard"]}
README = """---
license: apache-2.0
base_model: openai/whisper-small
datasets:
- mozilla-foundation/common_voice_11_0
language: [be]
---
# whisper-small-be

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 1e-05
- train_batch_size: 16
- training_steps: 400
- mixed_precision_training: Native AMP

### Training results
"""


def _events(tmp_path, name, records) -> str:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"".join(records))
    return str(p)


def _hf_run(tmp_path, stop_at=400):
    recs = [encode_event(1000.0, 0, texts={"args/text_summary": json.dumps(ARGS)})]
    for step in range(100, stop_at + 1, 100):
        recs.append(encode_event(1000.0 + step, step, scalars={"train/loss": 2.0 / step, "train/learning_rate": 1e-5}))
        if step <= 200:
            recs.append(encode_event(1000.5 + step, step, scalars={"eval/wer": 50.0 - step / 10}))
    return _events(tmp_path, "runs/Dec14_host/events.out.tfevents.1.host.0", recs)


def test_decoder_reads_simple_tensor_and_text_values():
    data = (encode_event(10.0, 0, texts={"args/text_summary": '{"a": 1}'})
            + encode_event(11.0, 5, scalars={"loss": 0.5}, tensor_scalars={"charts/return": 3.25})
            + encode_event(12.0, 5, scalars={"loss": float("nan")}))
    log = read_event_bytes(data)
    assert log.texts["args/text_summary"] == '{"a": 1}'
    assert log.scalars["charts/return"][5] == (11.0, 3.25)
    assert math.isnan(log.scalars["loss"][5][1])  # same step re-logged later: latest wins
    assert (log.wall_min, log.wall_max) == (10.0, 12.0)
    assert not log.truncated


def test_decoder_survives_truncated_tail():
    data = encode_event(1.0, 1, scalars={"loss": 1.0}) + encode_event(2.0, 2, scalars={"loss": 0.9})
    log = read_event_bytes(data[:-7])
    assert log.truncated and list(log.scalars["loss"]) == [1]


def test_tensor_plugin_metadata_applies_to_later_values_of_a_tag():
    data = encode_event(1.0, 1, tensor_scalars={"x": 1.0}) + encode_event(2.0, 2, tensor_scalars={"x": 2.0})
    assert {s: v for s, (_, v) in read_event_bytes(data).scalars["x"].items()} == {1: 1.0, 2: 2.0}


def test_select_event_files_prefers_runs_dir_and_skips_checkpoints():
    files = {
        "runs/Dec14_a/events.out.tfevents.1.h.0": 100,
        "runs/Dec14_a/1671017287.81/events.out.tfevents.1.h.1": 10,
        "runs/Dec15_b/events.out.tfevents.2.h.0": 50,
        "run_2/tensorboard_logs/Dec17/events.out.tfevents.3.h.0": 10_000,
        "checkpoint-500/runs/x/events.out.tfevents.4.h.0": 5,
        "README.md": 10,
    }
    assert H.select_event_files(files) == sorted(p for p in files if p.startswith("runs/"))
    del files["runs/Dec14_a/events.out.tfevents.1.h.0"], files["runs/Dec14_a/1671017287.81/events.out.tfevents.1.h.1"]
    del files["runs/Dec15_b/events.out.tfevents.2.h.0"]
    assert H.select_event_files(files) == ["run_2/tensorboard_logs/Dec17/events.out.tfevents.3.h.0"]
    assert H.select_event_files({"events.out.tfevents.1": 5}) == ["events.out.tfevents.1"]


def test_parse_card():
    meta, hp = H.parse_card(README)
    assert meta["license"] == "apache-2.0" and meta["language"] == ["be"]
    assert hp == {"learning_rate": "1e-05", "train_batch_size": "16", "training_steps": "400",
                  "mixed_precision_training": "Native AMP"}
    assert H.parse_card("no front matter") == ({}, {})


def test_build_run_from_tensorboard(tmp_path):
    path = _hf_run(tmp_path, stop_at=300)
    repo = {"id": "alice/whisper-small-be", "tags": ["license:mit"], "created_at_ms": 5, "sha": "abc",
            "event_files": ["runs/Dec14_host/events.out.tfevents.1.host.0"]}
    rec = H.build_run(SPEC, repo, read_event_files([path]), None, README)
    assert rec.name == "alice/whisper-small-be"
    assert set(rec.metrics) == {"train/loss", "train/learning_rate", "eval/wer"}  # original names kept
    assert rec.metrics["eval/wer"] == [(100, 40.0, 1100500), (200, 30.0, 1200500)]
    assert rec.start_ms == 1_000_000 and rec.end_ms == 1_300_000
    assert rec.params["learning_rate"] == "1e-05"  # card wins over args
    assert rec.params["max_steps"] == "400" and "hub_token" not in rec.params
    assert rec.params["report_to"] == '["tensorboard"]'
    t = rec.tags
    assert t["source.repo"] == repo["id"] and t["source.url"].endswith(repo["id"])
    assert t["source.license"] == "apache-2.0" and t["source.log_format"] == "tensorboard"
    assert t["hf.base_model"] == "openai/whisper-small" and t["hf.language"] == "be"

    row, per_metric = H.ground_truth(rec, SPEC)
    assert row["primary_metric"] == "eval/wer" and row["direction"] == "min"
    assert (row["best"], row["best_step"], row["final_step"]) == (30.0, 200, 200)
    assert row["last_step"] == 300 and row["planned_steps"] == 400 and row["stopped_early"] is True
    assert "eval stops at step 200, training at 300" in row["notes"]
    assert "stopped before planned length (400 steps)" in row["notes"]
    assert {m["metric"] for m in per_metric} == set(rec.metrics)


def test_build_run_from_trainer_state_and_empty_repo():
    state = {"log_history": [
        {"epoch": 1.0, "step": 10, "loss": 1.5, "learning_rate": 1e-4},
        {"epoch": 1.0, "step": 10, "eval_loss": 1.2, "eval_wer": 0.4, "eval_runtime": 3.0},
        {"epoch": 2.0, "step": 20, "eval_loss": float("nan"), "eval_wer": 0.3},
        {"epoch": 2.0, "step": 20, "train_runtime": 99.0, "total_flos": 1e15, "is_best": True},
    ]}
    repo = {"id": "bob/m", "tags": [], "created_at_ms": 1234}
    rec = H.build_run(SPEC, repo, None, state, None)
    assert rec.tags["source.log_format"] == "trainer_state" and rec.tags["source.license"] == "unknown"
    assert "is_best" not in rec.metrics and rec.metrics["eval_wer"][-1] == (20, 0.3, 1234)
    row, _ = H.ground_truth(rec, SPEC)
    assert row["primary_metric"] == "eval_wer" and row["best"] == 0.3
    assert row["nonfinite_metrics"] == "eval_loss" and "non-finite" in row["notes"]
    assert row["stopped_early"] is None  # no planned length known

    empty = H.build_run(SPEC, {"id": "carol/x", "tags": [], "created_at_ms": 7}, None, None, None)
    row, per = H.ground_truth(empty, SPEC)
    assert not empty.metrics and row["notes"] == "no metrics logged" and per == []
    assert empty.start_ms == 7


def test_write_run_roundtrip(tmp_path):
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    client = MlflowClient(f"sqlite:///{tmp_path / 'm.db'}")
    rec = H.build_run(SPEC, {"id": "alice/w", "tags": [], "created_at_ms": 1}, read_event_files([_hf_run(tmp_path)]),
                      None, README)
    exp = H.ensure_experiment(client, SPEC.name)
    rid = H.write_run(client, exp, rec)
    run = client.get_run(rid)
    assert run.info.run_name == "alice/w" and run.info.status == "FINISHED"
    assert run.info.start_time == rec.start_ms and run.info.end_time == rec.end_ms
    assert run.data.metrics["eval/wer"] == 30.0
    assert [m.step for m in client.get_metric_history(rid, "train/loss")] == [100, 200, 300, 400]
    assert H.ensure_experiment(client, SPEC.name) == exp


def test_metric_names_are_made_mlflow_safe_and_mapped():
    import json

    rec = H.RunRecord("hf/test", "model", {}, {}, {
        "train/memory_allocated (GB)": [(1, 0.5, 1000)],
        "train/memory_allocated [GB]": [(1, 0.6, 1000)],
    }, 1000, 2000)
    mapping = H.normalise_metric_keys(rec)
    assert mapping["train/memory_allocated (GB)"].startswith("train/memory_allocated _GB_")
    assert len(set(mapping.values())) == 2
    assert set(rec.metrics) == set(mapping.values())
    assert json.loads(rec.tags["source.metric_key_map"]) == {
        key: value for key, value in mapping.items() if key != value
    }


def test_downsample_keeps_ends_and_caps_length():
    pts = [(i, float(i), i) for i in range(10_001)]
    out = H.downsample(pts, 100)
    assert len(out) == 100 and out[0] == pts[0] and out[-1] == pts[-1]
    assert H.downsample(pts[:5], 100) == pts[:5]


def test_long_series_downsampled_and_tagged(monkeypatch, tmp_path):
    monkeypatch.setattr(H, "MAX_POINTS", 50)
    recs = [encode_event(float(i), i, scalars={"train/loss": 1.0 / (i + 1)}) for i in range(500)]
    log = read_event_files([_events(tmp_path, "events.out.tfevents.x", recs)])
    rec = H.build_run(SPEC, {"id": "a/b", "tags": []}, log, None, None)
    assert len(rec.metrics["train/loss"]) == 50 and rec.metrics["train/loss"][-1][0] == 499
    assert "train/loss" in rec.tags["source.downsampled"]


def test_cleanrl_hyperparameter_table_and_repo_ids(tmp_path):
    from mlflow_agent_retrieval.datasets import cleanrl as C

    table = "|param|value|\n|-|-|\n|exp_name|ppo|\n|seed|1|\n|total_timesteps|1000|\n|env_id|Hopper-v4|"
    recs = [encode_event(1.0, 0, texts={"hyperparameters/text_summary": table})]
    recs += [encode_event(2.0 + s, s, tensor_scalars={"charts/episodic_return": float(s)}) for s in (100, 200, 300)]
    log = read_event_files([_events(tmp_path, "events.out.tfevents.y", recs)])
    spec = C.specs(["Hopper-v4"])[0]
    rec = H.build_run(spec, {"id": "cleanrl/Hopper-v4-ppo_continuous_action-seed1", "tags": []}, log, None, None)
    assert rec.params == {"exp_name": "ppo", "seed": "1", "total_timesteps": "1000", "env_id": "Hopper-v4"}
    row, _ = H.ground_truth(rec, spec)
    assert row["primary_metric"] == "charts/episodic_return" and row["best"] == 300.0
    assert row["planned_steps"] == 1000 and row["stopped_early"] is True
    assert C.parse_repo_id("cleanrl/Breakout-v5-cleanba_ppo_envpool_impala_atari_wrapper-seed3") == \
        ("Breakout-v5", "cleanba_ppo_envpool_impala_atari_wrapper", 3)
    assert C.parse_repo_id("cleanrl/ppo") is None
