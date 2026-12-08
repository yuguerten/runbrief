# Simulated vision-language training dataset

The metric values are simulated. The generator records real MLflow runs with uneven global-step cadences, sparse evaluations across several benchmarks, GPU telemetry, scheduler and error tags, and checkpoint-resume links. Every experiment is tagged `dataset.simulated=true`. No model weights or datasets are fetched. LoRA ablation is the only experiment with an explicit primary-metric override (`eval/mmmu_acc`).

| Experiment | FINISHED | FAILED | KILLED | RUNNING |
| --- | ---: | ---: | ---: | ---: |
| `vlm/pretrain-projector` | 7 | 1 | 1 | 0 |
| `vlm/sft-llava-style` | 12 | 3 | 3 | 1 |
| `vlm/lora-ablation` | 11 | 0 | 2 | 0 |

## Reproduce

From the repository worktree:

```bash
dataset="$HOME/fun/mlflow-agent-retrieval/data/datasets/vlm_sim"
uv run python scripts/make_vlm_dataset.py --out "$dataset"
uv run python scripts/probe_dataset.py "$dataset" \
  --query 'NCCL timeout' --query 'preempted resume' \
  --call "leaderboard('vlm/lora-ablation', 'eval/mmmu_acc')" \
  --call "compare(['r17','r20','r23'])" --call "run('r23')" \
  --call "curve('r19', 'train/loss')"
```

Use a fresh output directory to keep an existing snapshot, or pass `--reset` to replace its tracking database and ground truth. Add `--small` for a fast smoke test. The observed full fixture took 23.4 s to generate 132,232 points. Baseline sync took 7.0 s, digest took 0.8 s and the DuckDB mirror was 7.1 MB. Data and the local probe transcript remain outside Git. Only benchmark code reads `ground_truth.parquet`.

## Observed against the baseline (574e00e)

| Finding | Evidence from the probe |
| --- | --- |
| Default metric selection ignores the experiment override. | The LoRA leaderboard asks for missing `val_accuracy`, while explicitly requesting `eval/mmmu_acc` gives a ranked table. The experiment list used `eval/coco_caption_cider` for all three experiments. |
| A run with a long history can appear empty. | `run('r23')` says `no metrics logged`. `curve('r23','train/loss')` returns 356 recorded points for the same run. |
| Global steps and point counts are mixed. | The stalled run summary prints `@ep9125/1039`. Its last logged global step and the expected number of log points are different quantities. |
| Resumed segments look unrelated. | `compare(['r17','r20','r23'])` treats the interrupted job and both resumes as three peers. It shows a changing checkpoint parameter, but the resume linkage does not appear. |
| Preemption and communication failures collapse into a timeout bucket. | `failures()` reports seven `time_limit` runs. The SFT example in that bucket is a WorkNCCL watchdog timeout, and the LoRA bucket contains scheduler preemptions. |

Explicit metric requests return bounded output, including train-loss curves with counts and a non-finite value alert. No tool crashed during the probe and the recorded calls stayed within their token budgets.
