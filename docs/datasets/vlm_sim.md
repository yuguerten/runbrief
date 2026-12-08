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

Use a fresh output directory to keep an existing snapshot, or pass `--reset` to replace its tracking database and ground truth. `--reset` only deletes a directory that holds this generator's `.runbrief-dataset.json` manifest with `"dataset": "vlm_sim"`; anything else is refused. Add `--small` for a fast smoke test. The observed full fixture took 23.4 s to generate 132,232 points. Baseline sync took 7.0 s, digest took 0.8 s and the DuckDB mirror was 7.1 MB. Data and the local probe transcript remain outside Git. Only benchmark code reads `ground_truth.parquet`.

## Observed against the baseline (574e00e)

| Finding | Evidence from the probe |
| --- | --- |
| Default metric selection ignores the experiment override. | The LoRA leaderboard asks for missing `val_accuracy`, while explicitly requesting `eval/mmmu_acc` gives a ranked table. The experiment list used `eval/coco_caption_cider` for all three experiments. |
| A run with a long history can appear empty. | `run('r23')` says `no metrics logged`. `curve('r23','train/loss')` returns 356 recorded points for the same run. |
| Global steps and point counts are mixed. | The stalled run summary prints `@ep9125/1039`. Its last logged global step and the expected number of log points are different quantities. |
| Resumed segments look unrelated. | `compare(['r17','r20','r23'])` treats the interrupted job and both resumes as three peers. It shows a changing checkpoint parameter, but the resume linkage does not appear. |
| Preemption and communication failures collapse into a timeout bucket. | `failures()` reports seven `time_limit` runs. The SFT example in that bucket is a WorkNCCL watchdog timeout, and the LoRA bucket contains scheduler preemptions. |

Explicit metric requests return bounded output, including train-loss curves with counts and a non-finite value alert. No tool crashed during the probe and the recorded calls stayed within their token budgets.

## More findings for the core engineer

| Finding | Evidence from the probe |
| --- | --- |
| Overfitting on one eval set goes unnoticed. | `curve('r38', 'eval/textvqa_acc')` peaks at `53.4@18000` and ends at 50, while `eval/mmmu_acc` still rises to 34.1. `run_tags_derived` holds no tag at all for r38, because the digest looks for a primary metric that starts with `val`. |
| No primary metric means no ranking in cards or memory. | Every card starts with `no metrics logged`, and every experiment memory says `no FINISHED run with a finite metric`. |
| Wide tables blow the budget. | `leaderboard('vlm/sft-llava-style', 'eval/vqav2_acc', k=20, status='all')` shows 4 of 18 rows in 506 tokens because 16 varying params, with long Hugging Face ids, are printed per row. `overview('vlm/sft-llava-style')` is cut after its first memory line (`+3 more lines, output capped at 250 tokens`). |
| Failure patterns compare params across experiments. | The SFT memory says `4 time_limit [r25,r24,r20…]: all lora_alpha = nan (0% of others)`. `lora_alpha` exists only in the LoRA experiment, so this is a spurious pattern. |
| Long curves hide events. | `curve('r19', 'train/loss')` shows 10 evenly spaced points of a 47,800-step run (1,912 points). Loss spikes and their recovery are invisible, and no `unstable` tag is assigned. |
| The final resumed segment is called truncated. | `run('r23')` (finished resume of a twice-preempted job) says `truncated (356/1040 steps)` because it starts at step 23000. |
| System metrics look like training curves. | `curve('r19', 'system/gpu_0_utilization_percentage')` reports `191 steps` and `best 100@133`. MLflow's system-metric steps are sample counters, not training steps. |

Performance is not a problem at this size: 41 runs and 132K points sync in 7 s and digest in 0.8 s. No tool crashed.
