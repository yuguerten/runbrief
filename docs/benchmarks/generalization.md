# Runbrief generalization benchmark

The workbook at `bench/results/leaderboard.xlsx` contains a version selector for the saved v1 results and the generalized v2 results. The Leaderboard sheet includes accuracy and token charts; Results and Paired retain the dataset for every cell.

## Generalized v2 results

Each system answered the same 12 questions per dataset. Accuracy is exact benchmark grading; tokens and seconds are per question. Ratios are official MCP divided by Runbrief, so values above 1 mean Runbrief used fewer resources.

| Dataset | Model | Runbrief | Official MCP | Tokens (Runbrief / official) | Fewer tokens | Seconds (Runbrief / official) |
|---|---|---:|---:|---:|---:|---:|
| sklearn/Optuna | GPT-6 Luna | 8/12 (67%) | 9/12 (75%) | 66K / 136K | 2.0x | 14 / 27 |
| sklearn/Optuna | DeepSeek V4 Flash | 10/12 (83%) | 11/12 (92%) | 13K / 290K | 21.7x | 11 / 84 |
| Time series | GPT-6 Luna | 10/12 (83%) | 11/12 (92%) | 49K / 160K | 3.2x | 11 / 35 |
| Time series | DeepSeek V4 Flash | 11/12 (92%) | 7/12 (58%) | 12K / 350K | 28.8x | 14 / 143 |
| VLM simulation | GPT-6 Luna | 11/12 (92%) | 11/12 (92%) | 51K / 120K | 2.4x | 11 / 24 |
| VLM simulation | DeepSeek V4 Flash | 9/12 (75%) | 11/12 (92%) | 55K / 61K | 1.1x | 61 / 52 |
| **All three datasets** | **GPT-6 Luna** | **29/36 (81%)** | **31/36 (86%)** | **56K / 139K** | **2.5x** | **12 / 29** |
| **All three datasets** | **DeepSeek V4 Flash** | **30/36 (83%)** | **29/36 (81%)** | **27K / 234K** | **8.7x** | **29 / 93** |

The aggregate combines each model's 36 matched questions. Luna trails the saved official baseline by two answers, while using about 2.5 times fewer tokens and taking about 2.4 times less time. DeepSeek is one answer ahead of the official baseline, with about 8.7 times fewer tokens and 3.2 times less time.

The GPT-6 Luna v2 cells are the completed Luna-only reruns on all three datasets. DeepSeek v2 cells are completed earlier runs; no new non-Luna model calls were made during this continuation. The Albert Gemma rerun was excluded because the provider returned its daily token limit. Earlier completed model results remain available under the workbook's v1 selector.

## Reproduction and artifacts

- Questions: `bench/datasets/{sklearn_optuna,timeseries,vlm_sim}/questions.json`
- Combined records: `bench/results/generic_v1.jsonl` and `bench/results/generic_v2.jsonl`
- Workbook: `bench/results/leaderboard.xlsx`
- Version comparison: `bench/results/generic_v1_vs_generic_v2.md`
- The corrected graders were applied to the recorded answers before aggregation. Each aggregate cell key includes its dataset so identical question IDs in different datasets remain separate.
