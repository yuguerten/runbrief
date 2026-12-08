# Dataset: sklearn_optuna (real CPU sweeps)

The first non-LCBench dataset. Every run is a real training run on CPU, logged with MLflow
the way practitioners do it: autolog for XGBoost, LightGBM and sklearn, hand-written epoch
loops for MLPs, Optuna studies as nested runs. Every metric, failure and exception really
happened. The goal is to show where runbrief (sync, digest, server), which so far has only seen
LCBench, stops generalising.

- Generator: `scripts/make_sweep_dataset.py`, logic in `src/mlflow_agent_retrieval/datasets/`
- Data (not in git): `~/fun/mlflow-agent-retrieval/data/datasets/sklearn_optuna/`
  - `mlflow.db` + `artifacts/`: the tracking store (22 MB + 18 MB, mostly autolog PNGs)
  - `ground_truth.parquet`: one row per non-FINISHED run. **Benchmark only.**
  - `experiments.parquet`: per experiment, the task, the primary metric and its direction, logging style. **Benchmark only.**
  - `manifest.json`: seed, timings, counts
  - `mirror.duckdb`: output of the current sync + digest (see "What breaks" below)

## Regenerate

```bash
cd ~/fun/runbrief-wt/dataset-sklearn-optuna      # or the main checkout once merged
export MLFLOW_TRACKING_URI=sqlite:////home/yuguerten/fun/mlflow-agent-retrieval/data/datasets/sklearn_optuna/mlflow.db
export MAR_DUCKDB=/home/yuguerten/fun/mlflow-agent-retrieval/data/datasets/sklearn_optuna/mirror.duckdb
uv run python scripts/make_sweep_dataset.py --reset          # --out defaults to the dir of MLFLOW_TRACKING_URI
uv run python -m mlflow_agent_retrieval.sync --full
uv run python -m mlflow_agent_retrieval.digest
```

Options: `--seed N` (default 0), `--jobs N` threads per model (default 2), `--small` (about 53 runs in
about 30 s, used by `tests/test_datasets_sweep.py`), `--only xgb_optuna digits_mlp ...`.
Without `MLFLOW_TRACKING_URI` the default `--out` is `<checkout>/data/datasets/sklearn_optuna`,
which in a worktree is the worktree itself (that's why the env var matters).

Cost of the full run (seed 0, `--jobs 2`, busy 8-core laptop): **243 s wall time, 396 s CPU time, 780 MB peak RSS**.
California housing (~400 KB) is downloaded once into `~/scikit_learn_data`.

Determinism: configurations, Optuna samples, metrics, statuses, failure messages and MLflow run
names (`random` is seeded before every `start_run`) are fixed for a given `--seed`. Run ids and
timestamps are not. The wall-clock budgets (time_budget kills) depend on the machine: a trial close
to its 2 s budget can go either way, and because TPE learns from failed trials, a different kill
can change the later samples of that study.

## Experiments

| experiment | task / data | logging | curves | primary metric (direction) | runs |
|---|---|---|---|---|---|
| `housing/xgb-optuna` | regression, California housing | xgboost autolog, 2 Optuna studies (wide 70 trials, refined 40), nested | yes, per boosting round | `validation_1-rmse` (min) | 112 |
| `cancer/lgbm-optuna` | binary, breast cancer | lightgbm autolog, 1 Optuna study (70), nested + manual `test_*` | yes, per iteration | `valid_0-binary_logloss` (min) | 71 |
| `cancer/logreg-optuna` | binary, breast cancer | sklearn autolog on a Pipeline, 1 Optuna study (60), nested + manual `roc_auc/f1/log_loss` | no, final only | `roc_auc` (max) | 61 |
| `housing/sklearn-baselines` | regression, California housing | sklearn autolog (Ridge, SGD, KNN, RF, HistGB) + manual `rmse_holdout/mae_holdout/r2_holdout` | no, final only | `rmse_holdout` (min) | 30 |
| `housing/mlp` | regression, housing (6k train rows, scaled) | manual, MLPRegressor `partial_fit` per epoch: `loss`, `val_rmse`, `val_r2`; final `test_*` | yes, per epoch | `val_rmse` (min) | 48 |
| `digits/mlp` | multiclass, 8x8 digits | manual, MLPClassifier `partial_fit` per epoch: `train_loss`, `val_accuracy`, `val_macro_f1`; final `test_*` | yes, per epoch | `val_accuracy` (max) | 45 |

`digits/mlp` is the deliberately LCBench-like control (`val_accuracy`, per-epoch curves).

Details worth knowing:
- XGBoost is fit with `eval_set=[(train), (val)]`, so autolog names the **train** curve
  `validation_0-rmse` and the validation curve `validation_1-rmse`. That's how XGBoost's own
  naming works, and lots of real code does exactly this.
- Optuna parents are normal MLflow runs in the same experiment (`optuna.role=study_parent`), with
  params `n_trials`, `best_<param>` and metrics `best_val_rmse`, `n_complete`, `n_pruned`, `n_failed`.
  Children carry `mlflow.parentRunId`, `optuna.study_name`, `optuna.trial_number`, `optuna.trial_state`.
- Autolog param names differ by family: XGBoost logs `num_boost_round` (not `n_estimators`) plus
  ~30 `None`-valued params; sklearn Pipelines log `logisticregression__C`, plus `steps` and
  `logisticregression` holding the estimator's repr.
- Autolog writes artifacts even with `log_models=False`: LightGBM feature-importance PNG/JSON, and
  confusion matrix / ROC / PR PNGs for sklearn classifiers. There's no switch to turn them off.
- Autolog batches metrics. When training raises mid-way (pruned or time budget), XGBoost/LightGBM
  autolog has only flushed the **first** point, so most KILLED trials have a 1-step curve (that's
  real autolog behaviour, not something the generator does).
- Notes (`mlflow.note.content`, 15 runs) are written from the previous real result, e.g.
  `"entertaining-croc-18: rmse_holdout still improving (0.6628 -> 0.5634). trying deeper trees: max_depth 10 -> 16"`.
- Seed repeats: 3 runs differing only in `random_state` in `housing/sklearn-baselines` (best RF),
  `housing/mlp` (best MLP) and `digits/mlp` (best MLP).
- `housing/sklearn-baselines` contains SGDRegressor runs on unscaled features that **silently
  diverge**: FINISHED, no exception, `rmse_holdout` up to 1.5e16. They aren't in the ground truth
  (it lists non-FINISHED runs only), but a good digest should flag them.

## Runs by status (seed 0)

| experiment | FINISHED | KILLED | FAILED | RUNNING | total |
|---|---|---|---|---|---|
| cancer/lgbm-optuna | 55 | 16 | 0 | 0 | 71 |
| cancer/logreg-optuna | 51 | 0 | 10 | 0 | 61 |
| digits/mlp | 42 | 1 | 1 | 1 | 45 |
| housing/mlp | 44 | 0 | 3 | 1 | 48 |
| housing/sklearn-baselines | 29 | 0 | 1 | 0 | 30 |
| housing/xgb-optuna | 57 | 55 | 0 | 0 | 112 |
| **all** | **278** | **72** | **15** | **2** | **367** |

## Failure kinds (ground truth)

| kind | n | status | where | what really happened | how it's reported |
|---|---|---|---|---|---|
| pruned | 68 | KILLED | xgb 52, lgbm 16 | `optuna.TrialPruned` raised by a training callback (PercentilePruner 75) | tag `optuna.pruned=true` (+ `optuna.trial_state=PRUNED`), no error tags |
| invalid_params | 10 | FAILED | logreg | `ValueError: Solver newton-cg supports only 'l2' or None penalties, got l1 penalty.` etc. | **only** a `traceback.txt` artifact |
| invalid_params | 1 | FAILED | sklearn-baselines | `InvalidParameterError: The 'max_features' parameter of RandomForestRegressor must be ... Got 'auto' instead.` | `error.type` / `error.message` tags |
| divergence | 3 | FAILED | housing/mlp | sklearn `ValueError: Solver produced non-finite parameter weights...` (SGD, lr 0.3-0.48) | **only** a `failure_reason` tag (`"ValueError: ..."`) |
| divergence | 1 | FAILED | digits/mlp | loss guard: `FloatingPointError: training loss 8.492e+10 at epoch 0 exceeds divergence guard 50` (SGD lr 20) | error tags |
| time_budget | 3 | KILLED | xgb | `TrialTimeBudgetExceeded: trial exceeded its 2s time budget after 420 boosting rounds (2.0s)` | error tags (`error.type` = `mlflow_agent_retrieval.datasets.common.TrialTimeBudgetExceeded`) |
| time_budget | 1 | KILLED | digits/mlp | `run exceeded its 12s time budget after 5 epochs (12.7s)` ((1024,1024) net, batch 8) | error tags |
| zombie | 2 | RUNNING | housing/mlp, digits/mlp | training subprocess SIGKILLed after epoch 5 / 3, so no end time | nothing |

Ground truth columns: `run_id, run_name, experiment, status, failure_kind, exception_type,
exception_message, error_convention, detail`. The generator checks it against MLflow at the end
(every non-FINISHED run is listed with its real status, and run counts match).

## What breaks in the current runbrief (sync, digest and server unchanged at 574e00e)

Nothing crashed: `sync --full` took 6.4 s (`7 experiments, 367 runs seen ... 65884 metric points via
2144 history calls`; the 7th is the empty `Default` experiment), and `digest` took 4.8 s
(`failures=89 tags=340`). But the answers are wrong in many places. Most important first.

### 1. Primary metric chosen by name prefix, so it's wrong or missing in 5 of 6 experiments
`digest.analysis.metric_roles` picks the first key starting with `val` that has a known direction.
`server.tools.PRIMARY = "val_accuracy"` is hard-coded.

| experiment | truth | digest primary |
|---|---|---|
| housing/xgb-optuna | `validation_1-rmse` | `validation_0-rmse` (**the train curve**) |
| cancer/lgbm-optuna | `valid_0-binary_logloss` | `valid_0-auc` (defensible, but not what the study optimised) |
| cancer/logreg-optuna | `roc_auc` | **None** |
| housing/sklearn-baselines | `rmse_holdout` | **None** |
| housing/mlp | `val_rmse` | `val_r2` (fine) |
| digits/mlp | `val_accuracy` | `val_accuracy` |

Consequences, quoted:
- The xgb memory calls the most overfit trial the best: `best r2 validation_0-rmse 0.0573 (... lr 0.304, max_depth 12 ...)`.
  By the real metric the best is r85 (`validation_1-rmse` 0.451). Cards rank on train rmse, e.g. r85: `validation_0-rmse 0.15 (best 0.143@ep430) #13/55`.
- With no primary, memory says `no FINISHED run with a finite metric` (logreg, sklearn-baselines) and cards say
  `no metrics logged` even for a FINISHED run that has 8 metrics (r254). `compare` prints an empty `final` table for the 3 RF seed repeats.
- `list_experiments` has a single `best final val_accuracy` column: `-` for 5 of 6 experiments.
- `leaderboard(e)` and `curve(alias)` with default args fail on 5 of 6: `No 'val_accuracy' values for FINISHED runs in housing/xgb-optuna.`
  With an explicit `metric=` they work, and directions are right (`validation_1-rmse (lower is better)`, `roc_auc (higher is better)`).

### 2. Failure classes are wrong for nearly every kind (crosstab of `run_failures` against the ground truth)

| ground truth \ digest | crash | nan_divergence | oom | stalled | time_limit |
|---|---|---|---|---|---|
| pruned (68) | | | | | **68** |
| invalid_params (11) | 10 | **1** | | | |
| time_budget (4) | **4** | | | | |
| divergence (4) | 1 | 1 | **2** | | |
| zombie (2) | | | | 2 | |

- **Pruned trials are reported as failures** (`time_limit`): `KILLED @step 44 (45/231 steps) after 0s; no error tag, killed by scheduler (likely time limit)`.
  `failures()` leads with `time_limit x68`, which buries the 21 real failures. The `optuna.pruned` tag is ignored. Pruning is a normal outcome, not a failure.
- **Time budget → crash**: `TrialTimeBudgetExceeded: trial exceeded its 2s time budget ...` matches none of the time patterns (`time ?limit|timeout|...`): "budget" and the exception name aren't covered.
- **invalid_params → crash, "no error tag"**: the traceback is only in the `traceback.txt` artifact, which sync never reads: `FAILED before first step (0/1 steps); no error tag`. There's no `invalid_params`/config-error class at all.
- **InvalidParameterError → nan_divergence**: the message `must be an int in the range [1, inf)` matches the `\binf\b` pattern.
- **Divergence → oom**: the `failure_reason` tag isn't read, so the heuristic fires: `FAILED before first step (0/15 steps), died at start with bs 256 (top 25%); no error tag (likely OOM)`.
  `failures()` then invents a pattern: `oom x2 ... shared: learning_rate_init ≥ 0.453 (2/2; ...); batch_size ≥ 256`.
- Zombies → `stalled` is correct: `RUNNING, no update for 55s (siblings finish in 0s); last step 5`.

### 3. Optuna nesting is lost; parents are treated as ordinary trials
`runs.parent_run_id` is NULL for all 367 runs although 240 have `mlflow.parentRunId` (sync only reads
`lineage.parent`). So cards say `vs best r2` instead of `parent r1`, study parents are ranked and
diffed like trials (`r1 ... vs best r2 | Δ max_depth 12→∅ ... +43 more`, tagged `truncated (1/231 steps)`),
and their `best_*` / `n_trials` params count as "varying": the overview shows `best_C 0.571–0.571`, and the
xgb memory's best-run line lists 45 params, mostly `None`/`nan`
(`best_colsample_bytree nan, ..., booster None, colsample_bylevel None, ...`).

### 4. Params from autolog and heterogeneous models flood params-based tools
- A param "varies" if it's missing on some runs: one experiment with 5 model families has 50+ params.
  sklearn-baselines memory: `explored: average {∅,False}; bootstrap {∅,True}; ... (+49 more)`;
  `what_matters` prints an empty table: `(+7 more params cut at token cap)` followed by 31 "no clear effect" names.
- Pipeline reprs are logged as params (`logisticregression=LogisticRegression(C=3.37..., penalty='elasticnet', ...)`, `steps=[('standardscaler', ...`).
  They end up in leaderboard columns and `what_matters`, and the logreg overview spends its 250-token budget on them.
- Run cards dump all ~40 XGBoost autolog params including `base_score=None booster=None ...`.
- Spurious failure pattern from a param that's missing: `10 crash ...: all alpha = nan (0% of others)` (logreg runs that failed before autolog logged params).

### 5. Shape tags assume a fixed epoch budget
`full_n` is the median step count of the experiment (231 for xgb), so early-stopped or shorter
FINISHED runs are tagged `truncated` (`189/231 steps`): 7 xgb, 11 lgbm, 17 housing/mlp, 14 digits.
With boosting, `n_estimators` is a hyperparameter and early stopping is normal. Also `converged (tail change +2.34pts)` on an rmse uses
LCBench's "pts" wording.

### Smaller issues
- Silent divergence isn't flagged: SGD runs with `rmse_holdout` 1.5e16 are FINISHED with no tag (final-only metrics get no shape tags),
  and they inflate the noise estimate: `Noise ~7.21e13`.
- Durations for pruned/killed autolog runs show `after 0s` and `best @ep0` because autolog flushed only one point (see above).
- `compare` on the 3-seed digits repeats still says `One seed per config ... upper bound from the 10 most similar configs`.
  It doesn't detect that the runs differ only in `random_state` (the noise estimate itself, ~0.016, is reasonable).
- `memory` writes `mom nan` for adam runs where `momentum` is not logged.
- Sync reports 7 experiments (includes the empty `Default`).
- `server/app.py` instructions and docstrings say "MLflow runs (LCBench)" and default `metric="val_accuracy"`.

What works: sync is fast and complete (all statuses, 65,884 points, inf/NaN handling); `curve`,
`leaderboard` and `what_matters` give sensible answers when given the right metric explicitly
(xgb: `max_depth R2 0.32 best in 7–10`); `search_notes` finds the human notes
(`"deeper trees"` → the 3 RF notes, `"seed noise"` → the 4 repeat notes); zombies are detected as `stalled`.
