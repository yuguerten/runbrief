# M4 Hourly forecasting dataset

Real forecasting fits against the public [M4 Hourly training series](https://github.com/Mcompetitions/M4-methods/tree/master/Dataset/Train). Seasonal-naive, Fourier ridge, ETS, ARIMA and LightGBM models log 48-hour rolling-origin forecasts. The backtest experiment logs one run per configuration and a child per completed or attempted fold. The parent records fold means where available. The per-series experiment logs one metric point per metric and identifies the series with a tag. Fit errors and the configured time-budget stop are recorded as MLflow statuses. Some failed runs have only a status, so the benchmark ground truth keeps the original error separately.

| Experiment | FINISHED | FAILED | KILLED |
| --- | ---: | ---: | ---: |
| `forecast/m4-hourly-backtest` | 56 | 6 | 1 |
| `forecast/m4-hourly-per-series` | 400 | 0 | 0 |

## Reproduce

From the repository worktree:

```bash
dataset="$HOME/fun/mlflow-agent-retrieval/data/datasets/timeseries"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --with statsmodels --with lightgbm \
  python scripts/make_timeseries_dataset.py --out "$dataset" --workers 2
uv run python scripts/probe_dataset.py "$dataset" \
  --query 'weekly lag' --query 'convergence' \
  --call "leaderboard('forecast/m4-hourly-backtest', 'smape')" \
  --call "leaderboard('forecast/m4-hourly-per-series', 'mase')" \
  --call "what_matters('forecast/m4-hourly-backtest', 'smape')" \
  --call "compare(['r52','r53','r54'])" --call "run('r52')" \
  --call "curve('r53', 'smape_by_horizon')"
```

The ETS and ARIMA configs need statsmodels and the LightGBM configs need lightgbm. Neither is a project dependency, so run the generator with `uv run --with statsmodels --with lightgbm`. Without them those configs are skipped, and `test_ts_real_failures` is always skipped under a plain `uv run pytest`. Run `uv run --with statsmodels --with lightgbm pytest tests/test_datasets_domains.py` to cover it.

Use a fresh output directory to keep an existing snapshot, or pass `--reset` to replace its tracking database and ground truth. `--reset` only deletes a directory that holds this generator's `.runbrief-dataset.json` manifest with `"dataset": "timeseries"`; anything else is refused. Add `--small --source synthetic` for an offline smoke test. Wall-clock fit limits can change which configurations finish on different hardware. The observed full fixture took 125 s after source loading. Baseline sync took 5.4 s for 5,496 metric-history points, digest took 0.6 s and the resulting DuckDB mirror was 5.3 MB. Data and the local probe transcript remain outside Git. Only benchmark code reads `ground_truth.parquet`.

## Observed against the baseline (574e00e)

| Finding | Evidence from the probe |
| --- | --- |
| The default metric is hard-coded. | `leaderboard` and `what_matters` respond with `Metric 'val_accuracy' not found`. The basic experiment list instead put `fit_seconds` in its “best final” column. |
| Forecasting errors rank in the wrong direction. | Both `smape` and `mase` are described as `higher is better`. The per-series MASE leaderboard placed 15.6 ahead of 11.3. |
| Parent and fold runs are mixed. | The same backtest leaderboard returned parent configurations and child rows named `fold-0` or `fold-2`. `compare(['r52','r53','r54'])` displayed the parent and its folds as peers. |
| Run summaries miss logged values. | `run('r52')` says `no metrics logged`, while `curve('r52', 'smape')` returns the actual aggregate 9.83. It also labels the finished, final-only aggregate `truncated`. |
| A horizon is shown as a training step. | `curve('r53', 'smape_by_horizon')` reports `48 steps` and calls the maximum `best 20.4@47`. These are forecast horizons and lower error is better. |

Failures and note search did return useful grouped evidence. No tool crashed during the probe and the recorded calls stayed within their token budgets.

## More findings for the core engineer

| Finding | Evidence from the probe |
| --- | --- |
| Per-series runs are not grouped by `series_id`. | `what_matters('forecast/m4-hourly-per-series', 'mase')` says `No param explains more than 5% of the variance`, listing `model` under no effect, because MASE is compared across 80 different series instead of within each series. The `series_id` tag appears in no tool output. |
| Direction-less metrics lose their best value. | `mase` matches neither direction list, so every row of the MASE leaderboard shows `best NaN`. `smape` and `mape_h*` contain `map` and are treated as higher is better. |
| Folds are not parents. | The sync reads `lineage.parent` only, so `runs.parent_run_id` is NULL for all 48 fold runs even though each carries `mlflow.parentRunId`. `run('r53')` (a fold) shows no parent or sibling folds. |
| Every finished parent is tagged `truncated`. | The reference curve of a parent has 1 point while sibling folds log 48 `smape_by_horizon` points, so `run('r52')` reads `why: truncated (1/48 steps)`. |
| Config errors and budget stops are misnamed. | The invalid `num_leaves=1` and the ETS too-short-series ValueError both land in `crash`. The budget-stopped ARIMA backtest is `time_limit @ep0/47`, which reads as a 47-epoch run. |
| Fit warnings are not searchable. | `search_notes('convergence')` returns `No matches` although a run failed with `ConvergenceWarning` and ARIMA folds carry `fit.convergence_warnings` tags. The tokenizer keeps `ConvergenceWarning` as one word and tags are not indexed. |

Performance is not a problem at this size: 463 runs sync in about 5 s and digest in 0.6 s.
