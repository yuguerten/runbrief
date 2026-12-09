# Team contract: runbrief

Goal: let coding agents (including small open-source models, 7–32B) answer questions about
hundreds of MLflow runs with a few hundred tokens instead of hundreds of thousands.
Rule of thumb: **answers, not raw data**. Numbers go through DuckDB, never through vector search.

```
LCBench parquet ──importer──▶ MLflow (sqlite) ──sync──▶ DuckDB mirror ──digest──▶ cards / features / memory
                                                                     └──────────────▶ MCP server ◀── agents
```

## Paths and environment
- Project root: `~/fun/mlflow-agent-retrieval`; package: `src/runbrief/`
- Code layout. Installed package `src/runbrief/`: `config.py` (paths), `store.py` (DuckDB connections and
  schema lookups), `sync.py`, `digest/`, `server/` (`app.py` MCP wiring, `api.py` public tool functions,
  `context.py` per-call Ctx and name resolution, `format.py` text/tokens, `limits.py` budgets, `params.py`,
  `queries/` one module per tool family). Development-only code lives at the repo root in `runbrief_dev/`
  (not installed): `datasets/` and `ingest/` (dataset generators and importers), `zoo/` (shape zoo),
  `fixture.py` (hand-made server test DB), `measure.py` (tokens per tool vs naive baseline). Use it from the
  repo root: `uv run python -m runbrief_dev.measure`; pytest and `scripts/` put the root on `sys.path`.
- Run everything with `uv run ...`. **Do not edit `pyproject.toml` / `uv.lock`**: shared deps are
  already installed (mlflow, duckdb, pandas, pyarrow, numpy, scipy, scikit-learn, tiktoken, mcp, pytest).
  If you need another one, say so in your final report.
- MLflow tracking URI: `sqlite:///<root>/mlflow.db` (env `MLFLOW_TRACKING_URI` overrides). `file:///path/mlruns` and
  plain paths work too: the sync sets `MLFLOW_ALLOW_FILE_STORE=true` for its own process (MLflow 3.x refuses file
  stores without it; runbrief only reads them). The sync never writes into a file store: it reads through a
  temporary symlink view (MLflow's FileStore would otherwise create `.trash/`), so read-only stores work.
- DuckDB mirror: `<root>/data/mirror.duckdb` (env `MAR_DUCKDB` overrides)
- LCBench data (read-only input): `data/lcbench/configs.parquet`, `data/lcbench/curves.parquet`
- Shared helpers: `src/runbrief/config.py` (paths). Owned by lead.

## Ownership: only edit your own files
| Role | Owns |
|---|---|
| Lead / reviewer | `CONTRACT.md`, `CLAUDE.md`, `config.py`, `README.md`, `scripts/convert_lcbench.py` |
| Data engineer | `scripts/import_lcbench.py`, `runbrief_dev/ingest/`, `runbrief_dev/datasets/`, `tests/test_ingest*.py` |
| Sync engineer | `src/.../sync.py`, `tests/test_sync*.py` |
| Digest engineer | `src/.../digest/`, `tests/test_digest*.py` |
| MCP engineer | `src/.../server/`, `runbrief_dev/fixture.py`, `tests/test_server*.py` |
| Benchmark engineer | `bench/`, `tests/test_bench*.py` (the only role allowed to read `data/ground_truth/`) |

Need a change in someone else's file or in this contract? Don't make it: put it in your final report.

## MLflow conventions (written by importer, read by sync)
- One experiment per LCBench dataset, named `lcbench/<dataset>`.
- One run per config; run name `cfg-<config_id>`.
- Params: the 17 LCBench hyperparameters, original names (`learning_rate`, `batch_size`, ...).
- Metrics: per-epoch history, `step = epoch`, names without the `Train/` prefix
  (`loss`, `train_accuracy`, `val_accuracy`, `val_cross_entropy`, `val_balanced_accuracy`,
  `test_accuracy`, `test_cross_entropy`, `test_balanced_accuracy`, `lr`, ...). Timestamps follow LCBench `time`.
- Tags:
  - `lineage.parent`: run_id of the run this one was derived from (optional)
  - `mlflow.note.content`: free-text hypothesis / note (optional)
  - `error.type`, `error.message`: for failed or killed runs (optional)
  - `source.dataset`, `source.config_id`: provenance
  - `sweep.batch`: launch batch index (runs go out in batches of 8–30); `mlflow.user`, `mlflow.source.*`: realism
- Extra metric `time`: cumulative training seconds per epoch (not a quality metric).
- Error types used: `torch.cuda.OutOfMemoryError`, `FloatingPointError` (NaN), `SlurmTimeLimit`, generic exceptions (crash).
- Non-finite values: MLflow's sqlite store saves +inf as ~1.797e308. Readers treat `>= 1e300` as +inf.
- Status: `FINISHED`, `FAILED`, `KILLED`, or `RUNNING` (stalled zombie, no end time).
- Ground truth for injected problems goes in `data/ground_truth/injections.parquet`.
  **Only the benchmark may read it**: sync, digest and server must never touch it.

## Sync semantics (as built)
- MLflow runs have no `last_update_time` field. Each sync lists every run (cheap, no history), diffs against the mirror,
  and fetches metric history only for runs that are new or whose status or latest metrics changed. Tag- or param-only
  changes upsert the row and keep the stored history. Deleted runs and experiments are removed.
- `runs.last_update_time` = max(start, end, latest metric timestamp); `sync_state` stores the per-experiment max.
- One bad run never stops a sync. Runs, experiments or metric histories MLflow cannot read are skipped and recorded
  in `sync_issues` (current state for the synced scope; `first_seen` survives re-syncs). Runs of an unreadable
  experiment stay in the mirror as last synced. A run with an unreadable history keeps its other rows, gets no
  `metric_history` (never a partial one) and is retried on every sync. For file stores, when `search_runs` fails for
  an experiment, the sync lists its run folders and calls `get_run` per run.
- Experiments are keyed by `experiment_id` everywhere. `runs.experiment_name` is the **display name**: the MLflow
  name, or `name [short id]` when several experiments share it (short id = id if ≤ 8 chars, else its shortest
  unique prefix of ≥ 6 chars). It is refreshed on every sync (renames, new clashes). The server accepts the display
  name, the experiment id or the short id; a bare ambiguous name gets an error listing the candidates.
- **Readers (digest, server) open DuckDB per call and close it**, read-only for the server. A long-lived connection
  in another process blocks the sync from writing.

## DuckDB schema (written by sync; read by digest and server)
```
runs(run_id VARCHAR PRIMARY KEY, experiment_id VARCHAR, experiment_name VARCHAR, run_name VARCHAR,
     status VARCHAR, start_time TIMESTAMP, end_time TIMESTAMP, last_update_time BIGINT,
     parent_run_id VARCHAR, note VARCHAR, error_type VARCHAR, error_message VARCHAR)
params(run_id VARCHAR, key VARCHAR, value VARCHAR)            -- raw strings as MLflow stores them
tags(run_id VARCHAR, key VARCHAR, value VARCHAR)
metric_history(run_id VARCHAR, key VARCHAR, step BIGINT, value DOUBLE, timestamp BIGINT)
metrics_latest(run_id VARCHAR, key VARCHAR, value DOUBLE, step BIGINT)
sync_state(experiment_id VARCHAR PRIMARY KEY, last_synced_update_time BIGINT, synced_at TIMESTAMP)
experiment_tags(experiment_id VARCHAR, key VARCHAR, value VARCHAR)
experiments(experiment_id VARCHAR PRIMARY KEY, name VARCHAR, display_name VARCHAR)  -- all active experiments
sync_issues(kind VARCHAR, experiment_id VARCHAR, run_id VARCHAR, error VARCHAR,     -- kind: experiment | run | history
            first_seen TIMESTAMP, last_seen TIMESTAMP)                              -- run_id NULL for kind=experiment
```

## DuckDB schema (written by digest; read by server)
```
run_aliases(run_id VARCHAR PRIMARY KEY, alias VARCHAR UNIQUE)     -- short ids: r1, r2, ... stable
run_features(run_id VARCHAR, metric VARCHAR, final DOUBLE, best DOUBLE, best_step BIGINT,
             n_steps BIGINT, tail_slope DOUBLE, first_nonfinite_step BIGINT)
run_tags_derived(run_id VARCHAR, tag VARCHAR, reason VARCHAR)     -- fixed vocabulary: converged, plateau, diverged, overfit, unstable, still_improving,
                                                                  -- truncated, stalled, no_learning, nonfinite_loss. Steps/values go in `reason`, never in `tag`.
run_failures(run_id VARCHAR PRIMARY KEY, failure_class VARCHAR, evidence VARCHAR)  -- oom, nan_divergence, time_limit, stalled, crash
run_cards(run_id VARCHAR PRIMARY KEY, alias VARCHAR, card VARCHAR, n_tokens INTEGER)
experiment_memory(experiment_id VARCHAR PRIMARY KEY, summary VARCHAR, n_tokens INTEGER, updated_at TIMESTAMP)
```
`run_features.final` is NULL when the last value is non-finite. Real LCBench inf-loss runs that recover get `nonfinite_loss` (not a failure).
The digest exposes `run_digest(con)` that recomputes all of the above, idempotently.

## Output rules (server and cards)
- Plain-text compact tables, never JSON dumps. Numbers to 3 significant figures. Use aliases for run references. The leaderboard also shows MLflow run names in a separate column. Never show UUIDs.
- Only show params that **vary** within the result set.
- Count tokens with tiktoken `cl100k_base` and state each tool's budget in its docstring.
- Hard caps as built: list_experiments 400, overview 250, leaderboard 600, what_matters 200, compare 350, run 250,
  curve 120, failures 300, search_notes 300. `cfg-N` run names are not unique across experiments; the server maps them to aliases.
- LCBench has one seed per config, so `compare` reports an upper-bound noise estimate from the most similar configs. Don't fake seed reruns.

## Done means
- Code under `uv run pytest` passes, with tests that use small synthetic fixtures (no dependency on the full dataset).
- Final report: what you built, how to run it, measured numbers, open issues, requests to other roles.

## Git workflow (from 2026-12-08)
- `main` is the integration branch. Nobody commits to `main` directly; the lead merges reviewed branches.
- One engineer = one branch = one git worktree under `~/fun/runbrief-wt/<branch-slug>/` (the lead creates it).
  Work, test and commit ONLY inside your own worktree. Run `uv sync` there once; use `uv run` for everything.
- Data is shared and NOT in git: use absolute paths under `~/fun/mlflow-agent-retrieval/data/`
  (LCBench: `data/lcbench/`, `mlflow.db` at the repo root, mirror `data/mirror.duckdb`; new datasets go in
  `data/datasets/<name>/` with their own `mlflow.db` and `mirror.duckdb`). Never write into another dataset's files.
- Commits: small and focused, imperative subject (`digest: infer metric direction from data`), body explains why.
  End every commit message with:  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- Only the branch that needs new dependencies edits `pyproject.toml` / `uv.lock` (say so in its PR).
- Never push, never rewrite another branch's history, never merge yourself. The reviewer prepares a PR description
  in `docs/prs/<branch-slug>.md`; the lead merges after the user approves.
- Done = tests pass in your worktree (`uv run pytest -q`), branch committed, final report with commit list.
