# fix/robust-sync: sync survives real MLflow file stores

Branch: `fix/robust-sync` (5 commits on `main`, head `05085c9`)

## Why

Syncing a real lab `mlruns/` folder failed in several ways: MLflow 3.x refuses file stores
unless `MLFLOW_ALLOW_FILE_STORE=true` is set, one run with an empty `meta.yaml` (a job killed
while writing it) made `search_runs` fail for its whole experiment, a run folder without
`artifacts/` made `get_metric_history` fail, and experiments that share a name were merged
under that one name.

## What changes

- **File stores without the env var.** `file://` URIs and plain paths are detected and
  `MLFLOW_ALLOW_FILE_STORE=true` is set for the sync process only. A missing folder is now an
  error. Before, MLflow quietly created an empty store and the sync mirrored nothing.
- **The store is never written.** MLflow's FileStore creates `.trash/` when it is missing. The
  sync now reads through a temporary folder of symlinks, plus an empty `.trash/` when the store
  has none, so read-only stores work and nothing is created inside the user's store.
- **One bad run never stops a sync.** When `search_runs` fails for a file-store experiment, the
  sync lists the run folders and calls `get_run` on each one, skipping the runs that fail.
  Experiments that cannot be read are skipped and their mirrored runs are kept. If a run's
  metric history cannot be read, the run keeps its other rows, gets no partial history, and is
  retried on every sync. Permanent MLflow error codes are no longer retried.
- **New table `sync_issues`** with columns kind, experiment_id, run_id, error, first_seen and
  last_seen. It records what was skipped, with a short layout diagnosis ("meta.yaml empty or
  missing", "run folder lacks artifacts/"). The sync summary line counts the skipped items, and
  `list_experiments` shows one line for them.
- **Duplicate experiment names.** A new `experiments` table holds the id, the raw name and the
  display name. `runs.experiment_name` becomes `name [short id]` when a name is shared, and it
  is refreshed on every sync, so renames and new clashes reach runs that did not change. The
  server accepts the display name, the experiment id or the short id. A bare shared name returns
  an error that lists the candidates. Digest cards keep the short id.
- CONTRACT.md documents file stores, `sync_issues`, `experiments` and display names.

## Verification (reviewer)

- `uv run pytest -q`: **225 passed, 5 skipped**. The skips are the slow zoo tests and the test
  that needs statsmodels. `tests/test_sync_robust.py` adds 7 tests, built on synthetic damaged
  stores: env var, missing folder, empty `meta.yaml`, missing `artifacts/`, unreadable
  experiment (full and incremental), duplicate names including a rename, process executor, and
  a read-only store without `.trash/` checked with an mtime and content snapshot.
- Smoke on three sqlite datasets (sync, digest, 32 to 42 tool calls each): output is
  byte-identical to `main`. These stores have no issues and no duplicate names, so nothing
  changes for them, as intended.
- Real lab file store (private, read-only copy), on the merged code: 111 experiments, 199 runs
  mirrored, 9 unreadable runs recorded (all empty `meta.yaml`, in 3 experiments), 4 shared
  names covering 8 experiments shown as `name [6-char id]`, 2.47M metric points. The store
  checksum was unchanged after the sync.
- Generality: no metric, param, run or experiment names are hard-coded. The only fixed names
  are MLflow's own file-store folder names (`tags`, `datasets`, `traces`, `models`, `.trash`).

## Verdict: APPROVE

Non-blocking follow-ups:
1. A run that was mirrored and is now unreadable (for example a `meta.yaml` read mid-rewrite by
   a running job) gets deleted from the mirror until it can be read again. Unreadable
   experiments, by contrast, are kept. It would be more consistent to keep the last good copy
   of such runs too, as is already done for experiments.
2. `Ctx.experiment` accepts a short-id prefix of 4 or more characters, but displayed short ids
   are at least 6. A 4-digit input, such as a year, could silently resolve to an experiment
   whose id happens to start with it. Require at least 6 characters, or the full id when it is
   8 characters or fewer.
3. `_exp_short` in the digest treats any name that ends in ` [word]` as carrying a short id.
   That is harmless today, but `experiments.display_name` should be the source rather than a
   regex.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
