# review/phase01: integrate fix/robust-sync and refactor/runbrief-package

Branch: `review/phase01` (based on `main` `6f1a426`). Nothing was pushed and no engineer branch
was modified.

## Merge order

1. `git merge --no-ff fix/robust-sync` (`05085c9`): clean.
2. `git merge --no-ff refactor/runbrief-package` (`047ebee`): one conflict, resolved by hand.

## Conflicts and resolution

| File | Conflict | Resolution |
|---|---|---|
| `src/mlflow_agent_retrieval/server/tools.py` | modify/delete: robust-sync edited it, the refactor split it and deleted it | Deleted. The robust-sync edits were re-applied to the new modules: `Ctx.raw_exp_names`, `Ctx.unreadable` and the short-id / shared-name branch of `Ctx.experiment` went to `src/runbrief/server/context.py`, and the `sync_issues` header line of `list_experiments` went to `src/runbrief/server/queries/overview.py`. An AST diff against the robust-sync `Ctx` shows that only the refactor's own changes differ. |
| `tests/test_sync_robust.py` | none (new file on robust-sync), but it imported the old package | Switched to `runbrief.digest`, `runbrief.server.api`, `runbrief.server.context` (`Ctx`, `ToolError`) and `runbrief.sync`. |
| `CONTRACT.md` | auto-merged | Checked by hand. The robust-sync paragraphs (file stores, `sync_issues`, display names, schema rows) sit next to the refactor's code-layout paragraph, and no old package path is left. |
| `src/runbrief/sync.py`, `src/runbrief/digest/core.py` | auto-merged through the rename | Checked: robust-sync logic present, and the docstring and CLI name `runbrief.sync`. |

## Results on the merged code

- `uv run pytest -q`: **225 passed, 5 skipped** (218 from `main`/the refactor plus 7 from
  robust-sync). The skips are the slow zoo tests, which are opt-in, and the test that needs
  statsmodels.
- **Smoke comparison** (the engineer's `smoke.py`, run on `git archive` exports of `main`,
  each branch and the merge, against fresh copies of the 3 sqlite datasets): **all outputs are
  byte-identical to `main`**, and `main` matches the engineer's saved "before" files. No
  differences needed explaining: robust-sync only changes output when a store has unreadable
  items or shared names, and these datasets have neither. The `list_experiments` header line
  for `sync_issues` appears only when that table has rows.
- **Real lab file store** (private, read-only copy with write permission removed; numbers only):
  - full sync in 22.1 s: 111 experiments, 199 runs mirrored, 2,473,989 metric points;
    `sync_issues` has 9 rows, all of kind `run`, all diagnosed as "meta.yaml empty or missing",
    in 3 experiments; digest took 5.3 s with 89 experiment memories;
  - 4 names are shared by 8 experiments, all shown as `name [6-char id]`;
  - `list_experiments`: header "89 experiments (199 runs)", then
    "Unreadable in MLflow, skipped at sync: 9 runs." The listing is token-capped at 7 of 89 rows
    (+82 cut), so no `[id]` label is visible in the cap;
  - `overview(label)` puts the label in the header for 8 of 8; `leaderboard(label)` works, and
    `leaderboard(short id)` gives the same output; `leaderboard(bare shared name)` returns the
    "shared by 2 experiments" error with both labels;
  - the store's path, size and mtime listing was **unchanged** after the sync, process-pool
    executor included.

## Verdicts

- `fix/robust-sync`: **APPROVE** (see docs/prs/fix-robust-sync.md)
- `refactor/runbrief-package`: **APPROVE** (see docs/prs/refactor-runbrief-package.md)

No blocking issues. No bug fixes were needed on this branch.

## Follow-ups (not blocking)

1. Sync: a run that was mirrored and is now unreadable is deleted until it can be read again.
   Keep its last good copy, as is already done for unreadable experiments.
2. Server: the short-id prefix match accepts 4 or more characters, but displayed ids are at
   least 6. Require at least 6 characters, or the exact id, so that a 4-digit input cannot
   silently pick an experiment.
3. Digest: take the short id from `experiments.display_name`, not from a ` [word]` regex.
4. `list_experiments` on a real store with 89 experiments shows only 7 rows within its
   400-token budget, because the "best final primary" column is wide. This predates both
   branches but is the first real-data sign of it: consider a narrower row, or pagination with
   a filter.
5. Docs: `docs/datasets/sklearn_optuna.md` still mentions `server.tools.PRIMARY`.
6. `config.ROOT` assumes a source checkout, which breaks an installed wheel. This predates both
   branches.
7. A script that calls `sync()` at module top level on a file store crashes with
   `BrokenProcessPool`, because the auto executor picks processes and spawn re-imports
   `__main__`. Standard multiprocessing behaviour, and the CLI is unaffected, but worth one
   line in the `sync()` docstring.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
