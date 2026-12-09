# refactor/runbrief-package: rename to `runbrief`, split the server, move dev code out

Branch: `refactor/runbrief-package` (5 commits on `main`, head `047ebee`)

## What changes

1. **Rename** the `mlflow_agent_retrieval` package to `runbrief`: the pyproject name,
   `uv.lock`, imports, `python -m` entry points, tests, bench, scripts and docs. The env vars
   (`MAR_DUCKDB`, `MLFLOW_TRACKING_URI`) and the data paths stay the same.
2. **Split `server/tools.py`** (1,500 lines) into `api.py` (public tools, `TOOLS`, `_call`),
   `context.py` (`Ctx`, `ToolError`), `format.py`, `limits.py`, `params.py` and `queries/*.py`
   (one module per tool family). There is no `tools.py` shim, and callers import
   `runbrief.server.api`.
3. **`runbrief/store.py`**: a single place for opening the mirror (read-only with retry) and for
   table and column lookups. `sync.py` is left alone.
4. **`runbrief_dev/`** at the repo root, outside the wheel, now holds `datasets/`, `ingest/`,
   `zoo/`, `fixture.py` and `measure.py`. `pytest` (`pythonpath = ["."]`) and `scripts/` put the
   repo root on `sys.path`.
5. **LCBench leftovers removed**: `config.LCBENCH` and `config.GROUND_TRUTH`, `limits.PRIMARY`,
   and the `train/` prefix stripping in metric resolution.

## Verification (reviewer)

- `uv run pytest -q`: **218 passed, 5 skipped**, the same count as `main`.
- **Verbatim move, checked with an AST comparison.** Every top-level function and class of the
  old `tools.py` was compared with its new home after normalising the names that lost their
  underscore. All private query functions are identical. The remaining differences are
  intended: the public wrappers now call `query_*`, their `PRIMARY` default became `None`
  (which had the same value), `Ctx` uses `store.tables`/`store.columns`, the "run sync first"
  error names `runbrief.sync`, and the `train/` stripping is gone.
- **Smoke, re-run independently** on `git archive` exports of `main` and of this branch
  (sync, digest, then 32 to 42 tool calls on each of 3 sqlite datasets). Outputs are
  **byte-identical**, and `main` also matches the engineer's saved "before" files.
- The wheel built from the merged tree contains only `runbrief/` (config, store, sync, digest,
  server). Nothing under `src/runbrief` imports `runbrief_dev`. `runbrief.server.app` imports
  and lists all 9 tools.
- Generality: the change removes LCBench-specific behaviour and adds no names.

## Notes

- One intentional behaviour change: a metric name like `train/loss` no longer resolves to
  `loss`. It now gets the normal did-you-mean answer. This is right for generic stores, but
  agents used to the old LCBench mapping will see an error instead of a silent remap.
- `pyproject.toml` and `uv.lock` were edited, which CONTRACT.md normally reserves for the lead.
  The rename needs it, so this is accepted.

## Verdict: APPROVE

Non-blocking follow-ups:
1. `docs/datasets/sklearn_optuna.md` still mentions `server.tools.PRIMARY` (historical text,
   since `PRIMARY` no longer exists) and the old exception module path. Add a note or update it.
2. `config.ROOT = parents[2]` only works from a source checkout. An installed wheel would
   resolve paths under site-packages. This predates the branch, but matters now that the
   package can be built on its own.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
