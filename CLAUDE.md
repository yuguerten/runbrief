# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A token-efficient retrieval layer that lets coding agents, including small open-source models (7–32B), answer questions about hundreds of MLflow runs. The principle is **answers, not raw data**: tools return pre-digested plain-text summaries of a few hundred tokens instead of `search_runs` JSON dumps or full metric histories. Numeric questions go through DuckDB and never through vector search; embeddings are only for free text (notes, error messages).

`CONTRACT.md` is the source of truth for file ownership, MLflow tag conventions, and the exact DuckDB schemas passed between stages. Read it before changing any table, tag name or output format, and update it whenever an interface changes.

## Pipeline

```
data/raw/*.json ─convert─▶ data/lcbench/*.parquet ─import─▶ MLflow (mlflow.db)
   ─sync─▶ data/mirror.duckdb (runs, params, tags, metric_history, ...)
   ─digest─▶ same DuckDB (run_aliases, run_features, run_tags_derived, run_failures, run_cards, experiment_memory)
   ─▶ MCP server (stdio) ◀─ agents
```

- `scripts/convert_lcbench.py`: streams LCBench's ~1 GB JSON with ijson (it contains bare `Infinity` tokens, rewritten to a sentinel and then restored to `inf`) into `configs.parquet` and `curves.parquet`. Run it once.
- `scripts/import_lcbench.py` plus `ingest/`: replays LCBench into MLflow as realistic runs with injected failures (oom, nan_divergence, time_limit, stalled, crash), `lineage.parent` links and human-style notes. It writes `data/ground_truth/injections.parquet`.
- `sync.py`: incremental MLflow → DuckDB mirror using only the public `MlflowClient` API (so it works against remote servers), with a per-experiment `last_update_time` watermark.
- `digest/`: `run_digest(con)` recomputes every derived table idempotently. Aliases (`r1`, `r2`, ...) must stay stable across re-runs.
- `server/`: query and formatting logic lives in `server/tools.py` as plain functions; `server/app.py` holds the MCP wiring (mcp 2.x `MCPServer`, the renamed FastMCP). `server/fixture.py` builds the hand-made test DB. It opens DuckDB read-only.

**The ground truth in `data/ground_truth/` is for the benchmark only.** Sync, digest and server code must never read it.

## Commands

```bash
uv run pytest                                  # all tests (they use small synthetic fixtures, not the real data)
uv run pytest tests/test_digest.py::test_name  # a single test
uv run python scripts/convert_lcbench.py       # raw JSON -> parquet
uv run python scripts/import_lcbench.py --reset          # parquet -> MLflow (defaults: 6 datasets x 150 runs)
uv run python -m mlflow_agent_retrieval.sync [--full]    # MLflow -> DuckDB
uv run python -m mlflow_agent_retrieval.digest           # derived tables + cards
uv run python -m mlflow_agent_retrieval.server           # MCP server over stdio
uv run python -m mlflow_agent_retrieval.server.measure [--show]  # tokens per tool vs naive MLflow baseline
```

Paths come from `src/mlflow_agent_retrieval/config.py`. Override them with `MLFLOW_TRACKING_URI` (default `sqlite:///<root>/mlflow.db`) and `MAR_DUCKDB` (default `data/mirror.duckdb`).

Dependencies are managed with uv (`uv add ...`). `data/`, `mlflow.db` and `*.duckdb` are gitignored.

## Output conventions (server tools and run cards)

- Output is plain-text compact tables, never JSON. Numbers use 3 significant figures. Show run aliases, never UUIDs (UUIDs are accepted as input).
- Show only the params that vary within the result set.
- Each tool has a token budget stated in its docstring and enforced with truncation plus a "(+N more ...)" hint. Count tokens with tiktoken `cl100k_base`.
- Keep tool signatures simple (few params, sensible defaults, no free-form SQL), because weak models are the target users.

## Data notes (LCBench)

35 datasets × 2,000 configs, 52 epochs (0–51), one seed per config. Any significance claims in `compare` have to account for there being only one seed, and use noise estimated from near-duplicate configs or the variance of the curve tails. Metric names drop the `Train/` prefix, and `Train/test_result` becomes `test_accuracy`. Accuracies are in percent (0–100), while balanced accuracies are fractions (0–1).

`design/` holds the system diagram (`gen_diagram.py` → `.excalidraw`, plus a local HTML viewer).
