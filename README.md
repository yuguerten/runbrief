# runbrief

Ask your coding agent about your MLflow runs in plain language, such as "which run did best?",
"did the warmup help?", "why did these runs crash?" or "did this one overfit?", and get short,
precomputed answers instead of pages of raw run JSON.

runbrief is an [MCP](https://modelcontextprotocol.io) server. It keeps a local, read-only copy
of your MLflow store, precomputes summaries (curves, failures, effects, which settings matter)
and answers in a few hundred tokens per tool call. It works with any MLflow store: local files,
SQLite or a remote tracking server. It **never writes to MLflow**.

## Quick start

You need [uv](https://docs.astral.sh/uv/). runbrief is not installed permanently: `uvx`
fetches it into an isolated environment.

**1. Build the mirror once.** This step is optional for small stores, but it avoids a long wait
the first time the agent starts.

```bash
uvx runbrief sync --tracking-uri http://localhost:5000      # or sqlite:///path/to/mlflow.db, or ./mlruns
```

**2. Add it to your agent.**

Claude Code:

```bash
claude mcp add runbrief -- uvx runbrief serve --tracking-uri http://localhost:5000
```

Codex CLI:

```bash
codex mcp add runbrief -- uvx runbrief serve --tracking-uri http://localhost:5000
```

or in `~/.codex/config.toml`:

```toml
[mcp_servers.runbrief]
command = "uvx"
args = ["runbrief", "serve", "--tracking-uri", "http://localhost:5000"]
startup_timeout_sec = 60
```

Cursor, VS Code and other MCP clients (JSON config):

```json
{
  "mcpServers": {
    "runbrief": {
      "command": "uvx",
      "args": ["runbrief", "serve", "--tracking-uri", "http://localhost:5000"]
    }
  }
}
```

**3. Ask.** For example: *"Which of my runs did best on validation accuracy, and what mattered
most?"*

Use absolute paths for local stores (`sqlite:////home/me/project/mlflow.db`), or run
`uvx runbrief where --tracking-uri ...` to check what runbrief resolves. If you leave out
`--tracking-uri`, runbrief uses `MLFLOW_TRACKING_URI`, then MLflow's default.

## Staying up to date

`runbrief serve` answers from the mirror at once and updates it in the background at startup.
New runs appear as soon as that update finishes. To also update while the agent runs:

```bash
uvx runbrief serve --tracking-uri http://localhost:5000 --every 10   # every 10 minutes
```

You can update by hand with `uvx runbrief sync`, which is incremental: only runs that changed
are fetched. Updates are built on a copy that replaces the mirror when complete, so the agent
never sees a half-written mirror. Use `--no-sync` to serve the mirror exactly as it is.

The mirror lives in `~/.cache/runbrief/`, one file per tracking URI. Set it with `--db PATH`
or `RUNBRIEF_DB`.

## Tools the agent gets

| Tool | Answers |
|---|---|
| `list_experiments`, `overview` | What is there: experiments, run counts, best run, what varies |
| `schema`, `find` | What is logged, and where a word or concept appears (names, params, tags, notes) |
| `leaderboard` | Best runs by a metric |
| `compare`, `run`, `curve` | Side-by-side runs, one run's full config, learning curves |
| `failures`, `search_notes` | Crashed, killed and stalled runs by cause; search over notes and errors |
| `what_matters`, `effect`, `analyze` | Which settings matter, whether one setting helps (matched runs, seed noise) |
| `query` | Read-only SQL over the mirror, for anything else |

Every output is plain text, token-capped, and names the metric it used along with the
alternatives. Runs are shown by name with a short alias such as `r12`.

## Commands

```
runbrief serve  [--tracking-uri URI] [--db PATH] [--every MIN] [--no-sync]
runbrief sync   [--tracking-uri URI] [--db PATH] [--full] [--experiments EXP ...]
runbrief where  [--tracking-uri URI] [--db PATH]
```

## Development

```bash
git clone https://github.com/yuguerten/runbrief && cd runbrief
uv sync
uv run pytest
uv run runbrief serve --tracking-uri sqlite:///mlflow.db
```

`uv sync` also installs the `bench` dependency group, which the benchmark harness and its
datasets need. Users of runbrief don't need it.
