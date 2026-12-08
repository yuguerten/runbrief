"""MCP wiring (stdio). All logic lives in tools.py; this file only exposes it.

Run: uv run python -m mlflow_agent_retrieval.server
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from mlflow_agent_retrieval.server import tools as T

INSTRUCTIONS = """Answers about MLflow runs. Run labels include a short alias like r12 and the MLflow run name.
Start with list_experiments(), then overview(experiment), leaderboard(experiment),
what_matters(experiment), failures(), run(alias), curve(alias), compare([aliases]),
search_notes(query). All outputs are short plain text."""

mcp = MCPServer("mlflow-runs", instructions=INSTRUCTIONS)


@mcp.tool(structured_output=False)
def list_experiments() -> str:
    """List all experiments: runs, best primary metric (with run name and alias), failure count.
    Output: under 400 tokens."""
    return T.list_experiments()


@mcp.tool(structured_output=False)
def overview(experiment: str) -> str:
    """Summary of one experiment: notes, run status counts, which params vary.
    experiment: name like "lcbench/APSFailure" (or just "APSFailure").
    Output: about 200 tokens (cap 250)."""
    return T.overview(experiment)


@mcp.tool(structured_output=False)
def leaderboard(experiment: str, metric: str | None = None, k: int = 10,
                status: str = "FINISHED", group: str | None = None) -> str:
    """Best k runs of an experiment, sorted by the final value of metric.
    Omit metric to use the experiment's primary metric. Shows only differing params.
    status: FINISHED, FAILED, KILLED, RUNNING or ALL.
    group: a sweep/study or seed/fold parent run (alias or name) to rank its child runs,
    or "tag=value" (e.g. "series_id=A12"). By default parents of sweeps and child repeats are hidden.
    Output: about 500 tokens (cap 600)."""
    return T.leaderboard(experiment, metric, k, status, group)


@mcp.tool(structured_output=False)
def what_matters(experiment: str, metric: str | None = None) -> str:
    """Which hyperparameters change the metric most, and in which direction.
    Output: about 150 tokens (cap 200)."""
    return T.what_matters(experiment, metric)


@mcp.tool(structured_output=False)
def compare(runs: list[str] | str) -> str:
    """Compare 2 to 6 runs by alias, e.g. ["r3", "r7"]: differing params, metrics,
    tags, and whether the gap is bigger than the noise.
    Output: about 300 tokens (cap 350)."""
    return T.compare(runs)


@mcp.tool(structured_output=False)
def run(alias: str) -> str:
    """One run: its summary card and full config. alias like "r12".
    Output: about 150-200 tokens (cap 250)."""
    return T.run(alias)


@mcp.tool(structured_output=False)
def curve(alias: str, metric: str | None = None, points: int = 10) -> str:
    """Learning curve of one run as step:value pairs on one line (max 20 points).
    Output: about 80 tokens (cap 120)."""
    return T.curve(alias, metric, points)


@mcp.tool(structured_output=False)
def failures(experiment: str | None = None) -> str:
    """Failed, killed and stalled runs grouped by cause, with counts, shared
    config pattern and example aliases. Leave experiment empty for all.
    Output: about 200 tokens (cap 300)."""
    return T.failures(experiment)


@mcp.tool(structured_output=False)
def search_notes(query: str, experiment: str | None = None, k: int = 5) -> str:
    """Keyword search over run notes, error messages and run cards.
    Example: search_notes("out of memory").
    Output: about 300 tokens (cap 300)."""
    return T.search_notes(query, experiment, k)


def main() -> None:
    mcp.run("stdio")
