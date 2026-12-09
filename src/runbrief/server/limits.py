"""Token budgets and argument limits of the MCP tools (CONTRACT.md "Hard caps")."""
from __future__ import annotations

BUDGETS = {
    "list_experiments": 400,
    "overview": 250,
    "leaderboard": 600,
    "what_matters": 200,
    "compare": 350,
    "run": 250,
    "curve": 120,
    "failures": 300,
    "search_notes": 300,
    "schema": 1000,
    "find": 700,
}
STATUSES = ("FINISHED", "FAILED", "KILLED", "RUNNING")
MAX_NOISE_RUNS = 1500  # pairwise noise estimate is O(n^2): sample above this
MAX_K = 50
MAX_POINTS = 20
MAX_COMPARE = 6
