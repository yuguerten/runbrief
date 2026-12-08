"""CLI: `uv run python -m mlflow_agent_retrieval.digest [--db PATH] [--show N]`."""
from __future__ import annotations

import argparse

import duckdb

from ..config import duckdb_path
from .core import run_digest


def main() -> None:
    ap = argparse.ArgumentParser(description="Recompute derived digest tables in the DuckDB mirror.")
    ap.add_argument("--db", default=str(duckdb_path()), help="DuckDB file (default: $MAR_DUCKDB or data/mirror.duckdb)")
    ap.add_argument("--show", type=int, default=0, help="print N random cards and one experiment memory")
    ap.add_argument("-v", "--verbose", action="store_true", help="per-experiment timing")
    a = ap.parse_args()
    con = duckdb.connect(a.db)
    try:
        stats = run_digest(con, verbose=a.verbose)
        print(" ".join(f"{k}={v}" for k, v in stats.items()))
        if a.show:
            for (card,) in con.execute(f"SELECT card FROM run_cards USING SAMPLE {int(a.show)} ROWS").fetchall():
                print("-" * 60 + "\n" + card)
            row = con.execute("SELECT summary FROM experiment_memory USING SAMPLE 1 ROWS").fetchone()
            if row:
                print("=" * 60 + "\n" + row[0])
    finally:
        con.close()


if __name__ == "__main__":
    main()
