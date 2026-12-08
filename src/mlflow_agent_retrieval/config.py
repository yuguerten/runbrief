"""Shared paths. See CONTRACT.md."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
LCBENCH = DATA / "lcbench"
GROUND_TRUTH = DATA / "ground_truth"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")


def duckdb_path() -> Path:
    return Path(os.environ.get("MAR_DUCKDB", DATA / "mirror.duckdb"))
