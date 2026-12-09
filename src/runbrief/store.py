"""Data access to the DuckDB mirror: opening connections and schema lookups.

Readers (digest CLI, server) go through here instead of calling ``duckdb.connect`` themselves.
The server opens the mirror read-only, per call, and retries briefly while a writer (sync or
digest) holds the lock (CONTRACT.md "Sync semantics").
"""
from __future__ import annotations

import time
from pathlib import Path

import duckdb

from runbrief import config


class MirrorMissing(FileNotFoundError):
    """No DuckDB file at the expected path (sync has not run yet)."""


class MirrorBusy(RuntimeError):
    """A writer kept the lock for the whole retry window."""


def db_path(db=None) -> Path:
    """The mirror path: ``db`` if given, else ``config.duckdb_path()`` ($MAR_DUCKDB)."""
    return Path(db) if db else config.duckdb_path()


def connect(db=None) -> duckdb.DuckDBPyConnection:
    """Read-write connection (digest). Creates the file if it does not exist."""
    return duckdb.connect(str(db_path(db)))


def connect_read_only(db=None, *, retries: int = 10, wait: float = 0.3) -> duckdb.DuckDBPyConnection:
    """Read-only connection to an existing mirror, retrying while a writer holds the lock."""
    path = db_path(db)
    if not path.exists():
        raise MirrorMissing(str(path))
    last = None
    for _ in range(retries):
        try:
            return duckdb.connect(str(path), read_only=True)
        except duckdb.Error as e:  # writer holds the lock
            last = e
            time.sleep(wait)
    raise MirrorBusy(str(last))


def tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    """Names of the tables present in the mirror."""
    return {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}


def columns(con: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    """Column names of one table (empty if the table does not exist)."""
    return {r[0] for r in con.execute(
        "select column_name from information_schema.columns where table_name = ?", [table]).fetchall()}
