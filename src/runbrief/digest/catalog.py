"""Schema catalog: every metric, param and tag key of every experiment, with compact counts.

One row per (experiment, kind, key) in table ``key_catalog``:

    experiment_id, kind ('metric' | 'param' | 'tag'), key,
    n_runs      runs that log the key,
    n_distinct  distinct values (final values for metrics),
    vmin, vmax  numeric range (final values for metrics; params/tags only when every value is numeric),
    n_numeric   values that parse as numbers,
    max_points  longest metric history of the key (metrics only),
    top_values  most frequent values, most common first (params/tags only, at most 4, each cut to 200 chars),
    system      True for MLflow's reserved ``mlflow.*`` tags.

Pure SQL over the sync tables, so the server can run the same query on a mirror that was never
digested. Recomputed from scratch on every digest (idempotent).
"""
from __future__ import annotations

import pandas as pd

from runbrief import store

DDL = ("experiment_id VARCHAR, kind VARCHAR, key VARCHAR, n_runs INTEGER, n_distinct INTEGER, "
       "vmin DOUBLE, vmax DOUBLE, n_numeric INTEGER, max_points INTEGER, top_values VARCHAR[], system BOOLEAN")
COLUMNS = ["experiment_id", "kind", "key", "n_runs", "n_distinct", "vmin", "vmax", "n_numeric",
           "max_points", "top_values", "system"]

# MLflow stores +inf as ~1.8e308 in sqlite; such values (and NaN) never enter a range
_FINITE = "(value IS NOT NULL AND NOT isnan(value) AND abs(value) < 1e300)"


def _kv_sql(table: str, kind: str, system: str) -> str:
    """Params or tags: counts, numeric range when every value is a number, top values."""
    return f"""
    WITH kv AS (
        SELECT r.experiment_id, t.run_id, t.key, t.value
        FROM {table} t JOIN runs r USING (run_id)),
    vc AS (
        SELECT experiment_id, key, value, count(DISTINCT run_id) AS c
        FROM kv GROUP BY ALL),
    agg AS (
        SELECT experiment_id, key,
               count(DISTINCT run_id) AS n_runs,
               count(DISTINCT value) AS n_distinct,
               count(try_cast(value AS DOUBLE)) AS n_numeric,
               count(value) AS n_values,
               min(try_cast(value AS DOUBLE)) AS vmin,
               max(try_cast(value AS DOUBLE)) AS vmax
        FROM kv GROUP BY ALL),
    top AS (
        SELECT experiment_id, key,
               list(left(coalesce(value, ''), 200) ORDER BY c DESC, value)[1:4] AS top_values
        FROM vc GROUP BY ALL)
    SELECT a.experiment_id, '{kind}' AS kind, a.key, a.n_runs, a.n_distinct,
           CASE WHEN a.n_numeric = a.n_values AND a.n_values > 0 THEN a.vmin END AS vmin,
           CASE WHEN a.n_numeric = a.n_values AND a.n_values > 0 THEN a.vmax END AS vmax,
           a.n_numeric, NULL::INTEGER AS max_points, t.top_values, {system} AS system
    FROM agg a JOIN top t USING (experiment_id, key)"""


def catalog_sql(con) -> str:
    """The SELECT that produces key_catalog from the sync tables present in ``con``."""
    have = store.tables(con)
    parts = []
    if "metrics_latest" in have:
        points = ("LEFT JOIN (SELECT run_id, key, count(*) AS n FROM metric_history GROUP BY ALL) h "
                  "USING (run_id, key)") if "metric_history" in have else ""
        npts = "max(h.n)" if points else "NULL"
        parts.append(f"""
        SELECT r.experiment_id, 'metric' AS kind, m.key,
               count(DISTINCT m.run_id) AS n_runs,
               count(DISTINCT m.value) AS n_distinct,
               min(m.value) FILTER (WHERE {_FINITE.replace('value', 'm.value')}) AS vmin,
               max(m.value) FILTER (WHERE {_FINITE.replace('value', 'm.value')}) AS vmax,
               count(m.value) AS n_numeric,
               {npts}::INTEGER AS max_points,
               NULL::VARCHAR[] AS top_values, false AS system
        FROM metrics_latest m JOIN runs r USING (run_id) {points}
        GROUP BY ALL""")
    if "params" in have:
        parts.append(_kv_sql("params", "param", "false"))
    if "tags" in have:
        parts.append(_kv_sql("tags", "tag", "starts_with(a.key, 'mlflow.')"))
    if not parts:
        return f"SELECT {', '.join('NULL AS ' + c for c in COLUMNS)} WHERE false"
    return " UNION ALL ".join(f"({p})" for p in parts)


def catalog_df(con) -> pd.DataFrame:
    df = con.execute(catalog_sql(con)).df()
    return df[COLUMNS] if len(df.columns) else pd.DataFrame(columns=COLUMNS)


def build_catalog(con) -> int:
    """(Re)create key_catalog. Returns its row count."""
    con.execute("DROP TABLE IF EXISTS key_catalog")
    con.execute(f"CREATE TABLE key_catalog ({DDL})")
    con.execute(f"INSERT INTO key_catalog ({', '.join(COLUMNS)}) SELECT {', '.join(COLUMNS)} "
                f"FROM ({catalog_sql(con)})")
    return con.execute("SELECT count(*) FROM key_catalog").fetchone()[0]
