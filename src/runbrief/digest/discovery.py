"""Discovery tables (schema catalog + concept index), rebuilt in one transaction after the digest."""
from __future__ import annotations

from .catalog import build_catalog
from .concepts import build_concepts


def build_discovery(con) -> dict[str, int]:
    """Recompute key_catalog and the concept_* tables. Returns row counts for the digest stats."""
    con.execute("BEGIN TRANSACTION")
    try:
        n_keys = build_catalog(con)
        c = build_concepts(con)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"catalog_keys": n_keys, "concept_docs": c["concept_docs"], "concept_terms": c["concept_vocab"]}
