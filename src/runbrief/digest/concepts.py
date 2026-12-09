"""Concept index: a tokenised inverted index over every name and value in the mirror.

Entities ("docs") are experiment-level items, one per distinct thing an agent may search for:

    kind         key                 value            indexed text
    experiment   experiment name     -                key
    exp_tag      tag key             tag value        key and value (two docs: *_key / *_value)
    run          run name            -                key
    param_key    param key           -                key
    param_value  param key           param value      value
    metric       metric key          -                key
    tag_key      tag key             -                key
    tag_value    tag key             tag value        value
    note         -                   note text        value

Each doc carries ``n_runs`` (runs of the experiment where it occurs) and an example run. Search
(server/queries/discover.py) scores experiments with BM25F: the kinds are the fields, each with
its own weight and length normalisation. Fuzzy matching uses character trigrams of the vocabulary.

Tables (recomputed from scratch on every digest, idempotent):
    concept_docs(doc_id, experiment_id, kind, key, value, n_runs, example_run_id, n_tokens)
    concept_postings(term, doc_id, tf)
    concept_vocab(term, df, n_docs)          -- df: experiments containing the term
    concept_trigrams(trigram, term)
    concept_fieldlen(experiment_id, kind, len)  -- tokens per field per experiment (BM25F length)

Tokenisation is generic: split on any non-alphanumeric character, camelCase and letter/digit
boundaries, lowercase, accents removed. The whole string (when name-like) and its pieces between
strong separators are kept too, so an exact identifier like ``a_b`` also matches as one term.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

from runbrief import store

# characters that separate words; '_' and '-' are "weak" (kept inside compound pieces)
_STRONG = re.compile(r"[^\w\-]+", re.UNICODE)
_WEAK = re.compile(r"[_\-]+")
# camelCase / letter-digit boundaries inside one alphanumeric run
_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+|[^\W\d_]+", re.UNICODE)
_HEXISH = re.compile(r"^[0-9a-f]{12,}$")  # run ids, hashes: noise for concept search

MAX_VALUE_CHARS = 300    # params / tags values
MAX_NOTE_CHARS = 2000    # free-text notes and descriptions
MAX_NAME_TOKEN = 64      # whole-string tokens longer than this are not kept


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return unicodedata.normalize("NFC", "".join(c for c in s if not unicodedata.combining(c)))


def fold(s: str) -> str:
    """Accents removed, casefolded."""
    return strip_accents(s).casefold()


def _atoms(chunk: str) -> list[str]:
    """Split one separator-free chunk on camelCase and letter/digit boundaries."""
    out = []
    for p in _PARTS.findall(chunk):
        p = fold(p)
        if p:
            out.append(p)
    return out


def tokenize(text, keep_whole: bool = True) -> list[str]:
    """Generic tokens of a name or a value (with repeats, in order).

    ``lossType/count_dice-v2`` -> loss, type, count, dice, v, 2 + compound pieces
    ``losstype``, ``count_dice-v2`` + the whole string ``losstype/count_dice-v2``."""
    if text is None:
        return []
    s = strip_accents(unicodedata.normalize("NFKC", str(text)))
    toks: list[str] = []
    pieces = [p for p in _STRONG.split(s) if p]
    for piece in pieces:
        atoms: list[str] = []
        glued: list[str] = []  # multi-atom forms kept whole: one per distinct string
        for w in (w for w in _WEAK.split(piece) if w):
            wa = _atoms(w)
            atoms += wa
            if len(wa) > 1:  # camelCase / letter-digit word: ResNet50 -> resnet50, resnet
                glued.append(fold(w))
                alpha = re.match(r"[^\W\d_]+", fold(w))
                if alpha:
                    glued.append(alpha[0])
        if len(atoms) > 1:  # a compound piece also counts as one term: count_dice
            glued.append(fold(piece).strip("_-"))
        toks += atoms
        toks += [g for g in dict.fromkeys(glued) if g and g not in atoms and len(g) <= MAX_NAME_TOKEN]
    whole = fold(s).strip()
    if (keep_whole and len(pieces) > 1 and whole and not any(c.isspace() for c in whole)
            and len(whole) <= MAX_NAME_TOKEN):
        toks.append(whole)
    return [t for t in toks if not _HEXISH.match(t)]


def query_tokens(text) -> tuple[list[str], list[str]]:
    """(required atomic terms, bonus compound terms) of a search query, deduplicated in order."""
    s = strip_accents(unicodedata.normalize("NFKC", str(text or "")))
    atoms: list[str] = []
    for piece in (p for p in _STRONG.split(s) if p):
        for w in (w for w in _WEAK.split(piece) if w):
            atoms += _atoms(w)
    atoms = list(dict.fromkeys(a for a in atoms if not _HEXISH.match(a)))
    extra = [t for t in dict.fromkeys(tokenize(s)) if t not in atoms]
    return atoms, extra


def trigrams(term: str) -> set[str]:
    """Padded character trigrams (``"  d", " di", "dic", "ice", "ce "``)."""
    t = f"  {term} "
    return {t[i:i + 3] for i in range(len(t) - 2)}


def _is_number(v: str) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


DOC_COLUMNS = ["doc_id", "experiment_id", "kind", "key", "value", "n_runs", "example_run_id", "n_tokens"]
DDL = {
    "concept_docs": "doc_id INTEGER PRIMARY KEY, experiment_id VARCHAR, kind VARCHAR, key VARCHAR, value VARCHAR, "
                    "n_runs INTEGER, example_run_id VARCHAR, n_tokens INTEGER",
    "concept_postings": "term VARCHAR, doc_id INTEGER, tf INTEGER",
    "concept_vocab": "term VARCHAR PRIMARY KEY, df INTEGER, n_docs INTEGER",
    "concept_trigrams": "trigram VARCHAR, term VARCHAR",
    "concept_fieldlen": "experiment_id VARCHAR, kind VARCHAR, len INTEGER",
}


def _entities(con) -> pd.DataFrame:
    """(experiment_id, kind, key, value, n_runs, example_run_id) for everything worth indexing."""
    have = store.tables(con)
    q = []
    if "experiments" in have:
        q.append("SELECT experiment_id, 'experiment' AS kind, name AS key, NULL AS value, "
                 "(SELECT count(*) FROM runs r WHERE r.experiment_id = e.experiment_id) AS n_runs, "
                 "NULL AS example_run_id FROM experiments e")
    else:
        q.append("SELECT experiment_id, 'experiment', any_value(experiment_name), NULL, count(*), NULL "
                 "FROM runs GROUP BY experiment_id")
    if "experiment_tags" in have:
        for kind, sel in (("exp_tag_key", "NULL"), ("exp_tag_value", "value")):
            q.append(f"SELECT experiment_id, '{kind}', key, {sel}, 0, NULL FROM experiment_tags "
                     f"WHERE value IS NOT NULL AND value <> '' GROUP BY ALL")
    q.append("SELECT experiment_id, 'run', run_name, NULL, count(*), min(run_id) FROM runs "
             "WHERE run_name IS NOT NULL AND run_name <> '' GROUP BY ALL")
    q.append("SELECT experiment_id, 'note', NULL, note, count(*), min(run_id) FROM runs "
             "WHERE note IS NOT NULL AND trim(note) <> '' GROUP BY ALL")
    for table, kind in (("params", "param"), ("tags", "tag")):
        if table not in have:
            continue
        # MLflow mirrors the run name and the note into reserved tags: indexed once, from runs
        skip = ("AND t.key NOT IN ('mlflow.runName', 'mlflow.note.content')" if table == "tags" else "")
        q.append(f"SELECT r.experiment_id, '{kind}_key', t.key, NULL, count(DISTINCT t.run_id), min(t.run_id) "
                 f"FROM {table} t JOIN runs r USING (run_id) WHERE true {skip} GROUP BY ALL")
        q.append(f"SELECT r.experiment_id, '{kind}_value', t.key, t.value, count(DISTINCT t.run_id), "
                 f"min(t.run_id) FROM {table} t JOIN runs r USING (run_id) "
                 f"WHERE t.value IS NOT NULL AND regexp_matches(t.value, '\\pL') {skip} GROUP BY ALL")
    if "metrics_latest" in have:
        q.append("SELECT r.experiment_id, 'metric', m.key, NULL, count(DISTINCT m.run_id), min(m.run_id) "
                 "FROM metrics_latest m JOIN runs r USING (run_id) GROUP BY ALL")
    sql = " UNION ALL ".join(f"({x})" for x in q)
    df = con.execute(sql).df()
    df.columns = ["experiment_id", "kind", "key", "value", "n_runs", "example_run_id"]
    return df


def build_index(con) -> dict[str, pd.DataFrame]:
    """The concept tables as DataFrames (no writes)."""
    ent = _entities(con)
    docs, post = [], []
    term_docs: dict[str, set] = {}
    term_exps: dict[str, set] = {}
    fieldlen: dict[tuple, int] = {}
    for i, (eid, kind, key, value, n, ex) in enumerate(ent.itertuples(index=False)):
        eid = str(eid)
        if kind in ("experiment", "run", "param_key", "tag_key", "metric", "exp_tag_key"):
            text = key
        else:
            limit = MAX_NOTE_CHARS if kind in ("note", "exp_tag_value") else MAX_VALUE_CHARS
            text = str(value)[:limit] if value is not None else None
            if text and kind.endswith("_value") and _is_number(text):
                text = None  # plain numbers: not concepts (the catalog keeps their ranges)
        toks = tokenize(text, keep_whole=kind != "note") if text else []
        if not toks:
            continue
        counts: dict[str, int] = {}
        for t in toks:
            counts[t] = counts.get(t, 0) + 1
        docs.append((i, eid, kind, None if key is None else str(key), None if value is None else str(value),
                     int(n or 0), ex, len(toks)))
        fieldlen[(eid, kind)] = fieldlen.get((eid, kind), 0) + len(toks)
        for t, c in counts.items():
            post.append((t, i, c))
            term_docs.setdefault(t, set()).add(i)
            term_exps.setdefault(t, set()).add(eid)
    vocab = [(t, len(term_exps[t]), len(d)) for t, d in term_docs.items()]
    tri = [(g, t) for t in term_docs if len(t) >= 3 and any(c.isalpha() for c in t) for g in trigrams(t)]
    return {
        "concept_docs": pd.DataFrame(docs, columns=DOC_COLUMNS),
        "concept_postings": pd.DataFrame(post, columns=["term", "doc_id", "tf"]),
        "concept_vocab": pd.DataFrame(vocab, columns=["term", "df", "n_docs"]),
        "concept_trigrams": pd.DataFrame(tri, columns=["trigram", "term"]),
        "concept_fieldlen": pd.DataFrame([(e, k, n) for (e, k), n in fieldlen.items()],
                                         columns=["experiment_id", "kind", "len"]),
    }


def build_concepts(con) -> dict[str, int]:
    """(Re)create the concept tables. Returns row counts."""
    frames = build_index(con)
    stats = {}
    for name, df in frames.items():
        con.execute(f"DROP TABLE IF EXISTS {name}")
        con.execute(f"CREATE TABLE {name} ({DDL[name]})")
        if len(df):
            con.register("_concept_tmp", df)
            cols = ", ".join(df.columns)
            con.execute(f"INSERT INTO {name} ({cols}) SELECT {cols} FROM _concept_tmp")
            con.unregister("_concept_tmp")
        stats[name] = len(df)
    return stats
