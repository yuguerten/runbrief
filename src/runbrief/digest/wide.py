"""Wide run table and run-name attributes.

`run_wide` has one row per run: identity, status, duration, every param (DOUBLE when all its values parse
as numbers), the final and best value of every metric, and attributes mined from run names.
`run_attributes` keeps the name attributes in long form and `wide_columns` maps each wide column back to
the param / metric / attribute it came from.

Run-name attributes are found per experiment, from the data only:
  * names are split on separators, camelCase and letter/digit boundaries;
  * a word followed by a number (`seed3`, `lr-0.1`) whose word recurs with 2+ numbers becomes a valued
    attribute (`seed` = 3);
  * other tokens that recur (2+ runs) but are not in every run become boolean attributes;
  * tokens with exactly the same runs are merged into one attribute (`a_b`);
  * MLflow auto-generated names (`adjective-noun-123`) carry no meaning: an experiment whose names have
    that shape with diverse words, and tokens that never recur, give no attributes.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .. import store

_SEP = re.compile(r"[\s/\\_\-.:,;|+=()\[\]{}@#]+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_ALNUM = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?(?:e-?\d+)?")
_NUM = re.compile(r"^\d+(?:\.\d+)?(?:e-?\d+)?$")
_AUTO = re.compile(r"^([a-z]+)[-_]([a-z]+)[-_](\d{1,4})$")
MAX_ATTRS = 40  # per experiment, most balanced first


_KV = re.compile(r"(?<![A-Za-z0-9.])([A-Za-z]+)[-_=:]?(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![A-Za-z0-9])")


def name_tokens(name) -> tuple[list[str], list[tuple[str, str]]]:
    """(tokens, [(word, number)]) of a run name. Tokens are lowercased words (2+ letters) and
    alphanumeric pieces (c51, kde4); numbers alone are values, not tokens (`seed3` -> ('seed', '3'))."""
    if not isinstance(name, str) or not name.strip():
        return [], []
    toks = []
    for piece in _SEP.split(name):
        for sub in _CAMEL.split(piece):
            parts = _ALNUM.findall(sub)
            if len(parts) > 1 and sub.isalnum():
                toks.append(sub.lower())
            toks += [p.lower() for p in parts if not _NUM.match(p) and len(p) >= 2]
    kv = [(w.lower(), v) for w, v in _KV.findall(name)]
    return list(dict.fromkeys(toks)), list(dict.fromkeys(kv))


def auto_named(names: list[str]) -> bool:
    """MLflow default names (`brave-owl-3`) for most runs, with diverse words: no meaning in them."""
    names = [n for n in names if isinstance(n, str)]
    if not names:
        return False
    m = [_AUTO.match(n.strip().lower()) for n in names]
    hits = [x for x in m if x]
    if len(hits) < max(1, 0.6 * len(names)):
        return False
    if len(hits) < 4:
        return True
    first, second = Counter(x[1] for x in hits), Counter(x[2] for x in hits)
    # descriptive names repeat their words; generated ones rarely do
    cap = max(2, 0.3 * len(hits))
    return max(first.values()) <= cap and max(second.values()) <= cap


def name_attributes(names: dict[str, str], exp_of: dict[str, str]) -> pd.DataFrame:
    """run_id, experiment_id, attr, value (boolean attributes: value 'yes'/'no'). Per experiment."""
    rows = []
    by_exp: dict[str, list[str]] = defaultdict(list)
    for r, e in exp_of.items():
        by_exp[e].append(r)
    for e, ids in by_exp.items():
        if len(ids) < 3:
            continue
        auto = [r for r in ids if _AUTO.match(str(names.get(r) or "").strip().lower())]
        if auto_named([names.get(r) for r in ids]):
            ids_ = [r for r in ids if r not in set(auto)]
        else:
            ids_ = ids
        if len(ids_) < 3:
            continue
        parsed = {r: name_tokens(names.get(r)) for r in ids_}
        n = len(ids_)
        # valued attributes: word with 2+ distinct numbers across 2+ runs
        kv_vals: dict[str, dict[str, str]] = defaultdict(dict)
        for r, (_, kv) in parsed.items():
            for w, v in kv:
                kv_vals[w].setdefault(r, v)
        valued = {w: vals for w, vals in kv_vals.items() if len(set(vals.values())) >= 2 and len(vals) >= 2}
        kv_tokens = {f"{w}{v}" for w, vals in valued.items() for v in vals.values()}
        sets: dict[str, frozenset] = {}
        for r, (toks, _) in parsed.items():
            for t in toks:
                if t in kv_tokens:
                    continue
                sets.setdefault(t, set()).add(r)
        sets = {t: frozenset(s) for t, s in sets.items() if 2 <= len(s) < n}
        # a word that only ever precedes numbers is the valued attribute, not a boolean one
        sets = {t: s for t, s in sets.items() if t not in valued}
        merged: dict[frozenset, list[str]] = defaultdict(list)
        for t, s in sets.items():
            merged[s].append(t)
        attrs = []
        for s, toks in merged.items():
            toks = [t for t in toks if not any(t != u and t in u for u in toks)]  # td + td3 -> td3
            order = _first_pos(toks, [names.get(r) for r in s])
            attrs.append(("_".join(order), s))
        attrs.sort(key=lambda a: (-min(len(a[1]), n - len(a[1])), a[0]))
        attrs = attrs[:MAX_ATTRS]
        for a, s in attrs:
            for r in ids_:
                rows.append((r, e, a, "yes" if r in s else "no"))
        for w, vals in sorted(valued.items())[:MAX_ATTRS]:
            for r in ids_:
                rows.append((r, e, w, vals.get(r, "none")))
    return pd.DataFrame(rows, columns=["run_id", "experiment_id", "attr", "value"])


def _first_pos(toks: list[str], names: list) -> list[str]:
    """Merged tokens in the order they appear in the names."""
    ref = next((str(n).lower() for n in names if isinstance(n, str)), "")
    return sorted(toks, key=lambda t: (ref.find(t) if t in ref else 10 ** 6, t))


def attr_table(attrs: pd.DataFrame) -> pd.DataFrame:
    """run x attribute table (values as strings)."""
    if attrs.empty:
        return pd.DataFrame()
    t = attrs.pivot_table(index="run_id", columns="attr", values="value", aggfunc="first")
    t.columns.name = None
    return t


# ----------------------------------------------------------------------------------------- wide table
def _ident(s: str) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", str(s)).strip("_")
    return s or "x"


def typed_values(values: pd.Series) -> pd.Series:
    """Float series when every non-null value parses as a finite-or-inf number, else strings."""
    nn = values.dropna()
    num = pd.to_numeric(nn, errors="coerce")
    if len(nn) and num.notna().all():
        return pd.to_numeric(values, errors="coerce").astype(float)
    return values.astype(object)


def build_wide(con) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(run_wide, wide_columns, run_attributes) from the mirror (sync tables, plus digest tables when
    present). Pure read: the caller decides whether to store or register the result."""
    have = store.tables(con)
    runs = con.execute("select run_id, experiment_id, experiment_name, run_name, status, start_time, end_time "
                       "from runs").df()
    alias = dict(con.execute("select run_id, alias from run_aliases").fetchall()) if "run_aliases" in have else {}
    base = pd.DataFrame({
        "run_id": runs["run_id"],
        "alias": [alias.get(r) for r in runs["run_id"]],
        "experiment": runs["experiment_name"],
        "experiment_id": runs["experiment_id"].astype(str),
        "run_name": runs["run_name"],
        "status": runs["status"],
        "duration_s": (pd.to_datetime(runs["end_time"]) - pd.to_datetime(runs["start_time"])).dt.total_seconds(),
    }).set_index("run_id", drop=False)
    cols = [(c, "run", c) for c in base.columns]
    used = {c.lower() for c in base.columns}

    def name(prefix, key):
        c = f"{prefix}_{_ident(key)}"
        k, i = c, 2
        while k.lower() in used:
            k, i = f"{c}_{i}", i + 1
        used.add(k.lower())
        return k

    blocks = []
    p = con.execute("select run_id, key, value from params").df()
    if len(p):
        pt = p.pivot_table(index="run_id", columns="key", values="value", aggfunc="first")
        for key in sorted(pt.columns):
            c = name("param", key)
            blocks.append(typed_values(pt[key]).rename(c))
            cols.append((c, "param", key))
    if "run_features" in have:
        f = con.execute("select run_id, metric, final, best from run_features").df()
    else:
        f = con.execute("select run_id, key as metric, value as final, null::double as best "
                        "from metrics_latest").df()
    if len(f):
        f = f.drop_duplicates(["run_id", "metric"])
        fin = f.pivot(index="run_id", columns="metric", values="final")
        best = f.pivot(index="run_id", columns="metric", values="best")
        for m in sorted(fin.columns):
            c = name("final", m)
            blocks.append(fin[m].astype(float).rename(c))
            cols.append((c, "final", m))
            if best[m].notna().any():
                c = name("best", m)
                blocks.append(best[m].astype(float).rename(c))
                cols.append((c, "best", m))
    attrs = name_attributes(dict(zip(runs["run_id"], runs["run_name"])),
                            dict(zip(runs["run_id"], runs["experiment_id"].astype(str))))
    at = attr_table(attrs)
    for a in sorted(at.columns):
        c = name("attr", a)
        blocks.append(at[a].rename(c))
        cols.append((c, "attr", a))
    wide = pd.concat([base] + [b.reindex(base.index) for b in blocks], axis=1) if blocks else base
    wide = wide.reset_index(drop=True)
    for c, kind, _ in cols:
        if kind in ("param", "attr") and wide[c].dtype == object:
            wide[c] = wide[c].astype("string")
    n_set = {c: int(wide[c].notna().sum()) for c, _, _ in cols}
    colmap = pd.DataFrame([(c, kind, key, n_set[c]) for c, kind, key in cols],
                          columns=["column_name", "kind", "source_key", "n_runs"])
    return wide, colmap, attrs


def write_wide(con) -> dict:
    """Recompute run_wide, wide_columns and run_attributes in the (writable) mirror, idempotently."""
    wide, colmap, attrs = build_wide(con)
    con.execute("BEGIN TRANSACTION")
    try:
        for t, df in (("run_wide", wide), ("wide_columns", colmap), ("run_attributes", attrs)):
            con.execute(f"DROP TABLE IF EXISTS {t}")
            con.register("_wide_tmp", df)
            con.execute(f"CREATE TABLE {t} AS SELECT * FROM _wide_tmp")
            con.unregister("_wide_tmp")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"wide_columns": len(colmap), "attributes": int(attrs["attr"].nunique()) if len(attrs) else 0}


def is_number(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False

