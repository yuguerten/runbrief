"""Discovery tools: schema (every logged key) and find (where a word occurs across the store).

Both read digest tables (key_catalog, concept_*); on a mirror that was never digested they build
the same frames in memory from the sync tables. Output is split into pages under the token budget,
with an explicit "page p/n" footer and the exact call for the next page: nothing is cut silently.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import pandas as pd

from runbrief.digest import catalog as cat
from runbrief.digest import concepts as cpt
from runbrief.digest.cards import quote_text
from runbrief.server.context import Ctx, ToolError
from runbrief.server.format import _enc, clip_text, did_you_mean, fmt, fmt_param, n_tokens, table
from runbrief.server.limits import BUDGETS

PAGE_MARGIN = 12  # tokens kept free under the hard cap (joining lines can add a token or two)


# --------------------------------------------------------------------------- shared helpers
def _q(s) -> str:
    """A string argument as it should be retyped in a call."""
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _page_arg(page) -> int:
    try:
        p = int(page if page is not None else 1)
    except (TypeError, ValueError):
        raise ToolError(f"page must be a number like 2, got {page!r}.")
    return max(p, 1)


def paginate(head: list[str], items: list[tuple[tuple[str, ...], str]], budget: int, page: int,
             call) -> str:
    """Split items into pages under ``budget`` tokens and return page ``page``.

    items: (context headers, line). A page that starts inside a context repeats its headers with
    "(cont.)". call(p) is the exact call that returns page p (shown in the footer)."""
    budget -= PAGE_MARGIN
    base = n_tokens("\n".join(head)) + 1 + 30  # head + footer
    pages: list[list[str]] = []
    cur: list[str] = []
    used, last, seen = base, (), set()

    def heads(ctx_, last_):
        out, i = [], 0
        while i < len(ctx_) and i < len(last_) and ctx_[i] == last_[i]:
            i += 1
        for h in ctx_[i:]:
            out.append(h + (" (cont.)" if h in seen else ""))
        return out

    texts = list(dict.fromkeys([ln for _, ln in items] + [h for c, _ in items for h in c]))
    enc = _enc()
    tok = {x: len(enc.encode_ordinary(x)) for x in texts}

    def ntok(x):
        return tok[x] if x in tok else n_tokens(x)

    for ctx_, line in items:
        if ntok(line) >= budget // 2:
            line = clip_text(line, budget // 2)
        add = heads(ctx_, last)
        cost = sum(ntok(x) + 1 for x in add + [line])
        if cur and used + cost > budget:
            pages.append(cur)
            cur, used, last = [], base, ()
            add = heads(ctx_, last)
            cost = sum(ntok(x) + 1 for x in add + [line])
        cur += add + [line]
        seen.update(ctx_)
        used += cost
        last = ctx_
    if cur or not pages:
        pages.append(cur)
    n = len(pages)
    if page > n:
        raise ToolError(f"page {page} does not exist: {n} page{'s' if n > 1 else ''}. Call {call(n)} for the last.")
    lines = head + pages[page - 1]
    if n > 1:
        lines.append(f"page {page}/{n}. Next: {call(page + 1)}" if page < n else f"page {page}/{n} (last).")
    return "\n".join(lines)


def _experiments(ctx: Ctx) -> pd.DataFrame:
    """experiment_id -> display, name, n_runs, for every active experiment (empty ones too)."""
    counts = ctx.runs.groupby("experiment_id").size()
    if ctx.has("experiments"):
        e = ctx.df("select experiment_id, name, display_name as display from experiments")
    else:
        e = ctx.runs.drop_duplicates("experiment_id")[["experiment_id", "experiment_name"]]
        e = e.rename(columns={"experiment_name": "display"})
        e["name"] = e["display"]
    e["experiment_id"] = e["experiment_id"].astype(str)
    disp = ctx.runs.drop_duplicates("experiment_id").set_index("experiment_id")["experiment_name"]
    e["display"] = [disp.get(i, d) if isinstance(disp.get(i), str) else (d or n)
                    for i, d, n in zip(e["experiment_id"], e["display"], e["name"])]
    e["n_runs"] = [int(counts.get(i, 0)) for i in e["experiment_id"]]
    return e.set_index("experiment_id").sort_values("display")


def resolve_experiment(ctx: Ctx, ref) -> tuple[str, str]:
    """(experiment_id, display name) from a name, display name, id or short id; empty experiments too."""
    exps = _experiments(ctx)
    s = str(ref).strip()
    try:
        disp = ctx.experiment(s)
        ids = exps.index[exps["display"] == disp]
        if len(ids):
            return str(ids[0]), disp
    except ToolError as err:
        low = s.lower()
        hit = [i for i, r in exps.iterrows() if i == s or str(r["display"]).lower() == low]
        if not hit:
            hit = [i for i, r in exps.iterrows() if str(r["name"]).lower() == low]
        if len(hit) == 1 and exps.at[hit[0], "n_runs"] == 0:
            return str(hit[0]), str(exps.at[hit[0], "display"])
        raise err
    raise ToolError(f"Experiment '{s}' not found. Call schema() to list experiments.")


def _frame(ctx: Ctx, table: str, build) -> pd.DataFrame:
    if ctx.has(table):
        return ctx.df(f"select * from {table}")
    cache = ctx.__dict__.setdefault("_built", {})
    if table not in cache:
        cache.update(build())
    return cache[table]


def _catalog(ctx: Ctx) -> pd.DataFrame:
    df = _frame(ctx, "key_catalog", lambda: {"key_catalog": cat.catalog_df(ctx.con)})
    df["experiment_id"] = df["experiment_id"].astype(str)
    return df


# --------------------------------------------------------------------------- namespaces
_STRONG_SEP = "/.:|"
_WEAK_SEP = "_-"
MAX_GROUP = 40  # a namespace with more keys is split one level deeper when that helps


def _prefix(key: str, start: int) -> str | None:
    rest = key[start:]
    for seps in (_STRONG_SEP, _WEAK_SEP):
        idx = [rest.find(c) for c in seps if rest.find(c) > 0]
        if idx:
            return key[: start + min(idx) + 1]
    return None


def namespaces(keys: list[str], start: int = 0, parent: str = "") -> list[tuple[str, list[str]]]:
    """Group keys by their leading segment (separators / . : | first, then _ -). A segment shared
    by one key only is no namespace. Big groups split recursively. Returns [(namespace, keys)], the
    keys without a namespace first (namespace = parent)."""
    buckets: dict[str | None, list[str]] = defaultdict(list)
    for k in keys:
        buckets[_prefix(k, start)].append(k)
    loose = list(buckets.pop(None, []))
    for p in [p for p, ks in buckets.items() if len(ks) < 2]:
        loose += buckets.pop(p)
    out = [(parent, sorted(loose))] if loose else []
    for p in sorted(buckets):
        ks = buckets[p]
        if len(ks) > MAX_GROUP:
            sub = namespaces(ks, len(p), p)
            if len(sub) > 1:
                out += sub
                continue
        out.append((p, sorted(ks)))
    return out


# --------------------------------------------------------------------------- schema
def _val(v, width: int = 24) -> str:
    s = " ".join(str(v).split()) if v is not None else "-"
    s = fmt_param(s) if s and not any(c.isspace() for c in s) and _num(s) else s
    return s if len(s) <= width else s[: width - 3] + "..."


def _vals(values, width: int = 24) -> list[str]:
    """Clipped values; when clipping makes them look alike, their common start is elided."""
    out = [_val(v, width) for v in values]
    if len(set(out)) == len(out):
        return out
    raw = [" ".join(str(v).split()) for v in values]
    pre = 0
    while all(len(x) > pre for x in raw) and len({x[pre] for x in raw}) == 1:
        pre += 1
    keep = max(pre - 6, 0)
    return [("..." if keep else "") + _val(x[keep:], width) for x in raw]


def _num(s) -> bool:
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _range(lo, hi) -> str:
    if lo is None or pd.isna(lo):
        return "non-finite" if hi is None or pd.isna(hi) else fmt(hi)
    return fmt(lo) if lo == hi else f"{fmt(lo)}..{fmt(hi)}"


def _metric_line(r) -> str:
    pts = "" if r.max_points is None or pd.isna(r.max_points) else f" {int(r.max_points)}"
    return f"  {r.key} {int(r.n_runs)} {_range(r.vmin, r.vmax)}{pts}"


def _values(r, total: int) -> str:
    if r.vmin is not None and not pd.isna(r.vmin) and int(r.n_distinct) > 2:
        vals = f"{fmt(r.vmin)}..{fmt(r.vmax)}"
    elif int(r.n_distinct) == int(r.n_runs) and int(r.n_runs) > 3:  # ids, paths, names: one per run
        tops = list(r.top_values) if r.top_values is not None else []
        vals = "all different" + (f", e.g. {_val(tops[0], 40)}" if tops else "")
    else:
        tops = list(r.top_values) if r.top_values is not None else []
        vals = "|".join(_vals(tops[:3], 40))
        if int(r.n_distinct) > len(tops[:3]):
            vals += f"|+{int(r.n_distinct) - len(tops[:3])}"
    if int(r.n_runs) < total:
        vals += f" (unset in {total - int(r.n_runs)})"
    return vals


def _kv_line(r, total: int) -> str:
    if int(r.n_distinct) <= 1:
        top = list(r.top_values)[0] if r.top_values is not None and len(r.top_values) else ""
        part = f" ({int(r.n_runs)})" if int(r.n_runs) < total else ""
        return f"  {r.key} = {_val(top, 40)}{part}"
    return f"  {r.key} {int(r.n_runs)} {int(r.n_distinct)} {_values(r, total)}"


def _ns_title(ns: str, n: int) -> str:
    return f" {ns}* ({n})" if ns else ""


def _section(title: str, rows: pd.DataFrame, line) -> list[tuple[tuple[str, ...], str]]:
    items = []
    by_key = {r.key: r for r in rows.itertuples(index=False)}
    for ns, keys in namespaces(list(by_key)):
        ctx_ = (title,) + ((_ns_title(ns, len(keys)),) if ns else ())
        for k in keys:
            items.append((ctx_, line(by_key[k])))
    return items


def _index(groups: list[tuple[str, pd.DataFrame]], limit: int = 120) -> str:
    parts = []
    for label, rows in groups:
        ns = [(p or "(none)", len(ks)) for p, ks in namespaces(list(rows["key"]))]
        if len(ns) > 1:
            parts.append(f"{label}: " + ", ".join(f"{p} {n}" for p, n in ns))
    if not parts:
        return ""
    text = "namespaces: " + "; ".join(parts)
    return text if n_tokens(text) <= limit else clip_text(text, limit) + " (use prefix=...)"


def schema(ctx: Ctx, experiment=None, prefix=None, page=1) -> str:
    page = _page_arg(page)
    budget = BUDGETS["schema"]
    catalog = _catalog(ctx)
    exps = _experiments(ctx)
    pre = str(prefix).strip() if prefix is not None and str(prefix).strip() else None
    if experiment is None or not str(experiment).strip():
        return _schema_list(ctx, catalog, exps, pre, page, budget)
    eid, disp = resolve_experiment(ctx, experiment)
    total = int(exps.at[eid, "n_runs"]) if eid in exps.index else 0
    c = catalog[catalog["experiment_id"] == eid]
    if total == 0 and c.empty:
        return f"{disp}: 0 runs, nothing logged."
    if pre:
        keep = c["key"].str.lower().str.startswith(pre.lower())
        if not keep.any():
            spaces = sorted({ns for ns, _ in namespaces(list(c["key"])) if ns})
            sug = did_you_mean(pre, spaces + list(c["key"]))
            return (f"{disp}: no key starts with {_q(pre)}."
                    + (f" Did you mean: {', '.join(sug)}?" if sug else "")
                    + f" Call schema({_q(disp)}) for all keys.")
        c = c[keep]
    m = c[c["kind"] == "metric"]
    p = c[c["kind"] == "param"]
    t = c[(c["kind"] == "tag") & ~c["system"].astype(bool)]
    st = c[(c["kind"] == "tag") & c["system"].astype(bool)]
    vary_mask = p["n_distinct"] > 1
    pv, pc = p[vary_mask], p[~vary_mask]
    scope = f" keys starting {_q(pre)}" if pre else ""
    head = [f"{disp}: {total} runs{scope}. {len(m)} metrics, {len(p)} params ({len(pv)} varying, {len(pc)} constant), "
            f"{len(t)} tags" + (f" (+{len(st)} mlflow.* system tags)" if len(st) else "") + "."]
    items = []
    items += _section(f"METRICS ({len(m)}): key runs final(min..max) max_points", m, _metric_line)
    items += _section(f"VARYING PARAMS ({len(pv)}): key runs n_values values", pv, lambda r: _kv_line(r, total))
    items += _section(f"CONSTANT PARAMS ({len(pc)}): key = value (runs, if not all)", pc, lambda r: _kv_line(r, total))
    items += _section(f"TAGS ({len(t)}): key runs n_values values | key = value (runs)", t, lambda r: _kv_line(r, total))
    items += _section(f"SYSTEM TAGS ({len(st)})", st, lambda r: _kv_line(r, total))

    def call(n):
        args = [_q(disp)] + ([f"prefix={_q(pre)}"] if pre else []) + [f"page={n}"]
        return f"schema({', '.join(args)})"

    if paginate(head, items, budget, 1, call).rsplit("\n", 1)[-1].startswith("page 1/"):
        idx = _index([("metrics", m), ("params", p), ("tags", t)])
        if idx:  # first item, so it shows on page 1 only and page boundaries stay fixed
            items = [((), idx)] + items
    return paginate(head, items, budget, page, call)


def _schema_list(ctx, catalog, exps, pre, page, budget) -> str:
    if exps.empty:
        return "No experiments in the mirror yet. Run sync."
    kind = catalog["kind"]
    per = pd.DataFrame({
        "metrics": (kind == "metric"), "params": (kind == "param"),
        "varying": (kind == "param") & (catalog["n_distinct"] > 1),
        "tags": (kind == "tag") & ~catalog["system"].astype(bool),
    }).groupby(catalog["experiment_id"]).sum()
    rows = []
    for eid, e in exps.iterrows():
        if pre and not str(e["display"]).lower().startswith(pre.lower()):
            continue
        n = per.loc[eid] if eid in per.index else {"metrics": 0, "params": 0, "varying": 0, "tags": 0}
        rows.append([str(e["display"]), str(int(e["n_runs"]))] + [str(int(n[k])) for k in
                                                                 ("metrics", "params", "varying", "tags")])
    if not rows:
        return f"No experiment name starts with {_q(pre)}. Call schema() to list all."
    lines = table(["experiment", "runs", "metrics", "params", "varying", "tags"], rows)
    head = [f"{len(rows)} experiments (varying = params with several values). Next: schema(experiment)."]

    def call(n):
        args = ([f"prefix={_q(pre)}"] if pre else []) + [f"page={n}"]
        return f"schema({', '.join(args)})"

    return paginate(head, [((lines[0],), r) for r in lines[1:]], budget, page, call)


# --------------------------------------------------------------------------- find
K1, B = 1.2, 0.75
# BM25F field weights: names an experiment is about weigh most, free text least
WEIGHTS = {"experiment": 3.0, "run": 2.0, "param_key": 2.0, "param_value": 2.0, "metric": 2.0,
           "exp_tag_key": 1.0, "exp_tag_value": 1.5, "tag_key": 1.0, "tag_value": 1.5, "note": 1.0}
SYSTEM_WEIGHT = 0.3  # mlflow.* tags (source file names, users, git refs): weak evidence
FUZZY_WEIGHT = 0.6
MAX_EXPANSIONS = 6
LINES_PER_EXP = 3
MANY_EXPS = 8  # above this, one evidence line per experiment (the list matters more than the detail)


def _concepts(ctx: Ctx) -> dict[str, pd.DataFrame]:
    names = list(cpt.DDL)
    if all(ctx.has(n) for n in names):
        return {}
    cache = ctx.__dict__.setdefault("_built", {})
    if "concept_docs" not in cache:
        cache.update(cpt.build_index(ctx.con))
        for n in names:  # visible to SQL for this connection only (nothing is written)
            ctx.con.register(n, cache[n])
    return cache


def _expand(ctx: Ctx, atom: str, strict: bool) -> list[tuple[str, float]]:
    """Vocabulary terms close to atom: (term, similarity), best first, excluding atom itself.
    strict (the atom itself is indexed): only near forms (plural, typo), no partial words."""
    if len(atom) < 3 or not any(c.isalpha() for c in atom):
        return []
    q = cpt.trigrams(atom)
    need = max(1, math.ceil(0.3 * len(q)))
    rows = ctx.con.execute(
        "select term, count(*) as shared from concept_trigrams where trigram in (select unnest(?)) "
        "group by term having count(*) >= ?", [sorted(q), need]).fetchall()
    out = []
    for term, shared in rows:
        if term == atom:
            continue
        sim = shared / (len(q) + len(cpt.trigrams(term)) - shared)  # trigram Jaccard
        if term.startswith(atom):
            sim = max(sim, 0.5 + 0.4 * len(atom) / len(term))  # partial word: seg -> segmentation
        elif atom in term:
            sim = max(sim, 0.35 + 0.3 * len(atom) / len(term))  # glued words: dice -> unetdice
        if len(term) >= 3 and atom.startswith(term) and len(atom) - len(term) <= 3:
            sim = max(sim, 0.85 * len(term) / len(atom) + 0.1)  # inflection: losses -> loss
        if sim >= (0.75 if strict else 0.45):
            out.append((term, round(sim, 3)))
    out.sort(key=lambda x: (-x[1], len(x[0]), x[0]))
    return out[:MAX_EXPANSIONS]


def _where(r, total: int) -> str:
    n = int(r.n_runs or 0)
    return f"{n}/{total} runs" if total else f"{n} runs"


def find(ctx: Ctx, term, experiment=None, page=1) -> str:
    page = _page_arg(page)
    q = " ".join(str(term or "").split())
    atoms, extra = cpt.query_tokens(q)
    if not atoms:
        raise ToolError("Give a word or name to look for, e.g. find(\"dropout\").")
    _concepts(ctx)
    exps = _experiments(ctx)
    eid_scope, disp_scope = resolve_experiment(ctx, experiment) if experiment and str(experiment).strip() else (None, None)

    # term expansions: exact first, fuzzy marked
    exp_terms: dict[str, list[tuple[str, float, bool]]] = {}
    known = {t for (t,) in ctx.con.execute("select term from concept_vocab where term in (select unnest(?))",
                                            [atoms]).fetchall()}
    for a in atoms:
        exp_terms[a] = [(a, 1.0, True)] + [(t, s, False) for t, s in _expand(ctx, a, a in known)]
    if len(atoms) > 1:  # adjacent words may be one identifier: "learning rate" -> learning_rate
        extra = list(dict.fromkeys(extra + [sep.join(atoms) for sep in ("_", "-", "", ".", "/")]))
    all_terms = sorted({t for v in exp_terms.values() for t, _, _ in v} | set(extra))
    scope_sql = " and d.experiment_id = ?" if eid_scope else ""
    post = ctx.df("select p.term, p.tf, d.* from concept_postings p join concept_docs d using (doc_id) "
                  f"where p.term in (select unnest(?)){scope_sql}",
                  [all_terms] + ([eid_scope] if eid_scope else []))
    post["experiment_id"] = post["experiment_id"].astype(str)
    vocab = dict(ctx.con.execute("select term, df from concept_vocab where term in (select unnest(?))",
                                 [all_terms]).fetchall())
    flen = ctx.df("select experiment_id, kind, len from concept_fieldlen")
    flen["experiment_id"] = flen["experiment_id"].astype(str)
    avg = flen.groupby("kind")["len"].mean().to_dict()
    lens = {(e, k): n for e, k, n in flen.itertuples(index=False)}
    n_exp = max(len(exps), 1)

    def idf(t):
        df_ = vocab.get(t, 0)
        return math.log(1 + (n_exp - df_ + 0.5) / (df_ + 0.5))

    # which (atom, exactness, similarity) each term stands for
    role: dict[str, list[tuple[str, float, bool]]] = defaultdict(list)
    for a, lst in exp_terms.items():
        for t, s, ex in lst:
            role[t].append((a, s, ex))
    if post.empty:
        return _no_match(ctx, q, disp_scope)

    def weight(r):
        w = WEIGHTS.get(r.kind, 1.0)
        if r.kind.startswith("tag") and isinstance(r.key, str) and r.key.startswith("mlflow."):
            w *= SYSTEM_WEIGHT
        return w

    # per experiment, per atom: BM25F pseudo-frequency; per doc: which atoms matched and how
    tf_tilde: dict[tuple[str, str], float] = defaultdict(float)
    exact_hit: dict[tuple[str, str], bool] = defaultdict(bool)
    doc_atoms: dict[int, dict[str, tuple[bool, float, str]]] = defaultdict(dict)
    bonus: dict[str, float] = defaultdict(float)
    docs = {}
    for r in post.itertuples(index=False):
        docs[r.doc_id] = r
        e = r.experiment_id
        norm = 1 - B + B * lens.get((e, r.kind), 1) / max(avg.get(r.kind, 1), 1e-9)
        w = weight(r) * r.tf / norm
        if r.term in extra:
            bonus[e] += 0.5 * idf(r.term) * w / (K1 + w)
        for a, s, ex in role.get(r.term, []):
            tf_tilde[(e, a)] += w * (1.0 if ex else FUZZY_WEIGHT * s)
            exact_hit[(e, a)] |= ex
            prev = doc_atoms[r.doc_id].get(a)
            if prev is None or (ex and not prev[0]) or (ex == prev[0] and s > prev[1]):
                doc_atoms[r.doc_id][a] = (ex, s, r.term)
    best_idf = {a: max(idf(t) for t, _, _ in lst if t in vocab) if any(t in vocab for t, _, _ in lst) else 0.0
                for a, lst in exp_terms.items()}

    results = []
    for e in sorted({k[0] for k in tf_tilde}):
        matched = [a for a in atoms if tf_tilde.get((e, a), 0) > 0]
        if not matched:
            continue
        score = sum(best_idf[a] * tf_tilde[(e, a)] / (K1 + tf_tilde[(e, a)]) for a in matched) + bonus[e]
        if len(matched) < len(atoms):
            tier = 2
        elif all(exact_hit[(e, a)] for a in atoms):
            tier = 0
        else:
            tier = 1
        results.append((tier, -score, e, matched))
    results.sort(key=lambda x: (x[0], x[1], str(exps.at[x[2], "display"]) if x[2] in exps.index else x[2]))
    if not results:
        return _no_match(ctx, q, disp_scope)

    n_tier = [sum(1 for r in results if r[0] == i) for i in range(3)]
    fuzzy_used = sorted({f"{a}~{t}" for d in doc_atoms.values() for a, (ex, _, t) in d.items() if not ex})
    if eid_scope:
        head = [f"find {_q(q)} in {disp_scope}: " + (
            "found" if n_tier[0] else ("found fuzzily" if n_tier[1] else "only some words found")) + "."]
    else:
        tiers = [f"{n_tier[0]} exact", f"{n_tier[1]} fuzzy", f"{n_tier[2]} with only some words"]
        head = [f"find {_q(q)}: found in {len(results)} experiment{'s' if len(results) != 1 else ''} ("
                + ", ".join(t for t, n in zip(tiers, n_tier) if n) + ")."]
    if not eid_scope and len(results) > MANY_EXPS:
        head.append(f"Best match per experiment; all matches of one: find({_q(q)}, experiment=...).")
    if fuzzy_used:
        head.append("~ fuzzy match (word~indexed term): " + ", ".join(fuzzy_used[:8])
                    + (f" +{len(fuzzy_used) - 8}" if len(fuzzy_used) > 8 else ""))

    items = []
    for tier, _, e, matched in results:
        total = int(exps.at[e, "n_runs"]) if e in exps.index else 0
        disp = str(exps.at[e, "display"]) if e in exps.index else e
        mark = {0: "", 1: " ~fuzzy", 2: f" [only: {' '.join(matched)}; missing: "
                + " ".join(a for a in atoms if a not in matched) + "]"}[tier]
        lines = _evidence(ctx, [d for d in docs.values() if d.experiment_id == e], doc_atoms, atoms, total,
                          weight, idf, scoped=bool(eid_scope), cap=2 if len(results) <= MANY_EXPS else 1)
        if eid_scope:
            for hdr, rows in lines:
                items += [((hdr,), ln) for ln in rows]
            continue
        per_exp = LINES_PER_EXP if len(results) <= MANY_EXPS else 1
        shown = lines[:per_exp]
        more = len(lines) - len(shown)
        if per_exp > 1:
            hdr = f"{disp} ({total} runs){mark}"
            if more:
                shown.append(f"  +{more} more matches: find({_q(q)}, experiment={_q(disp)})")
        else:
            hdr = f"{disp} ({total} runs, {len(lines)} matching field{'s' if len(lines) > 1 else ''}){mark}"
        items += [((hdr,), ln) for ln in shown]

    def call(n):
        args = [_q(q)] + ([f"experiment={_q(disp_scope)}"] if eid_scope else []) + [f"page={n}"]
        return f"find({', '.join(args)})"

    return paginate(head, items, BUDGETS["find"], page, call)


def _no_match(ctx, q, disp) -> str:
    where = f" in {disp}" if disp else ""
    return (f"find {_q(q)}: no match{where} in names, params, tags, metric keys or notes "
            "(exact or fuzzy). Try a shorter or different word, or schema() to browse keys.")


_KIND_LABEL = {"experiment": "experiment name", "exp_tag_key": "experiment tag", "exp_tag_value": "experiment tag",
               "run": "run names", "param_key": "param", "param_value": "param", "metric": "metrics",
               "tag_key": "tag", "tag_value": "tag", "note": "note"}


def _evidence(ctx, docs, doc_atoms, atoms, total, weight, idf, scoped: bool, cap: int = 2) -> list:
    """Per (field, key) group, best first: one summary line, or (scoped) a header and one line per
    item. Fuzzy-only items are marked with ~."""
    def dscore(d):
        am = doc_atoms.get(d.doc_id, {})
        s = sum((1.0 if ex else FUZZY_WEIGHT * sim) * idf(t) for ex, sim, t in am.values())
        joint = 2.0 if len(am) == len(atoms) and len(atoms) > 1 else 1.0
        return weight(d) * s * joint

    def fz(d):
        am = doc_atoms.get(d.doc_id, {})
        return "~" if am and not all(ex for ex, _, _ in am.values()) else ""

    def hit(d):
        am = doc_atoms.get(d.doc_id, {})
        return next((t for ex, _, t in sorted(am.values(), key=lambda x: not x[0])), None)

    groups: dict[tuple, list] = defaultdict(list)
    for d in docs:
        if d.doc_id not in doc_atoms:
            continue  # matched only a bonus compound term
        k = d.kind
        if k in ("run", "metric", "note"):
            gk = (k,)
        elif k in ("param_key", "param_value"):
            gk = ("param", d.key)
        elif k in ("tag_key", "tag_value"):
            gk = ("tag", d.key)
        elif k in ("exp_tag_key", "exp_tag_value"):
            gk = ("exp_tag", d.key)
        else:
            gk = (k,)
        groups[gk].append(d)
    out = []
    for gk, ds in groups.items():
        ds.sort(key=lambda d: (bool(fz(d)), -dscore(d), -(d.n_runs or 0), str(d.value or d.key)))
        exact = not all(fz(d) for d in ds)
        body = _group_items(ctx, gk, ds, total, fz, hit) if scoped else _group_line(ctx, gk, ds, total, fz, hit, cap)
        out.append((not exact, -max(dscore(d) for d in ds), body))
    out.sort(key=lambda x: x[:2])
    return [b for _, _, b in out]


def _around(text, term: str | None, width: int) -> str:
    """text cut to ``width`` chars, centred on the first occurrence of the matched term."""
    t = " ".join(str(text).split())
    if len(t) <= width:
        return t
    pos = cpt.fold(t).find(term) if term else -1
    if pos < 0:
        return t[: width - 3] + "..."
    start = max(0, min(pos - width // 3, len(t) - width + 3))
    cut = t[start: start + width - 3 * (start > 0) - 3 * (start + width < len(t))]
    return ("..." if start else "") + cut + ("..." if start + len(cut) < len(t) else "")


def _group_items(ctx, gk, ds, total, fz, hit) -> tuple[str, list[str]]:
    """Scoped find: a header with the exhaustive count, then every matching item on its own line."""
    kind = gk[0]
    n_all = sum(int(d.n_runs or 0) for d in ds)
    who = lambda d: ctx.ident(d.example_run_id) if d.example_run_id in ctx.runs.index else ""
    if kind == "experiment":
        return "experiment name", [f"  {fz(ds[0])}{ds[0].key}"]
    if kind == "run":
        return (f"run names ({n_all}/{total} runs)",
                [f"  {fz(d)}{who(d) or _val(d.key, 60)}" + (f" x{int(d.n_runs)}" if (d.n_runs or 0) > 1 else "")
                 for d in ds])
    if kind == "metric":
        return f"metric keys ({len(ds)})", [f"  {fz(d)}{d.key} ({_where(d, total)})" for d in ds]
    if kind == "note":
        return (f"notes ({n_all}/{total} runs)",
                [f"  {fz(d)}{quote_text(_around(d.value, hit(d), 160))} ({who(d)}"
                 + (f" +{int(d.n_runs) - 1} runs" if (d.n_runs or 0) > 1 else "") + ")" for d in ds])
    label = {"param": "param", "tag": "tag", "exp_tag": "experiment tag"}[kind]
    key = str(gk[1])
    rows = []
    vals = [d for d in ds if d.kind.endswith("_value")]
    for d in ds:
        if d.kind.endswith("_key"):
            rows.append(f"  {fz(d)}(key name)" + ("" if kind == "exp_tag" else f" {_where(d, total)}"))
    for d in vals:
        v = _around(d.value, hit(d), 120 if kind == "exp_tag" else 80)
        rows.append(f"  {fz(d)}={v}" + ("" if kind == "exp_tag" else f" ({_where(d, total)}, e.g. {who(d)})"))
    n_v = sum(int(d.n_runs or 0) for d in vals)
    count = f": {len(vals)} matching values in {n_v}/{total} runs" if vals and kind != "exp_tag" else ""
    return f"{label} {key}{count}", rows


def _group_line(ctx, gk, ds, total, fz, hit, cap: int = 2) -> str:
    """One evidence line. With more items than shown, it states the exhaustive count."""
    kind = gk[0]
    n_items = len(ds)
    more = max(n_items - cap, 0)
    tail = f", +{more} more" if more else ""
    n_all = sum(int(d.n_runs or 0) for d in ds)
    ds = ds[:cap]
    if kind == "experiment":
        return f"  experiment name{fz(ds[0])}"
    if kind == "run":
        names = []
        for d in ds:
            ex = ctx.ident(d.example_run_id) if d.example_run_id in ctx.runs.index else _val(d.key, 40)
            names.append(f"{fz(d)}{ex}" + (f" x{int(d.n_runs)}" if (d.n_runs or 0) > 1 else ""))
        return f"  run names ({n_all}/{total} runs): " + ", ".join(names) + tail
    if kind == "metric":
        return (f"  metric keys ({n_items}): " + ", ".join(f"{fz(d)}{d.key} ({_where(d, total)})" for d in ds)
                + tail)
    if kind == "note":
        parts = []
        for d in ds[:1]:
            who = ctx.ident(d.example_run_id) if d.example_run_id in ctx.runs.index else ""
            extra = f" +{int(d.n_runs) - 1} runs" if (d.n_runs or 0) > 1 else ""
            parts.append(f"{fz(d)}{quote_text(_around(d.value, hit(d), 90))} ({who}{extra})")
        rest = n_items - len(parts)
        return f"  notes ({n_all}/{total} runs): " + "; ".join(parts) + (f"; +{rest} more notes" if rest else "")
    label = {"param": "param", "tag": "tag", "exp_tag": "experiment tag"}[kind]
    key = str(gk[1])
    key_doc = [d for d in ds if d.kind.endswith("_key")]
    vals = [d for d in ds if d.kind.endswith("_value")]
    bits = []
    if key_doc:
        d = key_doc[0]
        bits.append(f"{fz(d)}{key}" + (f" (key, {_where(d, total)})" if kind != "exp_tag" else " (key)"))
    n_vals = n_items - len(key_doc)
    many = vals and n_vals > len(vals) and kind != "exp_tag"
    if many:
        n_v = n_all - sum(int(d.n_runs or 0) for d in key_doc)
        bits.append(f"{key}: {n_vals} matching values in {n_v}/{total} runs, e.g.")
    for i, d in enumerate(vals):
        v = _around(d.value, hit(d), 80 if kind == "exp_tag" else 40)
        where = "" if kind == "exp_tag" else f" ({_where(d, total)})"
        bits.append(f"{fz(d)}{key if i == 0 and not key_doc and not many else ''}={v}{where}")
    if many:
        return f"  {label} " + ", ".join(bits[:-len(vals)]) + " " + ", ".join(bits[-len(vals):]) + tail
    return f"  {label} " + ", ".join(bits) + tail
