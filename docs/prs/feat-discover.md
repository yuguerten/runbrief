# feat/discover: `schema` and `find`, two discovery tools

Branch: `feat/discover`

## Why

In the questions-v2 benchmark (GPT-6 Luna, 4 stores), runbrief lost badly on two kinds of question:

- **C, discovery** ("what does experiment X log, which settings change between runs?"): 6% vs 94% for the
  MLflow MCP server. The tools only showed some metrics and the params that vary, and cut the rest without
  saying so. In one answer the agent wrote that "27 additional param names were not exposed".
- **D, concept** ("which experiments use or involve <word>?"): 19% vs 57%. Nothing could search a word across
  the store, so the agent matched experiment names only. It missed experiments where the word sits in param
  values, tags, run names, notes or metric keys.

## What changes

### Digest: two new derived tables, rebuilt on every digest

- `key_catalog` (`digest/catalog.py`): one row per (experiment, kind, key) for every metric, param and tag
  key. It stores the number of runs that log the key, the number of distinct values, the numeric range (for
  metrics, the range of final values), the longest history, the 4 most frequent values, and a `system` flag
  for MLflow's reserved `mlflow.*` tags. It is plain SQL over the sync tables, so the server can run the same
  query when the mirror was never digested.
- Concept index (`digest/concepts.py`): `concept_docs`, `concept_postings`, `concept_vocab`,
  `concept_trigrams` and `concept_fieldlen`. A doc is one distinct thing in one experiment: the experiment
  name, a run name, a param key, a param `key=value`, a metric key, a tag key, a tag `key=value`, a run note,
  an experiment tag. Each doc records how many runs it occurs in and one example run.
  - Tokenising is generic. Strings are split on any non-alphanumeric character, on camelCase and on
    letter/digit boundaries, then lowercased with accents removed. Some joined forms are kept as extra terms:
    camelCase words (`ResNet50` gives `resnet50` and `resnet`), compound pieces (`count_dice`) and short
    whole names. Hex ids of 12 or more characters are dropped. Values that are plain numbers are not indexed,
    because the catalog already holds their ranges.
  - Not indexed twice: `mlflow.runName` and `mlflow.note.content` are copies of the run name and the note,
    which the index already reads from `runs`.
- `digest/discovery.py` builds both in their own transaction at the end of `run_digest`. The change to
  `core.py` is 3 lines. Cost: 0.12 s on cleanrl (30 runs, 1M metric points), 0.64 s on a 199-run real store
  (7.9k catalog rows, 9.4k docs).

### Server: two tools (`server/queries/discover.py`)

- **`schema(experiment=None, prefix=None, page=1)`**, cap 1000 tokens per page.
  - It lists every key in sections: METRICS (runs, final min..max, longest history), VARYING PARAMS (runs,
    number of values, range or top values, "unset in N"), CONSTANT PARAMS (`key = value`, plus a run count
    when not every run sets it), TAGS, and SYSTEM TAGS (`mlflow.*`).
  - Keys are grouped by namespace: the leading segment before `/ . : |`, or else before `_ -`. A segment
    shared by only one key is not a namespace. A group of more than 40 keys is split one level deeper.
  - When there is more than one page, page 1 starts with a short namespace index.
  - Values that are unique per run (ids, paths, URLs) are shown as `all different, e.g. ...`. Long values
    that look alike after clipping lose their common start.
  - With no experiment, the tool lists every experiment with its counts of runs, metrics, params, varying
    params and tags, empty experiments included.
  - The experiment can be given as its name, display name (`name [short id]`), id or short id.
- **`find(term, experiment=None, page=1)`**, cap 700 tokens per page.
  - The first line gives the full count: `find "x": found in N experiments (a exact, b fuzzy, c with only
    some words)`.
  - Results are grouped by experiment. Each line names the field, the value and how many runs it occurs in,
    e.g. `param exp_name=ppo_continuous_action (1/5 runs)` or `run names (15/20 runs): <name> [r18], ...`.
  - When a field has more items than the line shows, the line gives the full count, e.g. `param exp_name: 7
    matching values in 15/20 runs, e.g. ...`. A last line gives the call that lists every match:
    `find("x", experiment="...")`.
  - With more than 8 matching experiments, each one gets a single line, so the list itself stays short.
  - With `experiment=...`, every matching item is listed, one per line, with an example run, over as many
    pages as needed.
- Ranking:
  - BM25F scores experiments. The doc kinds are the fields, each with its own weight (experiment name 3; run
    name, param key, param value and metric key 2; tag value 1.5; tag key and note 1; `mlflow.*` tags ×0.3)
    and its own length normalisation over the experiment's field length.
  - Every query word must match: experiments that contain all of them come first. Exact matches rank before
    fuzzy ones, and experiments that match only some words come last, labelled
    `[only: a; missing: b]`.
  - A doc that holds all the query words counts double in the evidence order. Adjacent query words are also
    looked up as one identifier (`learning rate` also tries `learning_rate`).
  - Fuzzy matching runs only on the vocabulary, so it stays cheap. It uses trigram Jaccard ≥ 0.45, partial
    words (`seg` → `segmentation`), glued words (`dice` → `unetdice`) and inflections (`losses` → `loss`).
  - When the word itself is in the vocabulary, only close forms are added (similarity ≥ 0.75), so `adafactor`
    no longer pulls in `factor`.
  - Fuzzy items carry a `~` mark, and the header lists the expansions it used (`tensorbord~tensorboard`).
- Pages: `paginate()` splits the output into pages under the budget. A page that starts inside a section or
  namespace repeats its header with "(cont.)". The footer reads `page p/n. Next: <exact call>`, or `page n/n
  (last).` on the last page. Nothing is cut without saying so. A page out of range returns an error that
  names the last page.
- Instructions and docstrings, kept short:
  - The server instructions gain 2 lines: "schema: when asked what is logged or a key name is unknown.
    find: when asked which experiments/runs involve a word or concept. Both page: follow "Next:" until the
    last page."
  - Tool descriptions: schema 70 tokens, find 50 tokens.
- Read-only: the server never writes. On a mirror that was never digested, it builds the catalog and index in
  memory and registers them on its read-only connection; nothing is written to the file (tested).

### Shared files touched (kept small for the merge with the effect/analyze/query branch)

- `server/app.py`: 2 instruction lines and 2 tool functions.
- `server/api.py`: 2 imports, 2 functions, 2 `TOOLS` entries.
- `server/limits.py`: 2 budgets.
- `digest/core.py`: 3 lines.
- `runbrief_dev/zoo/check.py`: the zoo plan must cover every tool in `TOOLS`, so it gains schema/find calls
  plus 2 bad-input calls.
- `runbrief_dev/measure.py`: 3 calls.

## Typical sizes (tiktoken cl100k_base, public stores, scratch mirrors)

| store | call | tokens | pages |
|---|---|---|---|
| hf_hub_logs | `schema()` | 137 | 1 |
| hf_hub_logs | `schema("hf/asr-whisper-small")` (40 metrics, 160 params, 14 tags) | 969 | 5 (4182 in total) |
| hf_hub_logs | `schema("hf/asr-whisper-small", prefix="eval/")` | 303 | 1 |
| hf_hub_logs | `find("wer")` | 64 | 1 |
| hf_hub_logs | `find("learning rate")` | 256 | 1 |
| hf_hub_logs | `find("tensorbord")` (typo) | 341 | 1 |
| cleanrl | `schema()` | 112 | 1 |
| cleanrl | `schema("cleanrl/CartPole-v1")` (8 metrics, 26 params, 10 tags) | 781 | 1 |
| cleanrl | `schema("cleanrl/Breakout-v5")` (28 metrics, 49 params, 10 tags) | 966 | 2 (1772 in total) |
| cleanrl | `find("ppo")` | 335 | 1 |
| cleanrl | `find("seeds")` (fuzzy) | 546 | 1 |
| openml_runs | `schema("openml/task-59-iris")` (158 params) | 926 | 4 (2910 in total) |
| openml_runs | `find("random forest")` | 75 | 1 |

Latency on a 199-run real store: about 0.1 s per call for both tools, even across 89 experiments.

Example, `find("jax")` on cleanrl:

```
find "jax": found in 3 experiments (3 exact).
cleanrl/CartPole-v1 (5 runs)
  run names (2/5 runs): cleanrl/CartPole-v1-c51_jax-seed1 [r5], cleanrl/CartPole-v1-dqn_jax-seed1 [r3]
  param exp_name=c51_jax (1/5 runs), =dqn_jax (1/5 runs)
  tag source.url=....co/cleanrl/CartPole-v1-c51_jax-seed1 (1/5 runs), =....co/cleanrl/CartPole-v1-dqn_jax-seed1 (1/5 runs)
  +1 more matches: find("jax", experiment="cleanrl/CartPole-v1")
cleanrl/HalfCheetah-v4 (5 runs)
  ...
```

Example, the start of `schema("cleanrl/Breakout-v5")`:

```
cleanrl/Breakout-v5: 20 runs. 28 metrics, 49 params (20 varying, 29 constant), 8 tags (+2 mlflow.* system tags).
namespaces: metrics: (none) 1, charts/ 5, losses/ 5, stats/ 17; params: (none) 32, actor_ 2, async_ 2, ...
METRICS (28): key runs final(min..max) max_points
  eval/episodic_return 6 425..864 10
 charts/* (5)
  charts/SPS 20 2620..35000 2000
  ...
VARYING PARAMS (20): key runs n_values values
  batch_size 20 6 1020..15400
  seed 20 5 1..11
  update_epochs 15 2 4|2 (unset in 5)
  ...
page 1/2. Next: schema("cleanrl/Breakout-v5", page=2)
```

## Tests

`uv run pytest -q`: **270 passed, 5 skipped** (baseline 245 + 25 new). `tests/test_discover.py` (25 tests) uses a synthetic store with awkward shapes: one experiment with
1,500 metric keys and 1,200 param keys whose names hold several separators, unicode and accented keys and
values, two experiments that share a name, an empty experiment, a word that appears only in a note or a tag
value, and a mirror that was never digested. The tests cover:

- the tokeniser, trigrams and namespaces;
- catalog counts, and that rebuilding gives the same tables;
- schema sections, prefix filtering, resolution by id, short name or display name, empty and duplicate
  experiments;
- pagination: every one of the 2,700 keys appears on some page, every page is under the cap, an
  out-of-range page gives an error, and headers repeat with "(cont.)";
- find: field and run counts, BM25F order, exact before fuzzy, plurals, multi-word queries (joint and
  partial), identifier queries, unicode and accents, a scoped search over 1,200 matching keys across pages,
  duplicate names, bad input;
- tools working without a digest, and the read-only guarantee.

The zoo invariants (no crash, under the cap, alias always with its name, notes quoted) now cover both tools.

## Limitations

- **No semantics.** `find("svm")` cannot find `supportVector`, and `find("french")` cannot find
  `opus-mt-en-fr`. Acronyms and synonyms would need embeddings or a learned vocabulary, which this branch
  leaves out to keep dependencies light. The fuzzy layer only covers spelling: typos, plurals and partial
  words.
- **Numbers are not searchable.** Param and tag values that are plain numbers are not indexed (`find("512")`
  finds nothing). Their ranges are shown by `schema`.
- **Long stores take many pages.** An experiment with hundreds of autologged params still needs several
  schema pages (5 pages and 4.2k tokens for 214 keys). `prefix=` and the namespace index on page 1 help, but
  an agent that wants everything has to page.
- **BM25F weights are set by hand**, not tuned (and never against the benchmark). With few experiments IDF
  is weak, so the field weights do most of the ranking.
- **Varying means "several values".** A param set in some runs with a single value is listed as constant
  with its run count (`gae = True (1)`), not as varying.
- Not part of this branch: `openml_runs` fails in the existing digest (`importance()`: "Input X contains
  infinity"). Both tools still work there through the in-memory fallback.
- `CONTRACT.md` should list the new tables (`key_catalog`, `concept_*`) and the two budgets. That file
  belongs to the lead and was not edited.
