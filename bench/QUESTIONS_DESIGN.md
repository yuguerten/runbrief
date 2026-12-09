# Benchmark questions v2: realistic, balanced, independently graded

Why: the v1 generator (`bench/questions_generic.py`) asks mostly "best run by metric X" and names the metric and its
direction in the question. That favours runbrief's leaderboard tool and removes the hardest part of real questions
(working out what the user means). Real questions (W&B MCP / ARIA examples, the user's research questions) are vague,
analytical and diagnostic.

## Rules
1. **Natural phrasing.** No metric key, no direction, no "nested runs included" in the question unless a real user
   would say it. The question may name an experiment, a run, a param value or a concept word taken from the data.
2. **Independent gold.** Gold answers are computed with pandas from the public MLflow client (`search_runs`,
   `get_metric_history`, tags, params), never from runbrief's mirror or digest.
3. **Data-driven, store-agnostic.** No metric/param/run/concept names hard-coded in the generator. Choices come from the
   data (e.g. the experiment's "main metric" = the metric logged by most finished runs whose name looks like a
   validation/test score; if two candidates tie or none qualifies, the question is generated with gold = "ambiguous").
4. **Balanced categories**, fixed count per category per store (default 3), skipped with a logged reason when a store
   has no material for it.
5. **Grading is declared per category**: exact / set / numeric with tolerance / sign + range / rubric of key facts.
   Rubric facts are checked deterministically where possible (names, numbers, signs); an LLM judge is only a fallback,
   uses a different model than the one being tested, and its agreement with hand grades is reported.
6. **Held-out set**: questions written by people (the user, colleagues) live in a separate file and are run only for
   final reports.

## Categories

| # | Category | Example phrasing | Gold | Grading |
|---|---|---|---|---|
| A | Lookup, vague | "Which is the best run in {exp}?" | best finished run by the main metric (direction inferred from the data only if unambiguous) or "ambiguous" | exact name; if gold is ambiguous, correct = answer says it depends / asks which metric / names the metric it used and is right for it |
| B | Filter | "Which runs in {exp} reached {metric-ish word} above {v}?" | filter on final values | set F1 = 1 |
| C | Discovery | "What does {exp} log? Which params vary?" | metric keys, varying param keys | set recall >= 0.8, no invented keys |
| D | Concept | "Which experiments use {token}?" (token = a discriminative name/param token) | experiments where the token appears in any field | exact set |
| E | Effect / ablation | "Does {attribute} help in {exp or exp family}?" | matched pairs differing only in that attribute (params + name tokens), effect on the main metric | sign (helps / hurts / no clear effect when pairs disagree or abs < noise) |
| F | Comparison | "Compare {run a}, {run b} and {run c}" | key facts: winner on the main metric, the params that differ | rubric: winner + >= 1 differing param |
| G | Curves | "Did {run} overfit? At which epoch was it best?" | from metric history: best step of the main val metric, train/val gap trend | best step within tolerance; overfit yes/no |
| H | Failure | "Why did {run} fail / stop?" | error tag/text, NaN step, stalled (RUNNING, no updates), unreadable | rubric: cause class + key evidence |
| I | Patterns | "What patterns do you see in {exp}?" | facts: top factor by variance explained on the main metric, failure share, best config | rubric: >= 2 of 3 facts |
| J | Recommendation | "What should I try next?" | none | excluded (reported as out of scope) |

## Report
Per category and overall: accuracy with 95% CI over >= 3 repetitions, tokens, active time (provider stalls excluded),
tool calls, loops, harness/provider errors counted separately (not as wrong).
