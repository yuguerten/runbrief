# feat/analysis: wide run table, metric families, effect / analyze / query

## What

- **Wide run table** (`digest/wide.py`, tables `run_wide`, `wide_columns`, `run_attributes`): one row per run
  with identity, status, `duration_s`, every param (`param_*`, DOUBLE when all values parse), the final and
  best value of every metric (`final_*`, `best_*`) and run-name attributes (`attr_*`). `wide_columns` maps
  each column back to its param / metric / attribute.
- **Run-name attributes**: names are split on separators, camelCase and letter/digit boundaries. A word
  followed by a number (`seed3`, `lr-0.1`) whose word recurs with 2+ numbers becomes a valued attribute;
  other tokens that recur (2+ runs) but are not in every run become yes/no attributes; tokens with exactly
  the same runs are merged (`a0_l1_d4`, `td + td3 -> td3`). MLflow generated names (`adjective-noun-N`
  with diverse words) and tokens that never recur give nothing.
- **Metric families and main-metric candidates** (`digest/families.py`, table `metric_families`): family =
  name tokens minus split words and shared `prefix/` namespaces (`eval/loss`, `train/train_loss` -> `loss`);
  split from the name; aliases = same family and split, never logged by the same run (`eval/wer` vs
  `eval_wer`); direction from the existing semantics, else co-movement with a known-direction metric.
- **Metric line** in every ranking/judging tool (leaderboard, what_matters, compare, overview, effect,
  analyze): `metric: <used> (<direction>); alternatives: <a>, <b> (best differs: yes: <alt> picks <run> | no)`.
  `list_experiments` gets one footer line naming experiments whose best run changes with the metric choice.
- **`effect(attribute, experiment=None, metric=None)`**: matched comparison (`server/queries/analysis.py`
  on top of `digest/matching.py`).
- **`analyze(experiment, metric=None)`**: status + failure causes (existing failure digest), metric line,
  best run, importance, top-runs contrast, curve flags.
- **`query(sql)`**: read-only SQL over the mirror and the wide table (`server/queries/sql.py`).
- Robustness (coordinator request): inf / -inf / NaN / 1e308 params or metrics no longer crash the digest
  (it crashed on `openml_runs` with "Input X contains infinity" in `importance()`). The importance step and
  the analysis tables run under a guard that logs a warning and continues; the server computes missing
  analysis tables on the fly. Sync + digest now complete on `openml_runs`, `cleanrl` and `hf_hub_logs`.

## Why

GPT-6 Luna benchmark (4 stores): runbrief lost on effect questions (52% vs 70%), patterns (40% vs 67%)
and vague best-run (79% vs 94%). The agent had no way to compare runs that differ only in X, the summaries
had no importance analysis, and the leaderboard silently picked one metric. `query` is the escape hatch for
anything the fixed tools cannot express.

## Design and statistics choices

**Matching** (`digest/matching.py`, pure functions on a run x factor table of canonical strings; factors =
varying params + name attributes; scope = finished competing runs with a finite metric):
- *Identifiers* (ignored): text factors (or name attributes) unique to nearly every run, or mostly
  singletons with 10+ runs (output dirs, hub ids, run counters). Numeric params unique per run are sampled
  hyperparameters, never ids.
- *Replicates* (ignored for matching, used for noise): factors that split runs identically are tested as one
  (a `seed` param and a `seed3` name token). A factor whose name matches the existing seed/fold vocabulary is
  a replicate unless the data shows a consistent effect (3+ groups, F test p < 0.01). When no factor is
  named so, a factor is a replicate if it is the only difference inside 2+ otherwise identical configs and
  an F test on within-config residuals gives p >= 0.2 (its labels do not move the metric).
- *Derived* factors (ignored, always listed in the output): one-to-one recodings with boolean-like or
  equal values (`use_aug=True` <-> token `aug`); options set for exactly one value of the attribute
  (code-path params); text that contains the attribute's tokens exactly when it is present (`exp_name`
  `c51_jax`); for numeric attributes, numeric factors computed from it given a greedy basis of the others
  (`num_updates = total / batch_size`). Anything else that changes with the attribute is a **confounder**:
  it stays in the key, so the comparison falls back to nearest configs and says so.
- *Matched groups*: runs equal on every remaining factor, split by the attribute; replicates are averaged
  per side. Contrasts: no -> yes for yes/no attributes, adjacent values for numbers (plus a pooled
  "increasing X" verdict), all pairs for categories. Without exact groups: disjoint nearest config pairs
  (fewest other differences, at most 3), each listing what else differs, verdict marked "confounded".
  With exact groups, the leftover configs' nearest pairs get one "not counted" line.
- *Noise*: pooled within-config SD over replicate groups; per-delta sigma = sd * sqrt(1/n1 + 1/n2).
- *Verdict*: deltas oriented by direction. No difference -> no clear effect; noise known and no delta
  beyond 2 sigma -> no clear effect; < 75% same sign -> mixed; 1 pair -> helps/hurts "weak evidence";
  noise known and >= 75% of deltas beyond 2 sigma -> helps/hurts; else sign test (weak when n < 3 or
  p >= 0.1). Across experiments only signs are pooled (scales differ), each experiment uses its own metric.

**Importance** (`analyze`): 10+ finished runs -> random forest (150 trees, min leaf 2) and functional ANOVA
main effects from partial dependence (variance of each factor's PD over its values / grid of 12 quantiles,
divided by the variance of the forest's predictions, normalised when correlated factors push the sum over
1; the rest is "interactions/unexplained"). OOB R2 is printed and a warning shown under 0.1. PD on at most
300 rows. Factors that split runs identically are merged (`n_atoms = v_max = v_min`). Under 10 runs:
matched-pair effect per factor instead, and the output says so.
**Top runs** (PED-ANOVA idea): top 20% (min 3) vs all; Pearson divergence of each factor's distribution
(numbers in 5 quantile bins); a factor is kept only if it beats 95% of 100 random top sets of the same size;
shares are of divergence beyond the permutation median.

**Main-metric candidates**: quality metrics (not system / bookkeeping), known direction, logged by >= 50% of
the best-covered one; one per family; held-out split first (train only if nothing else); task metrics before
loss-like ones; only the most reliable direction source present (name/tag, else curve trend, else
co-movement). The primary (existing choice) is listed first and is still what the tools use by default.

**query safety**: DuckDB parser must see exactly one SELECT statement starting with SELECT / WITH / FROM /
DESCRIBE / SUMMARIZE / VALUES; then `enable_external_access=false`, extension autoload/install off and
`lock_configuration=true` on the (already read-only) connection; 10 s timer calling `interrupt()`; at most
2000 rows fetched; table cut at 700 tokens with `(+N more rows ...)`; results too wide to print return the
column groups and how to search `wide_columns`; unknown columns get suggestions. Tested: INSERT, DELETE,
DROP, UPDATE, ATTACH, COPY, PRAGMA, SET, CREATE, INSTALL, LOAD, CALL, EXPORT, CHECKPOINT, multi-statement,
`read_csv`/`read_text`/`glob`/bare file paths.

## Token sizes (public stores cleanrl, hf_hub_logs, openml_runs; cl100k_base)

| tool | calls | median | max | cap | time median / max |
|---|---|---|---|---|---|
| analyze | 10 | 314 | 395 | 450 | 0.9 s / 2.1 s |
| effect | 27 | 212 | 399 | 450 | 0.4 s / 3.2 s (cross-experiment, first call imports scipy) |
| leaderboard (with metric line) | 10 | 534 | 625 | 660 | 0.1 s |
| query | 6 | 80 | 83 | 700 | < 0.1 s |

Tool descriptions: effect 35, analyze 25, query 109 tokens. Synthetic 2500-run experiment: digest 16 s,
analyze 4.7 s, effect 2 s.

## Examples (public stores)

```
### effect('jax', 'cleanrl/CartPole-v1')  [224 tokens]
effect of 'jax' on the final metric (runs identical except for it), 1 experiment
cleanrl/CartPole-v1 (jax (name); 5 finished runs; values no, yes)
metric: eval/episodic_return (higher is better); alternatives: losses/td_loss (best differs: no)
ignored: seed (replicates); cuda, exp_name, torch_deterministic (change only with jax)
no → yes: 1 matched pair
  from                               value to                                     value Δ
  cleanrl/CartPole-v1-c51-seed1 [r4] 500   cleanrl/CartPole-v1-c51_jax-seed1 [r5] 500   0
  Δ mean 0, median 0; 0/1 better; replicate noise sd 138 (1 group)
  verdict yes vs no: no clear effect (no difference in any pair)
not counted: 1 nearest pair that also differ in total_timesteps: 1/1 better, Δ mean +97.5
```

```
### analyze('cleanrl/Breakout-v5', 'charts/avg_episodic_return')  [435 tokens]
cleanrl/Breakout-v5: 20 runs (FINISHED 20)
failures: none
metric: charts/avg_episodic_return (higher is better); alternatives: losses/loss, losses/value_loss, losses/policy_loss (best differs: yes: ...)
best: cleanrl/Breakout-v5-sebulba_ppo_envpool_impala_atari_wrapper-seed2 [r11] charts/avg_episodic_return=800; median 537; replicate noise sd 27.5 (5 groups)
importance (main-effect variance share, random-forest fANOVA, 20 runs, forest OOB R2 0.78):
  factor                                    share effect
  machado                                   0.36  best no
  impala                                    0.02  best yes
  batch_size = minibatch_size = num_updates 0.01  best high (~7680)
  async_update                              0.01  best high (~3)
  interactions/unexplained 0.57; +20 factors below
top 4 runs vs all (PED-ANOVA, share of divergence beyond chance):
  factor          share where top runs sit
  exp_name        0.50  top runs cleanba_ppo_envpool_impa 3/4 (all 15%)
  learner_devices 0.27  top runs ['gpu:1', 'gpu:2', 'gpu: 3/4 (all 30%)
  concurrency     0.23  top runs True 3/4 (all 30%)
ignored: seed (replicates)
curves: overfit 6, unstable 5, diverged 1
next: effect(factor, experiment) checks one factor with matched runs
```

```
### leaderboard('hf/summarization-t5-small', k=3)  (first two lines)
hf/summarization-t5-small: top 3 of 28 FINISHED runs by final eval/loss (lower is better)
metric: eval/loss (lower is better); alternatives: eval/rouge1, eval/rouge2 (best differs: yes: eval/rouge1, eval/rouge2 pick antonkurylo/t5-small-billsum [r81])

### query('select experiment, attr_finetuned, count(*) as n, median(final_eval_loss) as eval_loss from run_wide group by all order by 1, 2')  [160 tokens]
8 rows
experiment                         attr_finetuned n  eval_loss
hf/asr-whisper-small               no             63 0.388
hf/asr-whisper-small               yes            7  0.479
...
```

## Changes to shared files (kept minimal)

- `server/app.py`: three new tools, a few words in INSTRUCTIONS, updated caps in four docstrings.
- `server/api.py`: three functions + TOOLS entries, updated caps in docstrings.
- `server/limits.py`: caps overview 250->300, leaderboard 600->660, what_matters 200->260, compare 350->400
  (room for the metric line); new effect 450, analyze 450, query 700. CONTRACT.md "Hard caps" needs the same
  update (lead's file, not edited).
- `digest/core.py`: calls `write_analysis_tables` after the main commit; guarded importance.
- `digest/memory.py`: non-finite params and targets dropped in `importance`.
- `runbrief_dev/zoo/check.py`: the zoo plan exercises the new tools (the invariant test requires every tool).
- Tests: `tests/test_server.py` line indexes shift by one (metric line); new `tests/test_analysis.py`,
  `tests/analysis_data.py`, `tests/test_digest_nonfinite.py`.

## Limitations and open doubts

- Derived vs confounded is undecidable from data alone in general; the rules above are conservative for
  numbers (a perfectly confounded lr is a confounder) and liberal for code-path options and text names.
  Everything ignored is printed.
- Data-driven replicate detection is off when a seed-like factor is named; with a full factorial design a
  factor without effect is indistinguishable from a seed label.
- The primary metric is unchanged (existing logic) and can be poor: on cleanrl Breakout it is
  `losses/loss` rather than an episodic return. The metric line exposes the alternatives; changing the
  primary would change existing outputs, so it is left for a separate branch (suggestion: rank task metrics
  before loss-like ones, as the candidate list does).
- fANOVA here is PD-based main effects of a sklearn forest, not the exact fANOVA of Hutter et al.; with
  < ~30 runs or low OOB R2 the shares are noisy (the output warns).
- Cross-experiment effects pool signs only.
- Run identities are printed in full (`name [rN]`, existing convention); long names make effect tables wide.
- Bench mirrors digested before this branch lack the new tables; the server computes them per call
  (slower). Re-digest the bench mirrors before the next benchmark.
