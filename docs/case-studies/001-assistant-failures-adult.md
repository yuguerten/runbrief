# Case study 001: "Which runs failed in lcbench/adult and why?"

Date: 2026-12-07. Data: 150 runs, 16 failed/killed/stalled per ground truth
(4 crash, 4 oom, 4 time_limit, 3 stalled, 1 nan_divergence).

## MLflow Assistant (MLflow 3.18 UI, provider: Claude Code)
![screenshot](001-assistant-failures-adult.png)

- 13 tool calls over 3 rounds (2 rounds errored); UI token counter: 421.2K
- Found 1 of 16 failures (cfg-1445, OSError disk full), then asked the user for help
- Root causes it reported: the MLflow CLI has no status filter, `mlflow runs list` does not show
  status, and the Assistant's `Bash(mlflow:*)` sandbox blocks loops, Python and curl, so
  checking all runs needs ~150 sequential `mlflow runs describe` calls.
![screenshot, continued](001-assistant-failures-adult-2.png)
- Denied commands it listed: `python -c` (SDK search_runs), `curl` to the REST API, `uv run ...`, a shell
  `for` loop over `mlflow runs describe`. Its suggested fix was adding `Bash(python:*)` to Claude Code's
  allow-list, which would grant every Claude Code session unprompted Python, not just the Assistant.
  The Assistant's own "full access" setting is the scoped alternative; benchmarked as a separate arm.
- Caveat: one run, one question; the token counter likely includes cached context re-sent each round.

## mlflow-agent-retrieval: `failures("lcbench/adult")`, 1 call, 207 tokens (cl100k_base)
```
failures in lcbench/adult: 16 of 150 runs
crash x4: r5 r47 r63 r579
  e.g. "OSError: [Errno 28] No space left on device:..."
oom x4: r7 r66 r89 r390
  shared: max_units ≥ 462 (4/4; 27% of all runs)
  e.g. "CUDA out of memory. Tried to allocate 2.51 GiB...."
time_limit x4: r57 r85 r116 r392
  e.g. "slurmstepd: error: *** JOB 44059 ON gpu-node..."
stalled x3: r2 r10 r81
  e.g. "RUNNING, no update for 3d14h (siblings finish in..."
nan_divergence x1: r380
  e.g. "Loss is NaN at epoch 12, stopping training."
next: run(alias), curve(alias)
```
Matches ground truth 16/16, per class (9 FAILED + 4 KILLED + 3 stalled RUNNING; "failed" here means
any non-finished run).

## How to read these numbers
- 421.2K is the Assistant UI's counter for the whole session (system prompt, tool definitions, reasoning,
  context re-sent each round, likely mostly cached). The 207 above is only our tool's output, counted with
  tiktoken cl100k_base. These are not comparable; an agent using runbrief also pays for its own prompt, tool
  schemas and reasoning. The fair end-to-end comparison is the benchmark (same agent, same question).
- "Diagnosed 1 run" = the Assistant explained cfg-1445 in detail, then stopped because its sandbox blocked
  loops/python/curl and asked for more permissions.
