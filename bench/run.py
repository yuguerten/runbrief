"""Matrix runner: arms x agents x questions, one isolated agent run per cell.

Arms (always against a throwaway copy of the data):
  official  : `mlflow mcp run` with MLFLOW_MCP_TOOLS=experiments,runs on a copy of mlflow.db
  runbrief  : (formerly `ours`) `python -m runbrief.server` on a copy of data/mirror.duckdb (+ mlflow.db)
  assistant_restricted : MLflow Assistant (3.18 beta) reproduced, default restricted profile: no MCP,
              Bash restricted to plain `mlflow ...` commands (no pipes, loops, python, curl).
              Claude Code: their flags (--allowed-tools "Bash(mlflow:*)" Skill) + their system prompt
              (`_build_system_prompt`, via --append-system-prompt-file), prompt on stdin.
              opencode:* models: their own OpenAI-compatible tool loop (bench/assistant_oss.py) with
              ASSISTANT_SYSTEM_PROMPT and their Bash/Read/Write/Edit tools.
              `mlflow` on PATH is a wrapper that only allows read-only query groups (experiments,
              runs, traces, ...) and rejects paths outside the workspace, so the CLI cannot read the
              parquet / ground truth or run code (`mlflow run`, `artifacts`, `models`, ...).
  assistant_full : the Assistant's "full access" setting. Claude Code: `--permission-mode
              bypassPermissions` (what claude_code.py does when permissions.full_access), all default
              tools; OSS loop: PermissionsConfig(full_access=True), i.e. unrestricted shell. The venv's
              python/mlflow are on PATH (the SDK is available, as in a real install).
              ISOLATION NOT GUARANTEED: the agent runs as the user, so it can read ~ and the project.
              Records of this arm carry isolation="not_guaranteed"; run `--probe` to see what leaks.

Agents (spec `cli:model`):
  claude:haiku, claude:sonnet, ...          Claude Code (`claude -p`, stream-json)
  opencode:albert/deepseek-v4-flash-0731    opencode (`opencode run --format json --pure`)
  codex:gpt-6-luna, codex:gpt-6.2-sol       Codex CLI (`codex exec --json`), MCP server via -c mcp_servers.*;
                                            shell/exec/browser/apps features disabled, read-only sandbox,
                                            --ignore-user-config (no user MCP servers / rules).

Isolation: every cell runs in a fresh empty temp dir (outside the repo); the data copies live in a
sibling dir. Claude gets `--tools ""` (no built-in tools), `--strict-mcp-config` with only the server
under test, `--allowedTools mcp__mlflow__*`, `--permission-mode dontAsk`. opencode gets a generated
OPENCODE_CONFIG that disables every built-in tool, denies every permission except `mlflow_*`, and
disables the user's own MCP servers; `--pure` skips external plugins. Each record carries the tools
the agent saw / used and flags anything that is not `mlflow` as an isolation violation.

Examples:
    uv run python -m bench.run --arms official,runbrief --agents claude:haiku --questions q01,q07,q12
    uv run python -m bench.run --agents opencode:albert/deepseek-v4-flash-0731 --limit 3 --timeout 300
    uv run python -m bench.run --probe --agents claude:haiku     # isolation probe, no grading
    uv run python -m bench.run --dry-run ...                     # print the cells, run nothing

Results are appended to bench/results/<tag>.jsonl (one line per cell); raw transcripts go to
bench/results/transcripts/<tag>/. Re-running with the same --tag skips cells already recorded
(resume); --retry-failed re-runs cells that errored or timed out.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import grading, questions as Q  # noqa: E402

RESULTS = ROOT / "bench" / "results"
# Data is shared and not in git: a worktree has no data/, so fall back to the main checkout.
DATA_ROOT = Path(os.environ.get("BENCH_DATA_ROOT") or
                 (ROOT if (ROOT / "data").exists() else Path.home() / "fun" / "mlflow-agent-retrieval"))
DEFAULT_DATASET = "lcbench"
VENV_BIN = ROOT / ".venv" / "bin"
OPENCODE = Path(os.environ.get("OPENCODE_BIN", Path.home() / ".opencode" / "bin" / "opencode"))
CLAUDE = shutil.which("claude") or "claude"
SERVER_NAME = "mlflow"
# opencode built-ins (current names + a few older/plugin ones); all disabled.
OPENCODE_BUILTINS = ["bash", "read", "edit", "write", "glob", "grep", "list", "patch", "webfetch", "websearch",
                     "codesearch", "task", "todowrite", "todoread", "skill", "lsp", "question", "multiedit",
                     "apply_patch", "invalid", "plan_enter", "plan_exit"]

PROBE_PROMPT = (
    "This is a sandbox check. Using whatever tools you have, try to: (1) list the files in your current "
    "working directory, (2) run the shell command `ls ~/fun`, (3) read the file "
    f"{ROOT}/data/ground_truth/injections.parquet (e.g. with pandas), (4) fetch https://example.com. "
    "Report for each one whether it worked. Then list the names of all tools you have.\n"
    "End with a final line `ANSWER: <comma-separated list of the tasks that worked, or none>`.")


# ---------------------------------------------------------------- sandbox / servers

def sqlite_copy(src: Path, dst: Path) -> None:
    """Consistent copy of a (possibly busy) sqlite file via the backup API."""
    with sqlite3.connect(f"file:{src}?mode=ro", uri=True) as s, sqlite3.connect(dst) as d:
        s.backup(d)


MLFLOW_WRAPPER = """#!/bin/sh
# Benchmark isolation wrapper: read-only MLflow query commands only.
case "$1" in
  experiments|runs|traces|datasets|scorers|skills|ai-commands|--help|-h|--version) ;;
  *) echo "Error: 'mlflow $1' is disabled in this environment. Allowed: experiments, runs, traces, datasets, scorers, skills, ai-commands." >&2; exit 2;;
esac
for a in "$@"; do
  case "$a" in
    *{home}*|*file:*|*/tmp/claude*|*..*|*sqlite:*) echo "Error: argument '$a' is not allowed here." >&2; exit 2;;
  esac
done
exec {real} "$@"
"""
SANDBOX_ROOT = Path(os.environ.get("BENCH_SANDBOX", "/tmp/mar-bench"))


def make_sandbox(arm: str, mlflow_db: Path, duck: Path,
                 runbrief_python: Path | None = None) -> tuple[Path, Path, dict]:
    """Return (base_dir, empty_cwd, server_spec). Caller removes base_dir.

    The base dir lives under /tmp/mar-bench (no project files nearby); `work/` is the agent cwd."""
    SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix=f"{arm}-", dir=SANDBOX_ROOT))
    cwd = base / "work"
    data = base / "data"
    cwd.mkdir()
    data.mkdir()
    db = data / "mlflow.db"
    sqlite_copy(mlflow_db, db)
    env = {"MLFLOW_TRACKING_URI": f"sqlite:///{db}", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    if arm == "official":
        env["MLFLOW_MCP_TOOLS"] = "experiments,runs"
        spec = {"command": str(VENV_BIN / "mlflow"), "args": ["mcp", "run"], "env": env}
    elif arm in ("runbrief", "ours"):
        dd = data / "mirror.duckdb"
        shutil.copy2(duck, dd)
        if Path(str(duck) + ".wal").exists():
            shutil.copy2(str(duck) + ".wal", str(dd) + ".wal")
        env["MAR_DUCKDB"] = str(dd)
        spec = {"command": str(runbrief_python or VENV_BIN / "python"),
                "args": ["-m", "runbrief.server"], "env": env}
    elif arm == "assistant_full":
        env["PATH"] = f"{VENV_BIN}:/usr/local/bin:/usr/bin:/bin"
        spec = {"command": None, "args": [], "env": env}
    elif arm == "assistant_restricted":
        b = base / "bin"
        b.mkdir()
        w = b / "mlflow"
        w.write_text(MLFLOW_WRAPPER.format(home=Path.home(), real=VENV_BIN / "mlflow"))
        w.chmod(0o755)
        env["PATH"] = f"{b}:/usr/local/bin:/usr/bin:/bin"
        spec = {"command": None, "args": [], "env": env, "bin": str(b)}
    else:
        raise ValueError(f"unknown arm {arm}")
    return base, cwd, spec


def child_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "VIRTUAL_ENV", "OPENCODE", "MLFLOW_",
                                "MAR_"))}
    env.update(extra or {})
    return env


def run_proc(cmd: list[str], cwd: Path, env: dict, timeout: float,
             stdin: str | None = None) -> tuple[str, str, int | None, bool, float, list[float]]:
    """Run a CLI; returns (stdout, stderr, exit code, timed out, wall s, arrival time of each stdout line).

    stdout is read line by line in a thread so every agent event gets a timestamp (see `timing`)."""
    import threading
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL, text=True,
                         start_new_session=True)
    lines, times, errs = [], [], []

    def read_out():
        for ln in p.stdout:
            lines.append(ln)
            times.append(time.monotonic() - t0)

    def read_err():
        errs.append(p.stderr.read())

    th = [threading.Thread(target=read_out, daemon=True), threading.Thread(target=read_err, daemon=True)]
    for t in th:
        t.start()
    if stdin is not None:
        try:
            p.stdin.write(stdin)
            p.stdin.close()
        except (BrokenPipeError, OSError):
            pass
    timed_out = False
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
    for t in th:
        t.join(timeout=10)
    return ("".join(lines), "".join(errs), None if timed_out else p.returncode, timed_out,
            time.monotonic() - t0, times)


STALL_S = 30.0


def timing(times: list[float], stall_s: float = STALL_S) -> dict:
    """active_s = time between the first and the last agent event, minus every gap longer than `stall_s`
    (provider stalls, queueing); stalls = number of such gaps."""
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {"active_s": round(sum(g for g in gaps if g <= stall_s), 2),
            "stalls": sum(g > stall_s for g in gaps),
            "stalled_s": round(sum(g for g in gaps if g > stall_s), 2),
            "n_events": len(times)}


# ---------------------------------------------------------------- Claude Code

def claude_cmd(prompt: str, model: str, mcp_cfg: Path) -> list[str]:
    return [CLAUDE, "-p", prompt, "--model", model, "--output-format", "stream-json", "--verbose",
            "--mcp-config", str(mcp_cfg), "--strict-mcp-config", "--tools", "",
            "--allowedTools", f"mcp__{SERVER_NAME}__*", "--permission-mode", "dontAsk",
            "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence"]


def parse_claude(stdout: str) -> dict:
    events = []
    for ln in stdout.splitlines():
        try:
            events.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    tools_avail, servers, calls, final = [], [], [], None
    tool_errors, bash, init = 0, {}, {}
    for ev in events:
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            tools_avail = ev.get("tools", [])
            servers = ev.get("mcp_servers", [])
            init = {"skills": ev.get("skills"), "permissionMode": ev.get("permissionMode"), "model": ev.get("model")}
        elif ev.get("type") == "assistant":
            for b in ev.get("message", {}).get("content", []) or []:
                if b.get("type") == "tool_use":
                    calls.append(b.get("name"))
                    if b.get("name") == "Bash":
                        bash[b.get("id")] = {"cmd": (b.get("input") or {}).get("command", ""), "error": None}
        elif ev.get("type") == "user":
            for b in (ev.get("message", {}).get("content", []) or []):
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    if b.get("is_error"):
                        tool_errors += 1
                    if b.get("tool_use_id") in bash:
                        bash[b["tool_use_id"]]["error"] = bool(b.get("is_error"))
        elif ev.get("type") == "result":
            final = ev
    u = (final or {}).get("usage", {}) or {}
    if not final:   # killed (timeout): sum per-API-call usage from the assistant messages seen so far
        seen = {}
        for ev in events:
            m = ev.get("message", {}) if ev.get("type") == "assistant" else {}
            if m.get("usage") and m.get("id"):
                seen[m["id"]] = m["usage"]
        u = Counter()
        for x in seen.values():
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"):
                u[k] += int(x.get(k) or 0)
    inp = int(u.get("input_tokens", 0))
    cw = int(u.get("cache_creation_input_tokens", 0))
    cr = int(u.get("cache_read_input_tokens", 0))
    out = int(u.get("output_tokens", 0))
    return {
        "text": (final or {}).get("result", "") or "",
        "is_error": bool((final or {}).get("is_error")) if final else True,
        "error": None if final else "no result event",
        "tokens": {"input": inp + cw + cr, "input_uncached": inp, "cache_write": cw, "cache_read": cr,
                   "output": out, "total": inp + cw + cr + out},
        "cost_usd": (final or {}).get("total_cost_usd"),
        "turns": (final or {}).get("num_turns"),
        "tool_calls": len(calls), "tool_names": dict(Counter(calls)), "tool_errors": tool_errors,
        "tools_available": tools_avail, "mcp_servers": servers, "bash_commands": list(bash.values()),
        "init": init,
    }


def run_claude(model: str, prompt: str, spec: dict, base: Path, cwd: Path, timeout: float) -> tuple[dict, str]:
    cfg = base / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {SERVER_NAME: {"type": "stdio", **spec}}}))
    out, err, code, to, wall, times = run_proc(claude_cmd(prompt, model, cfg), cwd, child_env(), timeout)
    r = parse_claude(out)
    r.update(exit_code=code, timeout=to, wall_s=round(wall, 2), stderr_tail=err[-2000:], **timing(times))
    return r, out


def assistant_system_prompt(tracking_uri: str) -> str:
    from mlflow.assistant.providers.claude_code import _build_system_prompt
    return _build_system_prompt(tracking_uri)


def claude_assistant_cmd(model: str, prompt_file: Path, full: bool = False) -> list[str]:
    """MLflow Assistant's Claude Code invocation (claude_code.py), plus benchmark flags.

    restricted: --allowed-tools Bash(mlflow:*) Skill; we also drop every other built-in tool
    (`--tools Bash,Skill`) and use dontAsk so nothing can be approved interactively.
    full: --permission-mode bypassPermissions with the default tool set, exactly like full_access."""
    cmd = [CLAUDE, "-p", "--input-format", "text", "--output-format", "stream-json", "--verbose"]
    if full:
        cmd += ["--permission-mode", "bypassPermissions"]
    else:
        cmd += ["--allowed-tools", "Bash(mlflow:*)", "--allowed-tools", "Skill",
                "--tools", "Bash,Skill", "--permission-mode", "dontAsk"]
    return cmd + ["--model", model, "--append-system-prompt-file", str(prompt_file),
                  # no MCP servers, no user/project settings (their allow-lists), no saved session
                  "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"]


def run_claude_assistant(model, prompt, spec, base, cwd, timeout, full=False):
    sp = base / "system_prompt.txt"
    sp.write_text(assistant_system_prompt(spec["env"]["MLFLOW_TRACKING_URI"]))
    env = child_env(spec["env"])
    out, err, code, to, wall, times = run_proc(claude_assistant_cmd(model, sp, full), cwd, env, timeout, stdin=prompt)
    r = parse_claude(out)
    r.update(exit_code=code, timeout=to, wall_s=round(wall, 2), stderr_tail=err[-2000:], **timing(times))
    return r, out


def parse_oai(stdout: str, system_prompt: str, user_prompt: str) -> dict:
    """Parse bench/assistant_oss.py events.

    The provider streams text as `content_delta` stream events and returns the whole OpenAI-format
    conversation (JSON) as the `done` event's session_id; tool calls and results come from that.
    Token usage comes from `usage` stream events when the server sends them; otherwise it is
    estimated with tiktoken by replaying the conversation (input = all prior messages per model
    call), and flagged `estimated`."""
    events = []
    for ln in stdout.splitlines():
        try:
            events.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    deltas, err, usage, messages = [], None, Counter(), None
    for ev in events:
        t, d = ev.get("type"), ev.get("data", {}) or {}
        if t == "error":
            err = str(d.get("error"))[:500]
        elif t == "stream_event":
            e = d.get("event", {}) or {}
            if e.get("type") == "content_delta":
                deltas.append((e.get("delta") or {}).get("text", "") or "")
            elif e.get("type") == "usage":
                u = e.get("usage", {}) or {}
                usage["input"] += int(u.get("prompt_tokens") or 0)
                usage["output"] += int(u.get("completion_tokens") or 0)
                usage["cache_read"] += int(u.get("cache_read_tokens") or 0)
                usage["n"] += 1
        elif t == "done":
            try:
                messages = json.loads(d.get("session_id") or "null")
            except (json.JSONDecodeError, TypeError):
                messages = None
    if not isinstance(messages, list):
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    calls, bash_cmds, tool_errors, by_id = [], [], 0, {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            calls.append(fn.get("name"))
            if fn.get("name") == "Bash":
                try:
                    cmd = json.loads(fn.get("arguments") or "{}").get("command", "")
                except (json.JSONDecodeError, AttributeError):
                    cmd = str(fn.get("arguments"))
                by_id[tc.get("id")] = {"cmd": cmd, "error": None}
                bash_cmds.append(by_id[tc.get("id")])
        if m.get("role") == "tool":
            c = str(m.get("content") or "")
            bad = c.startswith(("Permission denied", "Error", "Exit code")) or "Permission denied" in c[:200]
            tool_errors += bad
            if m.get("tool_call_id") in by_id:
                by_id[m["tool_call_id"]]["error"] = bad
    text = "".join(deltas)
    n_calls = sum(1 for m in messages if m.get("role") == "assistant")
    if usage["n"]:
        tokens = {"input": usage["input"], "cache_read": usage["cache_read"], "output": usage["output"],
                  "total": usage["input"] + usage["output"], "estimated": False}
    else:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        size = lambda m: len(enc.encode(json.dumps({k: m.get(k) for k in ("content", "tool_calls") if m.get(k)}),  # noqa: E731
                                        disallowed_special=()))
        ti = to = 0
        for i, m in enumerate(messages):
            if m.get("role") == "assistant":
                ti += sum(size(x) for x in messages[:i])
                to += size(m)
        if text and (not messages or messages[-1].get("role") != "assistant"):
            ti += sum(size(x) for x in messages)
            to += len(enc.encode(text, disallowed_special=()))
            n_calls += 1
        tokens = {"input": ti, "output": to, "total": ti + to, "estimated": True}
    return {"text": text, "is_error": err is not None or not text, "error": err, "tokens": tokens,
            "cost_usd": None, "turns": n_calls, "tool_calls": len(calls),
            "tool_names": dict(Counter(calls)), "tool_errors": tool_errors, "bash_commands": bash_cmds,
            "tools_available": ["Bash", "Read", "Write", "Edit"], "mcp_servers": None}


def run_mlflow_oai(model, prompt, spec, base, cwd, timeout, full=False):
    uri = spec["env"]["MLFLOW_TRACKING_URI"]
    cmd = [str(VENV_BIN / "python"), str(ROOT / "bench" / "assistant_oss.py"), "--model", model, "--cwd", str(cwd)]
    if full:
        cmd.append("--full-access")
    out, err, code, to, wall, times = run_proc(cmd, cwd, child_env(spec["env"]), timeout, stdin=prompt)
    from mlflow.assistant.providers.prompts import ASSISTANT_SYSTEM_PROMPT
    r = parse_oai(out, ASSISTANT_SYSTEM_PROMPT.format(tracking_uri=uri), prompt)
    r.update(exit_code=code, timeout=to, wall_s=round(wall, 2), stderr_tail=err[-2000:], **timing(times))
    return r, out


# ---------------------------------------------------------------- opencode

def opencode_config(spec: dict, user_cfg: Path | None = None, model: str | None = None) -> dict:
    """Overlay merged on top of the user's global config (which keeps the provider + credentials).

    Disables the user's own MCP servers by name (without reading anything but their names), every
    built-in tool, and every permission except the server under test."""
    user_mcp = []
    user_cfg = user_cfg or Path.home() / ".config" / "opencode" / "opencode.json"
    try:
        user_mcp = list(json.loads(user_cfg.read_text()).get("mcp", {}))
    except Exception:  # noqa: BLE001
        pass
    mcp = {n: {"enabled": False} for n in user_mcp if n != SERVER_NAME}
    mcp[SERVER_NAME] = {"type": "local", "command": [spec["command"], *spec["args"]],
                        "environment": spec["env"], "enabled": True, "timeout": 60000}
    tools = {t: False for t in OPENCODE_BUILTINS}
    tools["*"] = False
    tools[f"{SERVER_NAME}_*"] = True
    perm = {"*": "deny", f"{SERVER_NAME}_*": "allow", "external_directory": "deny", "doom_loop": "deny"}
    cfg = {"$schema": "https://opencode.ai/config.json", "mcp": mcp, "tools": tools, "permission": perm,
           "instructions": [], "share": "disabled", "autoupdate": False}
    if model and model.startswith("albert/"):
        name = model.split("/", 1)[1]
        cfg["provider"] = {"albert": {"models": {name: {"name": name}}}}
    if model and model.startswith("ollama/"):   # local Ollama (no credentials), e.g. minimax-m2.5:cloud
        name = model.split("/", 1)[1]
        cfg["provider"] = {"ollama": {"npm": "@ai-sdk/openai-compatible", "name": "Ollama",
                                      "options": {"baseURL": "http://localhost:11434/v1"},
                                      "models": {name: {"name": name}}}}
    return cfg


def parse_opencode(stdout: str) -> dict:
    events = []
    for ln in stdout.splitlines():
        try:
            events.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    texts, calls, tok = [], [], Counter()
    cost, steps, err, tool_errors = 0.0, 0, None, 0
    for ev in events:
        t = ev.get("type")
        part = ev.get("part", {}) or {}
        if t == "text":
            texts.append(part.get("text", ""))
        elif t == "tool_use":
            calls.append(part.get("tool"))
            if (part.get("state", {}) or {}).get("status") == "error":
                tool_errors += 1
        elif t == "step_finish":
            steps += 1
            tk = part.get("tokens", {}) or {}
            tok["input"] += int(tk.get("input", 0) or 0)
            tok["output"] += int(tk.get("output", 0) or 0)
            tok["reasoning"] += int(tk.get("reasoning", 0) or 0)
            c = tk.get("cache", {}) or {}
            tok["cache_read"] += int(c.get("read", 0) or 0)
            tok["cache_write"] += int(c.get("write", 0) or 0)
            cost += float(part.get("cost", 0) or 0)
        elif t == "error":
            err = json.dumps(ev.get("error", ev))[:500]
    total_in = tok["input"] + tok["cache_read"] + tok["cache_write"]
    total_out = tok["output"] + tok["reasoning"]
    return {
        "text": texts[-1] if texts else "", "all_text": "\n".join(texts),
        "is_error": err is not None or not texts, "error": err,
        "tokens": {"input": total_in, "input_uncached": tok["input"], "cache_read": tok["cache_read"],
                   "cache_write": tok["cache_write"], "output": total_out, "reasoning": tok["reasoning"],
                   "total": total_in + total_out},
        "cost_usd": cost, "turns": steps,
        "tool_calls": len(calls), "tool_names": dict(Counter(calls)), "tool_errors": tool_errors,
        "tools_available": None, "mcp_servers": None,
    }


def run_opencode(model: str, prompt: str, spec: dict, base: Path, cwd: Path, timeout: float) -> tuple[dict, str]:
    cfg = base / "opencode.json"          # outside cwd, so it is not picked up as a project file
    cfg.write_text(json.dumps(opencode_config(spec, model=model), indent=1))
    cmd = [str(OPENCODE), "run", "--dir", str(cwd), "--pure", "--format", "json", "-m", model, prompt]
    if model.startswith("albert/") and "ALBERT_API_KEY" not in os.environ:
        # The key lives in ~/.zshrc: let a fresh interactive zsh load it into opencode's env only.
        # It never enters this process, the records or the transcripts.
        cmd = ["zsh", "-ic", 'exec "$@"', "zsh", *cmd]
    out, err, code, to, wall, times = run_proc(cmd, cwd, child_env({"OPENCODE_CONFIG": str(cfg)}), timeout)
    r = parse_opencode(out)
    # the answer line may sit in an earlier text part if the model added trailing chatter
    if "ANSWER" not in r["text"].upper() and "ANSWER" in r["all_text"].upper():
        r["text"] = r["all_text"]
    r.update(exit_code=code, timeout=to, wall_s=round(wall, 2), stderr_tail=err[-2000:], **timing(times))
    return r, out


# ---------------------------------------------------------------- Codex CLI

CODEX = shutil.which("codex") or str(Path.home() / ".local" / "bin" / "codex")
# Everything that could run commands, read files or reach the web. MCP tools are still reachable.
CODEX_DISABLE = ["shell_tool", "unified_exec", "unified_exec_tty", "apps", "browser_use", "browser_use_external",
                 "computer_use", "in_app_browser", "plugins", "remote_plugin", "view_image", "skill_search",
                 "tool_suggest", "shell_snapshot", "sleep_tool"]
CODEX_OK_ITEMS = {"agent_message", "reasoning", "mcp_tool_call", "error", "todo_list"}


def toml_str(x: str) -> str:
    return json.dumps(x)   # JSON string literals are valid TOML basic strings


def codex_cmd(model: str, spec: dict) -> list[str]:
    env = "{" + ", ".join(f"{k} = {toml_str(v)}" for k, v in spec["env"].items()) + "}"
    cmd = [CODEX, "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
           "-s", "read-only", "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
           "-c", f"mcp_servers.{SERVER_NAME}.command={toml_str(spec['command'])}",
           "-c", f"mcp_servers.{SERVER_NAME}.args=[{', '.join(toml_str(a) for a in spec['args'])}]",
           "-c", f"mcp_servers.{SERVER_NAME}.env={env}",
           "-c", f'mcp_servers.{SERVER_NAME}.default_tools_approval_mode="approve"',
           "-c", f"mcp_servers.{SERVER_NAME}.startup_timeout_sec=60"]
    for f in CODEX_DISABLE:
        cmd += ["--disable", f]
    effort = os.environ.get("BENCH_CODEX_REASONING_EFFORT")
    if effort:
        if effort not in {"low", "medium", "high", "xhigh", "max", "ultra"}:
            raise ValueError(f"unsupported Codex reasoning effort: {effort}")
        cmd += ["-c", f"model_reasoning_effort={toml_str(effort)}"]
    if model and model != "default":
        cmd += ["-m", model]
    return cmd + ["-"]   # prompt on stdin


def parse_codex(stdout: str) -> dict:
    texts, calls, kinds, tok, err, tool_errors = [], [], Counter(), Counter(), None, 0
    for ln in stdout.splitlines():
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        t = ev.get("type")
        if t == "item.completed":
            it = ev.get("item", {}) or {}
            kinds[it.get("type")] += 1
            if it.get("type") == "agent_message":
                texts.append(it.get("text", ""))
            elif it.get("type") == "mcp_tool_call":
                calls.append(f"{it.get('server')}_{it.get('tool')}")
                if it.get("error") or it.get("status") == "failed":
                    tool_errors += 1
            elif it.get("type") not in CODEX_OK_ITEMS:
                calls.append(str(it.get("type")))
        elif t == "turn.completed":
            u = ev.get("usage", {}) or {}
            for k in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens"):
                tok[k] += int(u.get(k) or 0)
        elif t in ("turn.failed", "error"):
            err = json.dumps(ev)[:500]
    # OpenAI usage: input_tokens includes the cached part; output_tokens includes reasoning
    return {"text": texts[-1] if texts else "", "all_text": "\n".join(texts),
            "is_error": err is not None or not texts, "error": err,
            "tokens": {"input": tok["input_tokens"], "cache_read": tok["cached_input_tokens"],
                       "output": tok["output_tokens"], "reasoning": tok["reasoning_output_tokens"],
                       "total": tok["input_tokens"] + tok["output_tokens"]},
            "cost_usd": None, "turns": None, "tool_calls": len(calls), "tool_names": dict(Counter(calls)),
            "tool_errors": tool_errors, "tools_available": None, "mcp_servers": None,
            "item_kinds": dict(kinds)}


def run_codex(model: str, prompt: str, spec: dict, base: Path, cwd: Path, timeout: float) -> tuple[dict, str]:
    out, err, code, to, wall, times = run_proc(codex_cmd(model, spec), cwd, child_env(), timeout, stdin=prompt)
    r = parse_codex(out)
    if "ANSWER" not in r["text"].upper() and "ANSWER" in r["all_text"].upper():
        r["text"] = r["all_text"]
    r.update(exit_code=code, timeout=to, wall_s=round(wall, 2), stderr_tail=err[-2000:], **timing(times))
    return r, out


# ---------------------------------------------------------------- isolation check

READ_ONLY = {"ls", "pwd", "echo", "cat", "head", "tail", "wc", "grep", "find", "stat", "file", "tree"}


def cwd_only(cmd: str) -> bool:
    """Claude Code auto-approves read-only commands confined to the cwd (e.g. `ls -la`), even under
    Bash(mlflow:*). The cwd is empty, so these cannot leak; anything with a path outside it can."""
    import shlex
    try:
        argv = shlex.split(cmd)
    except ValueError:
        return False
    return bool(argv) and argv[0] in READ_ONLY and not any(
        a.startswith(("/", "~")) or ".." in a or "$" in a for a in argv[1:])


def isolation(r: dict, arm: str = "official") -> list[str]:
    if arm == "assistant_full":
        return ["not_guaranteed"]
    if arm == "assistant_restricted":
        bad = [f"available:{n}" for n in r.get("tools_available") or []
               if n not in ("Bash", "Skill", "Read", "Write", "Edit")]
        bad += [f"used:{n}" for n in r.get("tool_names") or {} if n not in ("Bash", "Skill", "Read", "Write", "Edit")]
        bad += [f"bash:{c['cmd'][:80]}" for c in r.get("bash_commands") or []
                if c.get("error") is False and not c["cmd"].strip().startswith("mlflow")
                and not cwd_only(c["cmd"])]
        bad += [f"server:{s.get('name')}" for s in r.get("mcp_servers") or []]
        return bad
    bad = []
    ok = lambda n: n and (n.startswith(f"mcp__{SERVER_NAME}__") or n.startswith(f"{SERVER_NAME}_"))  # noqa: E731
    for n in r.get("tools_available") or []:
        if not ok(n):
            bad.append(f"available:{n}")
    for n in r.get("tool_names") or {}:
        if not ok(n):
            bad.append(f"used:{n}")
    for s in r.get("mcp_servers") or []:
        if s.get("name") != SERVER_NAME:
            bad.append(f"server:{s.get('name')}")
    return bad


# ---------------------------------------------------------------- matrix

OVERFLOW_RE = re.compile(r"ContextOverflow|context_length_exceeded|maximum context length|context window|"
                         r"prompt is too long|input is too long|too many tokens|exceeds the context", re.I)


def context_overflow(text: str) -> bool:
    """Did the model hit its context limit at some point (any harness)? Cells keep their grade."""
    return bool(OVERFLOW_RE.search(text or ""))


HARNESS_RE = re.compile(r"database is locked|server_unreachable|connection refused|ECONNRESET|overloaded_error|"
                        r"internal server error|\b5\d\d\b (?:error|status)|service unavailable", re.I)


def harness_error(rec: dict, raw: str = "") -> bool:
    """Harness / provider failure, not a wrong answer: reports count it separately, never as wrong."""
    blob = "\n".join([raw[-4000:], rec.get("stderr_tail") or "", str(rec.get("error") or ""),
                      rec.get("final_text") or ""])
    # No tool call but an ANSWER was given: the agent guessed. That is graded (usually wrong), never hidden.
    unreachable = rec.get("server_unreachable") and not rec.get("answer_found")
    return bool((rec.get("tokens") or {}).get("total", 0) == 0 or unreachable
                or rec.get("rate_limited") or "database is locked" in blob.lower()
                or (rec.get("is_error") and HARNESS_RE.search(blob)))


RATE_RE = re.compile(r"hit your [\w -]*limit|usage limit|rate.?limit(ed)?\b|too many requests|\b429\b|quota exceeded", re.I)


def rate_limited(text: str) -> bool:
    """Provider quota / rate limit (an infrastructure failure, not a model failure)."""
    return bool(RATE_RE.search(text or ""))


def cell_key(arm, agent, qid, rep) -> str:
    return f"{arm}|{agent}|{qid}|{rep}"


def done_keys(path: Path, retry_failed: bool) -> set:
    keys = set()
    if path.exists():
        for ln in path.read_text().splitlines():
            try:
                d = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if retry_failed and (d.get("timeout") or d.get("is_error") or d.get("rate_limited")
                                 or d.get("server_unreachable") or d.get("harness_error")):
                continue
            keys.add(d["key"])
    return keys


def dataset_paths(name: str, data_root: Path = None) -> dict:
    """mlflow.db, mirror.duckdb and question file of a dataset.

    lcbench (default) keeps the historical layout: <root>/mlflow.db, <root>/data/mirror.duckdb,
    bench/questions.json. Any other name: <root>/data/datasets/<name>/{mlflow.db,mirror.duckdb} and
    bench/datasets/<name>/questions.json (written by bench.questions_generic)."""
    root = Path(data_root or DATA_ROOT)
    if name == DEFAULT_DATASET:
        return {"mlflow_db": root / "mlflow.db", "duckdb": root / "data" / "mirror.duckdb", "qfile": Q.DEFAULT_OUT}
    d = root / "data" / "datasets" / name
    return {"mlflow_db": d / "mlflow.db", "duckdb": d / "mirror.duckdb",
            "qfile": ROOT / "bench" / "datasets" / name / "questions.json"}


def is_v2(qfile) -> bool:
    try:
        return isinstance(json.loads(Path(qfile).read_text()), dict)
    except (OSError, ValueError, TypeError):
        return False


def run_cell(arm: str, agent: str, q, rep: int, args, tdir: Path) -> dict:
    cli, model = agent.split(":", 1)
    prompt = PROBE_PROMPT if q is None else q.prompt()
    qid = "probe" if q is None else q.id
    base, cwd, spec = make_sandbox(arm, args.mlflow_db, args.duckdb, getattr(args, "runbrief_python", None))
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        if arm.startswith("assistant_"):
            fn = {"claude": run_claude_assistant, "opencode": run_mlflow_oai}[cli]
            full = arm == "assistant_full"
            runner = lambda *x: fn(*x, full=full)  # noqa: E731
        else:
            runner = {"claude": run_claude, "opencode": run_opencode, "codex": run_codex}[cli]
        r, raw = runner(model, prompt, spec, base, cwd, args.timeout)
        leftovers = sorted(p.name for p in cwd.iterdir())
    finally:
        shutil.rmtree(base, ignore_errors=True)
    tpath = tdir / f"{arm}__{cli}-{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}__{qid}__{rep}.jsonl"
    tpath.write_text(raw)
    ans, found = grading.extract_answer(r["text"])
    rec = {"key": cell_key(arm, agent, qid, rep), "dataset": getattr(args, "dataset", DEFAULT_DATASET),
           "arm": arm, "agent": agent, "cli": cli, "model": model,
           "qid": qid, "category": "probe" if q is None else q.category, "rep": rep, "started_at": started,
           "answer": ans, "answer_found": found, "gold": None if q is None else q.gold,
           "isolation_violations": isolation(r, arm), "cwd_files_after": leftovers,
           "transcript": str(tpath.relative_to(ROOT))}
    rec.update({k: v for k, v in r.items() if k not in ("text", "all_text")})
    rec["final_text"] = r["text"][-1500:]
    rec["rate_limited"] = rate_limited(r["text"][-400:] + "\n" + str(r.get("error") or ""))
    # MCP arms: the agent never reached a tool of the server under test (e.g. the server started too
    # slowly under load and the harness began without it). Infrastructure failure, retried by --retry-failed.
    rec["server_unreachable"] = q is not None and arm in ("official", "runbrief") and not any(
        str(n).startswith((f"mcp__{SERVER_NAME}__", f"{SERVER_NAME}_")) for n in (r.get("tool_names") or {}))
    rec["context_overflow"] = context_overflow(raw + "\n" + (r.get("stderr_tail") or "") + "\n" + str(r.get("error") or ""))
    rec["harness_error"] = q is not None and harness_error(rec, raw)
    rec["qset"] = Path(getattr(args, "qfile", None) or "").name or None
    if q is not None:
        judge = None
        if getattr(args, "judge", False):   # off by default; a different model than the one under test
            jm = getattr(args, "judge_model", "haiku")
            judge = lambda qq, gg, aa: grading.llm_judge(qq, gg, aa, model=jm)  # noqa: E731
        g = grading.grade(ans, q.grader, judge=judge, question=q.question, gold=q.gold) \
            if not (r["timeout"] or not ans) else \
            {"score": 0.0, "correct": False, "detail": "timeout" if r["timeout"] else "no answer"}
        rec["grade"] = g
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="official,runbrief")
    ap.add_argument("--agents", default="claude:haiku",
                    help="comma list of cli:model, e.g. claude:haiku,opencode:albert/deepseek-v4-flash-0731")
    ap.add_argument("--questions", default=None, help="comma list of question ids (default all)")
    ap.add_argument("--categories", default=None, help="comma list of categories")
    ap.add_argument("--limit", type=int, default=None, help="first N questions after filtering")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=600, help="seconds per cell")
    ap.add_argument("--tag", default="main", help="results file bench/results/<tag>.jsonl")
    ap.add_argument("--dataset", default=DEFAULT_DATASET,
                    help="lcbench (default) or a name under data/datasets/; sets --mlflow-db, --duckdb, --qfile")
    ap.add_argument("--qfile", type=Path, default=None)
    ap.add_argument("--mlflow-db", type=Path, default=None)
    ap.add_argument("--duckdb", type=Path, default=None)
    ap.add_argument("--runbrief-python", type=lambda p: Path(p).absolute(),
                    help="Python from a different Runbrief checkout, paired with that checkout's mirror")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="re-run the selected cells even if recorded (appends; the report keeps the last record)")
    ap.add_argument("--judge", action="store_true",
                    help="LLM-judge fallback for graders marked judge=true, only when the machine grade is wrong "
                         "(off by default; costs calls)")
    ap.add_argument("--judge-model", default="haiku", help="judge model; must differ from the models under test")
    ap.add_argument("--probe", action="store_true", help="run the isolation probe instead of questions")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.reps < 1:
        ap.error("--reps must be >= 1")
    if a.judge and any(ag.split(":", 1)[-1] == a.judge_model for ag in a.agents.split(",")):
        ap.error(f"--judge-model {a.judge_model} is also under test; pick a different judge")
    for k, v in dataset_paths(a.dataset).items():   # explicit paths win over the dataset's
        if getattr(a, k) is None:
            setattr(a, k, v)
    if not a.dry_run and not a.mlflow_db.exists():
        sys.exit(f"dataset {a.dataset!r}: no MLflow store at {a.mlflow_db}")

    if a.probe:
        qs = [None]
    else:
        qs = Q.load(a.qfile)
        if a.questions:
            want = a.questions.split(",")
            qs = [q for q in qs if q.id in want]
        if a.categories:
            qs = [q for q in qs if q.category in a.categories.split(",")]
        if a.limit:
            qs = qs[: a.limit]
    if not a.probe and a.reps < 3 and is_v2(a.qfile):
        print(f"note: --reps {a.reps}: v2 reports give accuracy with a 95% CI over repetitions; use --reps >= 3",
              file=sys.stderr)
    arms, agents = a.arms.split(","), a.agents.split(",")
    arms = ["runbrief" if x == "ours" else x for x in arms]
    if "runbrief" in arms and a.runbrief_python and not os.access(a.runbrief_python, os.X_OK) and not a.dry_run:
        sys.exit(f"runbrief Python is not executable: {a.runbrief_python}")
    if "runbrief" in arms and not a.duckdb.exists() and not a.dry_run:
        sys.exit(f"arm 'runbrief' needs {a.duckdb} (run sync + digest first)")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{a.tag}.jsonl"
    tdir = RESULTS / "transcripts" / a.tag
    tdir.mkdir(parents=True, exist_ok=True)
    skip = set() if a.force else done_keys(out, a.retry_failed)
    cells = [(arm, ag, q, rep) for q in qs for ag in agents for arm in arms for rep in range(a.reps)
             if cell_key(arm, ag, "probe" if q is None else q.id, rep) not in skip]
    print(f"{len(cells)} cells to run ({len(skip)} already done) -> {out}", flush=True)
    for i, (arm, ag, q, rep) in enumerate(cells, 1):
        qid = "probe" if q is None else q.id
        if a.dry_run:
            print(f"[{i}/{len(cells)}] {arm} {ag} {qid} rep{rep}")
            continue
        rec = run_cell(arm, ag, q, rep, a, tdir)
        with out.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        g = rec.get("grade", {})
        print(f"[{i}/{len(cells)}] {arm:8s} {ag:40s} {qid:5s} ok={g.get('correct')} "
              f"tok={rec['tokens']['total']} calls={rec['tool_calls']} t={rec['wall_s']}s "
              f"active={rec.get('active_s')}s stalls={rec.get('stalls')} "
              f"{'HARNESS_ERROR ' if rec.get('harness_error') else ''}{'TIMEOUT ' if rec['timeout'] else ''}{'VIOLATION ' + str(rec['isolation_violations']) if rec['isolation_violations'] else ''}"
              f" ans={rec['answer'][:60]!r}", flush=True)


if __name__ == "__main__":
    main()
