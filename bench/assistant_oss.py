"""Drive MLflow Assistant's own OpenAI-compatible tool loop (mlflow.assistant.providers.openai_compatible)
headlessly, for the `assistant` arm with open-weights models. Run by bench/run.py in a subprocess:

    python bench/assistant_oss.py --model ollama/minimax-m2.5:cloud --cwd /tmp/x < prompt.txt

Prints one JSON line per Assistant event ({"type": ..., "data": ...}) on stdout.

Faithful parts: the provider class, its system prompt (ASSISTANT_SYSTEM_PROMPT formatted with the
tracking URI), its tool schema (Bash/Read/Write/Edit) and executor, default permissions
(allow_edit_files=True, full_access=False), the empty workspace as `cwd`.
Benchmark isolation (stricter than stock): the static permission check additionally denies
`python`/`python3` (stock allows them, which would let the agent read any file) and any Bash
argument that references a path outside the workspace. `mlflow` itself is the PATH wrapper from
run.py, which blocks subcommands that touch arbitrary files or run code (run, artifacts, models, db, ...).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

PROVIDERS = {
    # name -> (base_url without /v1, env var holding the API key or None)
    "ollama": ("http://localhost:11434", None),
    "albert": ("https://albert.api.etalab.gouv.fr", "ALBERT_API_KEY"),
}


def strict_check(orig, cwd: Path):
    def check(tool_name, tool_input, perms, cwd_arg):
        err = orig(tool_name, tool_input, perms, cwd_arg)
        if err is not None:
            return err
        if tool_name == "Bash" and isinstance(tool_input, dict):
            try:
                argv = shlex.split(str(tool_input.get("command", "")))
            except ValueError:
                return "Permission denied: malformed command"
            if not argv or argv[0] != "mlflow":
                return "Permission denied: only mlflow commands are allowed"
            for a in argv[1:]:
                if ("/" in a and not a.startswith(("http://", "https://"))) and \
                        not str(Path(cwd, a).resolve()).startswith(str(cwd)):
                    return f"Permission denied: path {a} is outside the workspace {cwd}"
        return None
    return check


async def main_async(a) -> None:
    from mlflow.assistant.config import PermissionsConfig
    from mlflow.assistant.providers import openai_compatible as oc
    from mlflow.assistant.providers import tool_executor as te

    prov, model = a.model.split("/", 1)
    base, key_env = PROVIDERS[prov]
    api_key = os.environ.get(key_env) if key_env else None
    if key_env and not api_key:
        print(json.dumps({"type": "error", "data": {"error": f"{key_env} is not set"}}), flush=True)
        return
    cwd = Path(a.cwd).resolve()
    if not a.full_access:
        patched = strict_check(te.static_permission_error, cwd)
        te.static_permission_error = patched
        oc.static_permission_error = patched

    p = oc.OpenAICompatibleProvider(name="bench", display_name=prov, description="", connection_hint="",
                                    list_models_fn=None, default_base_url=base)
    cfg = SimpleNamespace(model=model, base_url=base, api_key=api_key, permissions=PermissionsConfig(full_access=a.full_access))
    p._load_config = lambda: cfg  # noqa: SLF001
    prompt = sys.stdin.read()
    async for ev in p.astream(prompt, os.environ["MLFLOW_TRACKING_URI"], cwd=cwd):
        print(json.dumps({"type": getattr(ev.type, "value", str(ev.type)), "data": ev.data}, default=str), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="provider/model, provider in " + ",".join(PROVIDERS))
    ap.add_argument("--cwd", required=True)
    ap.add_argument("--full-access", action="store_true", help="the Assistant's full-access mode (unrestricted shell)")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
