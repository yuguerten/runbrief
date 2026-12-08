"""Tests for bench/: graders, answer extraction, question generation on a synthetic world, runner parsing."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import grading as G  # noqa: E402
from bench import questions as Q  # noqa: E402
from bench import report as R  # noqa: E402
from bench import run as RUN  # noqa: E402


# ---------------------------------------------------------------- extraction / graders

def test_extract_answer_last_marker():
    txt = "I looked.\nANSWER: cfg-1\nwait, actually\n**ANSWER:** cfg-7\n"
    assert G.extract_answer(txt) == ("cfg-7", True)
    assert G.extract_answer("no marker\nlast line") == ("last line", False)
    assert G.extract_answer("") == ("", False)


def test_exact_run_names():
    g = {"type": "exact", "accept": ["cfg-12", "abc123"]}
    assert G.grade("cfg-12", g)["correct"]
    assert G.grade("The best is CFG-12 with 91%", g)["correct"]
    assert not G.grade("cfg-120", g)["correct"]
    assert G.grade("abc123", g)["correct"]
    assert G.grade("lcbench/adult", {"type": "exact", "accept": ["lcbench/adult", "adult"]})["correct"]
    assert not G.grade("lcbench/car", {"type": "exact", "accept": ["lcbench/adult", "adult"]})["correct"]


def test_choice_rejects_hedging():
    g = {"type": "choice", "options": ["higher", "lower"], "gold": "lower"}
    assert G.grade("lower", g)["correct"]
    assert G.grade("Lower learning rates are better", g)["correct"]
    assert not G.grade("higher or lower, unclear", g)["correct"]
    assert not G.grade("higher", g)["correct"]
    g2 = {"type": "choice", "options": ["cfg-1", "cfg-2"], "gold": "cfg-2"}
    assert G.grade("cfg-2 is better", g2)["correct"]
    assert not G.grade("cfg-1 beats cfg-2", g2)["correct"]


def test_numeric():
    g = {"type": "numeric", "value": 87.123, "abs_tol": 0.06}
    assert G.grade("87.12", g)["correct"]
    assert G.grade("about 87.1%", g)["correct"]
    assert not G.grade("87.3", g)["correct"]
    assert not G.grade("none", g)["correct"]
    assert G.grade("0.8712", g)["correct"]          # fraction vs percent
    assert G.grade("12", {"type": "numeric", "value": 12, "abs_tol": 0})["correct"]
    assert G.grade("cfg-5 has 3", {"type": "numeric", "value": 3, "abs_tol": 0})["correct"]  # run id not a number
    assert G.grade("0.0123", {"type": "numeric", "value": 0.01225, "rel_tol": 0.02})["correct"]
    assert G.grade("1.22e-2", {"type": "numeric", "value": 0.01225, "rel_tol": 0.02})["correct"]
    assert G.grade("-1.25", {"type": "numeric", "value": -1.249, "abs_tol": 0.06})["correct"]


def test_set_f1_and_any():
    g = {"type": "set", "gold": ["cfg-1", "cfg-2", "cfg-3"], "kind": "run", "mode": "f1", "threshold": 1.0}
    assert G.grade("cfg-3, cfg-1, cfg-2", g)["correct"]
    r = G.grade("cfg-1, cfg-2, cfg-9", g)
    assert not r["correct"] and 0.6 < r["score"] < 0.7
    gn = {"type": "set", "gold": [64, 128, 256], "kind": "number", "mode": "f1", "threshold": 0.8}
    assert G.grade("64, 128, 256", gn)["correct"]
    assert not G.grade("64", gn)["correct"]
    ga = {"type": "set", "gold": ["cfg-4", "cfg-8"], "kind": "run", "mode": "any"}
    assert G.grade("yes, cfg-8", ga)["correct"]
    assert not G.grade("none", ga)["correct"]


def test_keywords():
    g = {"type": "keywords", "groups": [["out of memory", "oom"], ["batch", "max_units"]], "judge": True}
    assert G.grade("CUDA OOM because batch_size 512 is too big", g)["correct"]
    r = G.grade("It ran out of memory", g)
    assert not r["correct"] and r["score"] == 0.5


# ---------------------------------------------------------------- synthetic world

def synthetic_world(n_per=40, seed=0):
    rng = np.random.default_rng(seed)
    rows, inj = [], []
    cfg = 0
    for e_i, ds in enumerate(["alpha", "beta", "gamma"]):
        ids = []
        for i in range(n_per):
            rid = f"{ds}{i:03d}" + "0" * 20
            lr = float(10 ** rng.uniform(-4, -1))
            bs = int(rng.integers(16, 512))
            va = 80 + 4 * np.log10(lr) * (1 + e_i) + rng.normal(0, 0.3)
            row = dict(run_id=rid, experiment=f"lcbench/{ds}", dataset=ds, run_name=f"cfg-{cfg}", status="FINISHED",
                       start_ms=0, end_ms=1, note=None, error_type=None, error_message=None, parent_run_id=None,
                       config_id=cfg, learning_rate=lr, batch_size=bs, weight_decay=float(rng.uniform(0, 0.1)),
                       momentum=float(rng.uniform(0.1, 0.99)), max_units=float(rng.integers(64, 1024)),
                       num_layers=float(rng.integers(1, 5)), max_dropout=float(rng.uniform(0, 1)),
                       val_accuracy=va, test_accuracy=va - 0.5 + rng.normal(0, 0.3), train_accuracy=va + 3,
                       val_cross_entropy=1.0, loss=0.5)
            kind = {0: "oom", 1: "oom", 2: "nan_divergence", 3: "time_limit", 4: "stalled", 5: "crash",
                    6: "oom" if e_i == 0 else None}.get(i)
            if kind == "oom":
                row.update(status="FAILED", error_type="torch.cuda.OutOfMemoryError", error_message="CUDA out of memory.")
            elif kind == "nan_divergence":
                row.update(status="FAILED", error_type="FloatingPointError", error_message="Loss is NaN")
            elif kind == "time_limit":
                row.update(status="KILLED", error_type="SlurmTimeLimit", error_message="CANCELLED DUE TO TIME LIMIT")
            elif kind == "stalled":
                row.update(status="RUNNING", end_ms=None)
            elif kind == "crash":
                row.update(status="FAILED", error_type="OSError",
                           error_message="Traceback...\nOSError: [Errno 28] No space left on device: '/x'")
            if kind:
                inj.append(dict(run_id=rid, experiment_name=row["experiment"], dataset=ds, config_id=cfg, kind=kind,
                                epoch=7, details="{}"))
            if i >= 10 and rng.random() < 0.5:
                row["parent_run_id"] = ids[int(rng.integers(len(ids)))]
                row["note"] = str(rng.choice(["parent OOM'd, smaller bs", "clearly overfitting, more wd", "lr 0.1->0.01"]))
            ids.append(rid)
            rows.append(row)
            cfg += 1
    return {"runs": pd.DataFrame(rows), "injections": pd.DataFrame(inj)}


def test_generate_covers_categories_and_gold_is_correct():
    w = synthetic_world()
    qs = Q.generate(w, seed=0)
    assert 20 <= len(qs) <= 30
    assert len({q.id for q in qs}) == len(qs)
    cats = {q.category for q in qs}
    assert cats >= {"best", "importance", "failures", "diagnose", "stalled", "compare", "tried", "cross"}
    runs = w["runs"]
    by_text = {q.question: q for q in qs}
    # every gold answer passes its own grader (graders and gold agree)
    for q in qs:
        g = q.grader
        if g["type"] == "exact":
            ans = g["accept"][0]
        elif g["type"] == "choice":
            ans = g["gold"]
        elif g["type"] == "numeric":
            ans = f"{g['value']}"
        elif g["type"] == "set":
            ans = ", ".join(str(int(x)) if g["kind"] == "number" else str(x) for x in g["gold"])
        else:
            ans = " ".join(grp[0] for grp in g["groups"])
        assert G.grade(ans, g)["correct"], (q.id, q.question, ans, g)
    # spot-check a few gold values against the world directly
    assert any(q.gold == "3" and "status KILLED" in q.question and "Across" in q.question for q in qs)
    zq = next(q for q in qs if "zombies" in q.question)
    assert zq.grader["value"] == 3
    nanq = next(q for q in qs if "loss became NaN" in q.question)
    assert nanq.grader["value"] == 3
    best = next(q for q in qs if q.category == "best" and "highest final val_accuracy?" in q.question)
    exp = best.meta["experiment"]
    f = runs[(runs.experiment == exp) & (runs.status == "FINISHED")]
    assert best.gold == f.sort_values("val_accuracy").run_name.iloc[-1]
    imp = next(q for q in qs if "strongest influence" in q.question)
    assert imp.grader["gold"] == "learning_rate"
    assert by_text  # prompts render
    assert "ANSWER:" in qs[0].prompt()


def test_generate_deterministic_and_roundtrip(tmp_path):
    w = synthetic_world()
    a, b = Q.generate(w, seed=3), Q.generate(w, seed=3)
    assert [q.gold for q in a] == [q.gold for q in b]
    p = tmp_path / "q.json"
    Q.save(a, p)
    assert [q.grader for q in Q.load(p)] == [q.grader for q in a]


# ---------------------------------------------------------------- runner parsing / isolation

def test_parse_claude_stream_and_isolation():
    ev = [
        {"type": "system", "subtype": "init", "tools": ["mcp__mlflow__list_runs"], "mcp_servers": [{"name": "mlflow", "status": "connected"}]},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "mcp__mlflow__list_runs", "input": {}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "x"}]}},
        {"type": "result", "result": "done\nANSWER: cfg-1", "usage": {"input_tokens": 10, "cache_read_input_tokens": 100,
         "cache_creation_input_tokens": 5, "output_tokens": 7}, "total_cost_usd": 0.01, "num_turns": 2, "is_error": False},
    ]
    r = RUN.parse_claude("\n".join(json.dumps(e) for e in ev))
    assert r["tokens"]["input"] == 115 and r["tokens"]["output"] == 7 and r["tool_calls"] == 1
    assert RUN.isolation(r) == []
    r["tools_available"].append("Bash")
    assert RUN.isolation(r) == ["available:Bash"]


def test_parse_opencode_events():
    ev = [
        {"type": "tool_use", "part": {"tool": "mlflow_search_experiments", "state": {"status": "completed"}}},
        {"type": "step_finish", "part": {"tokens": {"input": 100, "output": 20, "reasoning": 5, "cache": {"read": 50, "write": 0}}, "cost": 0}},
        {"type": "tool_use", "part": {"tool": "bash", "state": {"status": "error"}}},
        {"type": "text", "part": {"text": "ANSWER: 3"}},
        {"type": "step_finish", "part": {"tokens": {"input": 200, "output": 10, "reasoning": 0, "cache": {"read": 0, "write": 0}}}},
    ]
    r = RUN.parse_opencode("\n".join(json.dumps(e) for e in ev))
    assert r["tokens"]["input"] == 350 and r["tokens"]["output"] == 35
    assert r["tool_calls"] == 2 and r["tool_errors"] == 1
    assert RUN.isolation(r) == ["used:bash"]
    assert G.extract_answer(r["text"]) == ("3", True)


def test_opencode_config_disables_everything(tmp_path):
    user = tmp_path / "u.json"
    user.write_text(json.dumps({"provider": {"x": {"options": {"apiKey": "SECRET"}}}, "mcp": {"github": {}, "arxiv": {}}}))
    cfg = RUN.opencode_config({"command": "/bin/true", "args": [], "env": {}}, user)
    s = json.dumps(cfg)
    assert "SECRET" not in s and "provider" not in cfg
    assert cfg["mcp"]["github"] == {"enabled": False} and cfg["mcp"]["mlflow"]["enabled"]
    assert cfg["tools"]["bash"] is False and cfg["tools"]["mlflow_*"] is True
    assert cfg["permission"]["*"] == "deny"

    albert_cfg = RUN.opencode_config({"command": "/bin/true", "args": [], "env": {}}, user,
                                     model="albert/gemma-4-31b-it")
    assert albert_cfg["provider"] == {"albert": {"models": {"gemma-4-31b-it": {"name": "gemma-4-31b-it"}}}}
    assert "SECRET" not in json.dumps(albert_cfg)


def test_resume_keys_and_report(tmp_path):
    p = tmp_path / "r.jsonl"
    recs = [
        {"key": "official|claude:haiku|q01|0", "arm": "official", "agent": "claude:haiku", "qid": "q01",
         "category": "best", "grade": {"correct": True, "score": 1.0}, "tokens": {"input": 1000, "output": 50, "total": 1050},
         "tool_calls": 3, "wall_s": 10.0, "cost_usd": 0.01, "timeout": False, "is_error": False, "isolation_violations": []},
        {"key": "ours|claude:haiku|q01|0", "arm": "ours", "agent": "claude:haiku", "qid": "q01",
         "category": "best", "grade": {"correct": False, "score": 0.0}, "tokens": {"input": 500, "output": 40, "total": 540},
         "tool_calls": 1, "wall_s": 5.0, "cost_usd": 0.005, "timeout": True, "is_error": False, "isolation_violations": []},
    ]
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    assert RUN.done_keys(p, retry_failed=False) == {r["key"] for r in recs}
    assert RUN.done_keys(p, retry_failed=True) == {recs[0]["key"]}
    s = R.summary(R.load([p]))
    assert set(s.arm) == {"official", "runbrief"}       # legacy arm name mapped on load
    assert s.set_index("arm").loc["official", "accuracy"] == 1.0
    assert "| agent |" in R.md_table(s)


def test_assistant_restricted_wrapper_blocks_files_and_code(tmp_path, monkeypatch):
    import sqlite3
    import subprocess
    db = tmp_path / "src.db"
    sqlite3.connect(db).close()
    monkeypatch.setattr(RUN, "SANDBOX_ROOT", tmp_path / "sb")
    base, cwd, spec = RUN.make_sandbox("assistant_restricted", db, tmp_path / "none.duckdb")
    env = {**spec["env"], "MLFLOW_DISABLE_AGENT_HINT": "1"}

    def mlf(*args):
        return subprocess.run(["mlflow", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=120)

    assert mlf("run", ".").returncode == 2
    assert mlf("artifacts", "list", "--artifact-uri", "x").returncode == 2
    assert mlf("models", "predict").returncode == 2
    assert mlf("experiments", "search", "--filter", f"name = '{Path.home()}'").returncode == 2
    assert mlf("runs", "describe", "--run-id", "file:///etc/passwd").returncode == 2
    assert mlf("--version").returncode == 0
    assert list(cwd.iterdir()) == [] and spec["env"]["PATH"].startswith(spec["bin"])


def test_parse_oai_events_and_isolation():
    convo = [
        {"role": "system", "content": "system prompt"}, {"role": "user", "content": "question?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "function": {"name": "Bash", "arguments": json.dumps({"command": "mlflow runs list --experiment-id 1"})}}]},
        {"role": "tool", "tool_call_id": "1", "content": "runs..."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "2", "function": {"name": "Bash", "arguments": json.dumps({"command": "python3 -c 'x'"})}}]},
        {"role": "tool", "tool_call_id": "2", "content": "Permission denied: only mlflow commands are allowed"},
        {"role": "assistant", "content": "ANSWER: 4"},
    ]
    ev = [{"type": "stream_event", "data": {"event": {"type": "content_delta", "delta": {"text": "ANSWER"}}}},
          {"type": "stream_event", "data": {"event": {"type": "content_delta", "delta": {"text": ": 4"}}}},
          {"type": "done", "data": {"result": None, "session_id": json.dumps(convo)}}]
    r = RUN.parse_oai("\n".join(json.dumps(e) for e in ev), "system prompt", "question?")
    assert r["tool_calls"] == 2 and r["tool_errors"] == 1 and r["tokens"]["estimated"]
    assert r["tokens"]["input"] > 0 and r["turns"] == 3
    assert G.extract_answer(r["text"]) == ("4", True)
    assert RUN.isolation(r, "assistant_restricted") == []      # denied python is not a violation
    r["bash_commands"][1]["error"] = False
    assert RUN.isolation(r, "assistant_restricted") == ["bash:python3 -c 'x'"]
    assert RUN.isolation(r, "assistant_full") == ["not_guaranteed"]


def test_claude_assistant_cmd_profiles(tmp_path):
    r = RUN.claude_assistant_cmd("haiku", tmp_path / "p.txt")
    assert "Bash(mlflow:*)" in r and "bypassPermissions" not in r and r[r.index("--tools") + 1] == "Bash,Skill"
    f = RUN.claude_assistant_cmd("haiku", tmp_path / "p.txt", full=True)
    assert "bypassPermissions" in f and "Bash(mlflow:*)" not in f


def test_cwd_only():
    assert RUN.cwd_only("ls -la") and RUN.cwd_only("pwd")
    assert not RUN.cwd_only("ls ~/fun") and not RUN.cwd_only("cat /etc/passwd") and not RUN.cwd_only("ls ../..")
    assert not RUN.cwd_only("python3 -c 1")


def test_leaderboard_and_codex_parsing(tmp_path):
    def rec(arm, agent, qid, ok, tok):
        return {"key": f"{arm}|{agent}|{qid}|0", "arm": arm, "agent": agent, "qid": qid, "category": "best",
                "grade": {"correct": ok, "score": float(ok)}, "tokens": {"input": tok, "output": 0, "total": tok},
                "tool_calls": 1, "wall_s": 1.0, "cost_usd": None, "timeout": False, "is_error": False,
                "isolation_violations": []}
    p = tmp_path / "lb.jsonl"
    rows = [rec("runbrief", "claude:haiku", "q1", True, 1000), rec("official", "claude:haiku", "q1", False, 9000),
            rec("runbrief", "codex:gpt-6-luna", "q1", True, 500), rec("official", "codex:gpt-6-luna", "q1", True, 4000)]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    lb = R.leaderboard(R.load([p]))
    assert list(lb.model) == ["gpt-6-luna", "haiku"]          # same accuracy -> fewer tokens first
    assert lb.loc[0, "token ratio"] == 8.0 and lb.loc[1, "acc official"] == 0.0
    assert "8.0x" in R.fmt_lb(lb)
    ev = [{"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "mlflow", "tool": "failures", "status": "completed"}},
          {"type": "item.completed", "item": {"type": "command_execution", "command": "ls"}},
          {"type": "item.completed", "item": {"type": "agent_message", "text": "ANSWER: 5"}},
          {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 7}}]
    r = RUN.parse_codex("\n".join(json.dumps(e) for e in ev))
    assert r["tokens"]["total"] == 107 and r["tool_calls"] == 2
    assert RUN.isolation(r) == ["used:command_execution"]
    cmd = RUN.codex_cmd("gpt-6-luna", {"command": "/x/python", "args": ["-m", "srv"], "env": {"A": "b"}})
    assert "shell_tool" in cmd and "--ignore-user-config" in cmd and 'mcp_servers.mlflow.env={A = "b"}' in cmd


def test_context_overflow_and_v1_v2_compare(tmp_path):
    assert RUN.context_overflow('{"name":"ContextOverflowError"}')
    assert RUN.context_overflow("This model's maximum context length is 131072 tokens")
    assert not RUN.context_overflow("all good")

    def rec(arm, ok, tok, ovf=False):
        return {"key": f"{arm}|claude:haiku|q1|0", "arm": arm, "agent": "claude:haiku", "qid": "q1", "category": "best",
                "grade": {"correct": ok, "score": float(ok)}, "tokens": {"input": tok, "output": 0, "total": tok},
                "tool_calls": 1, "wall_s": 1.0, "cost_usd": None, "timeout": False, "is_error": False,
                "isolation_violations": [], "context_overflow": ovf}
    v1, v2 = tmp_path / "v1.jsonl", tmp_path / "v2.jsonl"
    v1_rows = [rec("ours", False, 900), rec("official", True, 9000, True)]
    for arm in ("ours", "official"):
        prior = rec(arm, True, 2000)
        prior.update(key=f"{arm}|claude:haiku|q2|0", qid="q2")
        v1_rows.append(prior)
    v1.write_text("\n".join(map(json.dumps, v1_rows)) + "\n")
    quota = rec("runbrief", False, 0)
    quota.update(key="runbrief|claude:haiku|q2|0", qid="q2", rate_limited=True)
    unmatched = rec("runbrief", False, 4900)
    unmatched.update(key="runbrief|claude:haiku|q3|0", qid="q3")
    v2.write_text("\n".join(map(json.dumps, [rec("runbrief", True, 800), quota, unmatched])) + "\n")
    df = R.load([v1, v2])
    lb = R.leaderboard(df[df.tag == "v1"])
    assert lb.loc[0, "ctx overflow rb/off"] == "0/1"
    c = R.compare_versions(df, "v1", "v2")
    assert c.loc[0, "acc v1"] == 0.0 and c.loc[0, "acc v2"] == 1.0 and c.loc[0, "acc official"] == 1.0
    assert c.loc[0, "paired cells"] == c.loc[0, "v2 rate-limited"] == 1
    assert c.loc[0, "tok v2"] == 800
