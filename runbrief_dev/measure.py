"""Token measurement: every tool on the real mirror vs the naive MLflow-client baseline.

    uv run python -m runbrief_dev.measure [--experiment NAME] [--show]

Baseline = json dump of MlflowClient.search_runs for one experiment, plus
get_metric_history for its top 10 runs (val_accuracy only, and all metrics).
"""
from __future__ import annotations

import argparse
import json
import re

from runbrief import config, store
from runbrief.server import api as T
from runbrief.server.format import n_tokens
from runbrief.server.limits import BUDGETS


def tool_calls(exp: str) -> list[tuple[str, str]]:
    lb = T.leaderboard(exp, k=10)
    aliases = re.findall(r"^(r\d+)\s", lb, flags=re.M)
    fails = re.findall(r"\b(r\d+)\b", T.failures(exp))
    a1 = aliases[0] if aliases else "r1"
    calls = [
        ("list_experiments()", T.list_experiments()),
        (f"overview({exp!r})", T.overview(exp)),
        (f"leaderboard({exp!r})", lb),
        (f"what_matters({exp!r})", T.what_matters(exp)),
        (f"compare({aliases[:3]})", T.compare(aliases[:3])),
        (f"run({a1!r})", T.run(a1)),
        (f"curve({a1!r})", T.curve(a1)),
        (f"failures({exp!r})", T.failures(exp)),
        ("failures()", T.failures()),
        ("search_notes('out of memory')", T.search_notes("out of memory")),
        ("schema()", T.schema()),
        (f"schema({exp!r})", T.schema(exp)),
        ("find('loss')", T.find("loss")),
    ]
    if fails:
        calls.append((f"run({fails[0]!r}) [failed run]", T.run(fails[0])))
    return calls


def baseline(exp: str) -> dict[str, int]:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(config.tracking_uri())
    e = client.get_experiment_by_name(exp)
    runs, token = [], None
    while True:
        page = client.search_runs([e.experiment_id], max_results=1000, page_token=token)
        runs += page
        token = page.token
        if not token:
            break
    dump = json.dumps([r.to_dictionary() for r in runs], default=str)
    fin = [r for r in runs if r.info.status == "FINISHED" and "val_accuracy" in r.data.metrics]
    top = sorted(fin, key=lambda r: -r.data.metrics["val_accuracy"])[:10]
    hist_one, hist_all = [], []
    for r in top:
        h = client.get_metric_history(r.info.run_id, "val_accuracy")
        hist_one.append([{"key": m.key, "value": m.value, "step": m.step, "timestamp": m.timestamp}
                         for m in h])
        for k in r.data.metrics:
            hist_all.append([{"key": m.key, "value": m.value, "step": m.step, "timestamp": m.timestamp}
                             for m in client.get_metric_history(r.info.run_id, k)])
    s1 = n_tokens(dump)
    return {"runs": len(runs), "search_runs": s1,
            "history_val_acc_top10": n_tokens(json.dumps(hist_one)),
            "history_all_top10": n_tokens(json.dumps(hist_all))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-baseline", action="store_true")
    a = ap.parse_args()
    con = store.connect_read_only()
    exp = a.experiment or con.execute("select min(experiment_name) from runs").fetchone()[0]
    con.close()
    print(f"experiment: {exp}\n{'call':45} tokens  budget")
    for name, out in tool_calls(exp):
        fn = name.split("(")[0]
        print(f"{name:45} {n_tokens(out):6}  {BUDGETS[fn]}")
        if a.show:
            print(out + "\n")
    if not a.no_baseline:
        b = baseline(exp)
        print(f"\nnaive baseline ({b['runs']} runs): search_runs json {b['search_runs']}, "
              f"+ val_accuracy history top10 {b['history_val_acc_top10']} "
              f"(total {b['search_runs'] + b['history_val_acc_top10']}); "
              f"all-metric history top10 {b['history_all_top10']}")


if __name__ == "__main__":
    main()
