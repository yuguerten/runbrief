"""Summarise bench/results/<tag>.jsonl: markdown tables (+ PNG chart if matplotlib is available).

    uv run python -m bench.report --tag pilot            # prints markdown, writes bench/results/pilot.md/.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"


def load(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for p in paths:
        for ln in p.read_text().splitlines():
            if ln.strip():
                d = json.loads(ln)
                d["tag"] = p.stem
                rows.append(d)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df[df.qid != "probe"].copy()
    if df.empty:
        return df
    # last record wins for a cell (re-runs with --retry-failed append a new line)
    df["arm"] = df["arm"].replace({"ours": "runbrief"})            # renamed arm (old pilot rows)
    df["key"] = df["key"].str.replace(r"^ours\|", "runbrief|", regex=True)
    df = df.drop_duplicates(["tag", "key"], keep="last")
    df["context_overflow"] = df.apply(_overflow, axis=1)
    from bench.run import rate_limited
    df["rate_limited"] = df.apply(lambda r: bool(r.get("rate_limited")) if isinstance(r.get("rate_limited"), bool)
                                  else (bool(r.get("is_error")) and rate_limited(str(r.get("final_text") or "")[-400:])),
                                  axis=1)
    g = df["grade"].apply(lambda x: x if isinstance(x, dict) else {})
    df["correct"] = g.apply(lambda x: bool(x.get("correct")))
    df["score"] = g.apply(lambda x: float(x.get("score", 0.0)))
    tok = df["tokens"].apply(lambda x: x if isinstance(x, dict) else {})
    df["tok_in"] = tok.apply(lambda x: x.get("input", 0))
    df["tok_out"] = tok.apply(lambda x: x.get("output", 0))
    df["tok_total"] = tok.apply(lambda x: x.get("total", 0))
    df["failed"] = df["timeout"].fillna(False) | df["is_error"].fillna(False)
    iso = df["isolation_violations"].apply(lambda v: list(v) if isinstance(v, list) else [])
    df["violation"] = iso.apply(lambda v: bool([x for x in v if x != "not_guaranteed"]))
    df["iso_not_guaranteed"] = iso.apply(lambda v: "not_guaranteed" in v)
    return df


def _overflow(r) -> bool:
    v = r.get("context_overflow")
    if isinstance(v, bool):
        return v
    from bench.run import context_overflow          # older records: scan the transcript
    text = f"{r.get('stderr_tail') or ''}\n{r.get('error') or ''}"
    t = ROOT / str(r.get("transcript") or "")
    if t.is_file():
        text += t.read_text(errors="replace")
    return context_overflow(text)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    s = df.groupby(["agent", "arm"]).agg(
        n=("qid", "size"), accuracy=("correct", "mean"), score=("score", "mean"),
        tok_in=("tok_in", "mean"), tok_out=("tok_out", "mean"), tok_total=("tok_total", "mean"),
        tool_calls=("tool_calls", "mean"), wall_s=("wall_s", "mean"), cost_usd=("cost_usd", "sum"),
        timeouts=("timeout", "sum"), errors=("is_error", "sum"), violations=("violation", "sum"),
        iso_ng=("iso_not_guaranteed", "any"),
    ).reset_index()
    s["isolation"] = s.pop("iso_ng").map({True: "NOT GUARANTEED", False: "ok"})
    return s


def md_table(df: pd.DataFrame) -> str:
    df = df.copy()
    df.columns = [" ".join(str(x) for x in c if str(x)) if isinstance(c, tuple) else str(c) for c in df.columns]
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                v = f"{v:.2f}" if c in ("accuracy", "score", "cost_usd") else f"{v:,.0f}" if abs(v) >= 100 else f"{v:.1f}"
            cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def per_question(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(cell=df.agent.str.split(":").str[-1].str.split("/").str[-1] + "/" + df.arm,
                   v=df.apply(lambda r: ("OK" if r.correct else "x") + f" {r.tok_total / 1000:.0f}k/{r.tool_calls}", axis=1))
    return df.pivot_table(index=["qid", "category"], columns="cell", values="v", aggfunc="first").reset_index()


def chart(s: pd.DataFrame, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    labels = [f"{a.split(':', 1)[-1].split('/')[-1]}\n{arm}" for a, arm in zip(s.agent, s.arm)]
    palette = {"runbrief": "#2a6fdb", "official": "#9aa5b1", "assistant_restricted": "#e8a33d", "assistant_full": "#c2532d"}
    colors = [palette.get(arm, "#666666") for arm in s.arm]
    fig, axes = plt.subplots(1, 4, figsize=(max(15, 1.3 * len(s) * 4), 4.2))
    for ax, col, title in zip(axes, ["accuracy", "tok_total", "tool_calls", "wall_s"],
                              ["Accuracy", "Mean tokens / question", "Mean tool calls", "Mean wall time (s)"]):
        ax.bar(range(len(s)), s[col], color=colors)
        ax.set_xticks(range(len(s)), labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        if col == "accuracy":
            ax.set_ylim(0, 1)
    fig.suptitle("runbrief (blue) vs official MCP (grey) vs MLflow Assistant restricted (amber) / full access (red)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def leaderboard(df: pd.DataFrame, arms=("runbrief", "official")) -> pd.DataFrame:
    """One row per (harness, model): accuracy / tokens / time per arm, sorted by runbrief accuracy, then tokens.
    Cells that hit a provider rate limit are excluded (counted in `rate-limited`)."""
    rl = df[df.arm.isin(arms) & df.get("rate_limited", False)].groupby("agent").size()
    d = df[df.arm.isin(arms) & ~df.get("rate_limited", False)]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(["agent", "arm"]).agg(acc=("correct", "mean"), tok=("tok_total", "mean"), t=("wall_s", "mean"),
                                        cost=("cost_usd", lambda x: x.sum(min_count=1)), n=("qid", "size"),
                                        ng=("iso_not_guaranteed", "any"), viol=("violation", "sum"),
                                        ovf=("context_overflow", "sum")).unstack("arm")
    rows = []
    for agent, r in g.iterrows():
        cli, model = agent.split(":", 1)
        get = lambda k, a: r.get((k, a), float("nan"))  # noqa: E731
        ng = any(bool(get("ng", a)) is True for a in arms if get("ng", a) == get("ng", a))
        viol = sum(int(get("viol", a)) for a in arms if get("viol", a) == get("viol", a))
        cost = sum(float(get("cost", a)) for a in arms if get("cost", a) == get("cost", a) and get("cost", a))
        rows.append({
            "harness": cli, "model": model,
            "acc runbrief": get("acc", "runbrief"), "acc official": get("acc", "official"),
            "tok runbrief": get("tok", "runbrief"), "tok official": get("tok", "official"),
            "token ratio": get("tok", "official") / get("tok", "runbrief") if get("tok", "runbrief") else float("nan"),
            "time runbrief s": get("t", "runbrief"), "time official s": get("t", "official"),
            "cost usd": cost if cost else None,
            "n": f"{int(get('n', 'runbrief')) if get('n', 'runbrief') == get('n', 'runbrief') else 0}/"
                 f"{int(get('n', 'official')) if get('n', 'official') == get('n', 'official') else 0}",
            "ctx overflow rb/off": "/".join(str(int(get("ovf", a))) if get("ovf", a) == get("ovf", a) else "-"
                                            for a in arms),
            "rate-limited": int(rl.get(agent, 0)),
            "isolation": "NOT GUARANTEED" if ng else (f"{viol} violations" if viol else "ok"),
        })
    lb = pd.DataFrame(rows)
    return lb.sort_values(["acc runbrief", "tok runbrief"], ascending=[False, True]).reset_index(drop=True)


def fmt_lb(lb: pd.DataFrame) -> str:
    out = lb.copy()
    for c in ("acc runbrief", "acc official"):
        out[c] = out[c].map(lambda v: "-" if v != v else f"{v:.0%}")
    for c in ("tok runbrief", "tok official"):
        out[c] = out[c].map(lambda v: "-" if v != v else f"{v / 1000:,.0f}k")
    out["token ratio"] = out["token ratio"].map(lambda v: "-" if v != v else f"{v:.1f}x")
    for c in ("time runbrief s", "time official s"):
        out[c] = out[c].map(lambda v: "-" if v != v else f"{v:.0f}")
    out["cost usd"] = out["cost usd"].map(lambda v: "-" if v is None or v != v else f"{v:.2f}")
    return md_table(out.astype(str))


def lb_chart(lb: pd.DataFrame, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return False
    labels = [f"{m.split('/')[-1]}\n({h})" for h, m in zip(lb.harness, lb.model)]
    x = np.arange(len(lb))
    w = 0.38
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(max(8, 1.25 * len(lb)), 7.5), sharex=True)
    for ax, key, title in ((a1, "acc", "Accuracy"), (a2, "tok", "Mean tokens per question (log scale)")):
        for off, arm, col in ((-w / 2, "runbrief", "#2a6fdb"), (w / 2, "official", "#9aa5b1")):
            vals = lb[f"{key} {arm}"].astype(float)
            ax.bar(x + off, vals, w, color=col, label=arm)
        ax.set_title(title, fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    a1.set_ylim(0, 1)
    a1.legend(frameon=False, fontsize=9)
    a2.set_yscale("log")
    a2.set_xticks(x, labels, fontsize=8)
    fig.suptitle("Model leaderboard: runbrief MCP vs MLflow official MCP", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def compare_versions(df: pd.DataFrame, v1: str, v2: str) -> pd.DataFrame:
    """Compare v1, v2 and the saved official baseline on matching cells."""
    rows = []
    v2_runs = df[(df.tag == v2) & (df.arm == "runbrief")]
    valid = df[~df.rate_limited].assign(cell=df.key.str.split("|", n=1).str[1])
    for agent in sorted(v2_runs.agent.unique()):
        d = valid[valid.agent == agent]
        before = d[(d.tag == v1) & (d.arm == "runbrief")]
        after = d[(d.tag == v2) & (d.arm == "runbrief")]
        official = d[(d.tag == v1) & (d.arm == "official")]
        paired = set(before.cell) & set(after.cell) & set(official.cell)

        def stat(cells):
            match = cells[cells.cell.isin(paired)]
            return match.correct.mean(), match.tok_total.mean()

        a1, t1 = stat(before)
        a2, t2 = stat(after)
        ao, to = stat(official)
        cli, model = agent.split(":", 1)
        rate_limited = int(v2_runs[v2_runs.agent == agent].rate_limited.sum())
        rows.append({"harness": cli, "model": model, "acc v1": a1, "acc v2": a2, "acc official": ao,
                     "tok v1": t1, "tok v2": t2, "tok official": to, "paired cells": len(paired),
                     "v2 rate-limited": rate_limited})
    out = pd.DataFrame(rows)
    return out.sort_values(["acc v2", "tok v2"], ascending=[False, True]).reset_index(drop=True) if len(out) else out


def fmt_cmp(c: pd.DataFrame) -> str:
    out = c.copy()
    for k in ("acc v1", "acc v2", "acc official"):
        out[k] = out[k].map(lambda v: "-" if v != v else f"{v:.0%}")
    for k in ("tok v1", "tok v2", "tok official"):
        out[k] = out[k].map(lambda v: "-" if v != v else f"{v / 1000:,.0f}k")
    return md_table(out.astype(str))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="main", help="comma list of result tags")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--compare", default=None, help="V1TAG,V2TAG: runbrief v1 vs v2 table (v2 = runbrief-only re-run)")
    a = ap.parse_args(argv)
    if a.compare:
        v1, v2 = a.compare.split(",")
        df = load([RESULTS / f"{v1}.jsonl", RESULTS / f"{v2}.jsonl"])
        text = (f"# runbrief {v1} vs {v2}\n\n"
                "Accuracy and mean tokens use the same model, question and repetition across both "
                "runbrief versions and the saved official MCP baseline. Provider quota failures "
                "are excluded.\n\n" + fmt_cmp(compare_versions(df, v1, v2)))
        Path(str(a.out or RESULTS / f"{v1}_vs_{v2}") + ".md").write_text(text)
        print(text)
        return
    tags = a.tag.split(",")
    df = load([RESULTS / f"{t}.jsonl" for t in tags])
    if df.empty:
        print("no results")
        return
    s = summary(df)
    lb = leaderboard(df)
    base = a.out or RESULTS / "_".join(tags)
    md = [f"# Benchmark results ({', '.join(tags)})", ""]
    if not lb.empty and lb[["acc runbrief", "acc official"]].notna().all(axis=1).any():
        md += ["## Leaderboard (sorted by runbrief accuracy, then tokens)", "", fmt_lb(lb), "",
               "token ratio = official tokens / runbrief tokens; n = questions run per arm.", ""]
        lpng = Path(str(base) + "_leaderboard.png")
        if lb_chart(lb, lpng):
            md += [f"![leaderboard]({lpng.name})", ""]
    md += ["## Per arm x model", "", md_table(s), "",
          "tok_* are mean per question (input includes cached prompt tokens); cost_usd is the total.", "",
          "## Per category accuracy", "",
          md_table(df.groupby(["category", "agent", "arm"]).correct.mean().unstack(["agent", "arm"]).reset_index()),
          "", "## Per question (correct, ktokens/tool calls)", "", md_table(per_question(df))]
    png = Path(str(base) + ".png")
    if chart(s, png):
        md += ["", f"![chart]({png.name})"]
    text = "\n".join(md)
    Path(str(base) + ".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
