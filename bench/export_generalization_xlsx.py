"""Customer-facing workbook: runbrief vs MLflow's MCP server across datasets (current runbrief only).

Usage: uv run --with openpyxl python -m bench.export_generalization_xlsx [--out PATH]

Rows are paired question by question: a model counts on a dataset only for questions it answered
on both servers. Sources (current runbrief only):
  generic_low_<d>__codex  Codex models at low reasoning effort, both arms, current code.
  generic_namefirst_<d>__*  newest runbrief re-runs (name-first run identities), override older runbrief cells.
  lcbench         runbrief_v2 (7 models; see export_customer_xlsx.current_rows)
  other datasets  generic_main_<d>__* (both arms, mirrors digested by main) and
                  generic_core_<d>__* (runbrief arm, generalised core) paired with the
                  generic_baseline* official cells of the same model and question.
Excluded: generic_fixed_* (main's server against pre-generalisation mirrors) and the
pre-generalisation runbrief arm of generic_baseline*.
"""
import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.drawing.line import LineProperties
from openpyxl.formatting.rule import CellIsRule, DataBarRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from bench.export_customer_xlsx import (BAND, INK2, MC, PRETTY, RB, RULE, THIN, TILE, TOKFMT,
                                        f, header, widths)
from bench.export_customer_xlsx import current_rows as lcbench_rows
from bench.export_xlsx import load

HERE = Path(__file__).parent
RESULTS = HERE / "results"
PRETTY = dict(PRETTY, **{"gpt-6-luna": ("GPT-6 Luna", "Codex CLI"), "gpt-5.6-luna": ("GPT-5.6 Luna", "Codex CLI"),
                          "gpt-6.1-sol": ("GPT-6.1 Sol", "Codex CLI"), "gpt-6.2-sol": ("GPT-6.2 Sol", "Codex CLI")})
DATASETS = {  # name -> (label, what it is, real or simulated)
    "lcbench": ("LCBench", "900 tabular neural-net runs replayed from the public LCBench benchmark, "
                "with injected infrastructure failures", "real curves, injected failures"),
    "sklearn_optuna": ("sklearn / Optuna", "367 real CPU training runs: XGBoost, LightGBM, logistic regression and "
                       "MLPs via MLflow autolog, Optuna studies as nested runs, real failures and pruning", "real"),
    "timeseries": ("Time series", "463 real forecasting runs on M4 Hourly: backtests with fold child runs, "
                   "400 per-series runs, real convergence and data errors", "real"),
    "vlm_sim": ("Vision-language (simulated)", "41 VLM fine-tuning runs logged like an HPC cluster job: 5K-50K "
                "steps, 7 eval sets, preemptions, resumes, OOM, NaN divergence", "simulated metric values"),
    "hf_hub_logs": ("Hugging Face Hub logs", "public training logs from Hugging Face Hub model repos: translation, "
                    "summarisation, text classification and more, imported with their original metric names",
                    "real, public"),
}
ORDER = list(DATASETS)


def tagged(prefix: str) -> list[dict]:
    """Every record in bench/results/<prefix>*.jsonl, last record per key wins."""
    recs = {}
    for p in sorted(RESULTS.glob(f"{prefix}*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[(p.name.split("__")[-1], r["key"])] = r
    return list(recs.values())


def rows_for(prefix: str) -> list[dict]:
    tags = sorted({p.name[:-6].split("__")[0] for p in RESULTS.glob(f"{prefix}*.jsonl")})
    return [r for r in load(tags)]


def collect() -> list[dict]:
    """One dict per (dataset, model, qid) with both arms."""
    pairs = {}

    def put(r):
        k = (r["dataset"], r["model"], r["qid"])
        pairs.setdefault(k, {})[r["arm"]] = r

    for r in lcbench_rows():
        put(dict(r, dataset="lcbench"))
    official = {(r["dataset"], r["model"], r["qid"]): r
                for r in rows_for("generic_baseline") if r["arm"] == "official"}
    for r in rows_for("generic_core"):
        if r["arm"] == "runbrief" and (r["dataset"], r["model"], r["qid"]) in official:
            put(r)
            put(official[(r["dataset"], r["model"], r["qid"])])
    for r in rows_for("generic_main"):  # both arms, run together: overrides older pairs
        put(r)
    for r in rows_for("generic_low"):  # Codex models, low reasoning effort, current code: both arms
        put(r)
    for r in rows_for("generic_namefirst"):  # runbrief re-run after the name-first identity fix
        if r["arm"] == "runbrief" and (r["dataset"], r["model"], r["qid"]) in pairs:
            put(r)
    out = []
    for (d, m, q), arms in pairs.items():
        if "runbrief" in arms and "official" in arms and d in DATASETS:
            out.append(dict(dataset=d, model=m, qid=q, category=arms["runbrief"].get("category", ""),
                            rb=arms["runbrief"], mc=arms["official"]))
    return sorted(out, key=lambda x: (ORDER.index(x["dataset"]), x["model"], x["qid"]))


def build(out: Path):
    data = collect()
    wb = Workbook()

    # ----------------------------------------------------------- Per question (data for every formula)
    pq = wb.active
    pq.title = "Per question"
    pq.sheet_view.showGridLines = False
    cols = ["Dataset", "Model", "Agent", "Question", "Category", "runbrief correct", "MLflow MCP correct",
            "runbrief tokens", "MLflow MCP tokens", "runbrief time (s)", "MLflow MCP time (s)",
            "MLflow MCP timed out"]
    header(pq, 1, cols)
    pq.row_dimensions[1].height = 32
    for i, x in enumerate(data, 2):
        name, agent = PRETTY.get(x["model"], (x["model"], ""))
        rb, mc = x["rb"], x["mc"]
        vals = [DATASETS[x["dataset"]][0], name, agent, x["qid"].upper(), x["category"], rb["correct"],
                mc["correct"], rb["tok_total"], mc["tok_total"], round(rb["wall_s"], 1), round(mc["wall_s"], 1),
                mc["timeout"]]
        for c, v in enumerate(vals, 1):
            cell = pq.cell(i, c, v)
            cell.font = f()
            cell.border = Border(bottom=THIN)
            cell.alignment = Alignment(horizontal="left" if c <= 3 else "center")
        for c in (8, 9):
            pq.cell(i, c).number_format = "#,##0"
        for c in (10, 11):
            pq.cell(i, c).number_format = "0.0"
    last_pq = len(data) + 1
    pq.freeze_panes = "D2"
    pq.auto_filter.ref = f"A1:L{last_pq}"
    widths(pq, [26, 20, 24, 10, 13, 11, 12, 12, 13, 12, 13, 12])
    pq.conditional_formatting.add(f"F2:G{last_pq}", CellIsRule(operator="equal", formula=["0"],
                                  font=Font(name="Arial", color="C62828", bold=True)))

    def col(L):
        return f"'Per question'!${L}$2:${L}${last_pq}"

    # ----------------------------------------------------------- Leaderboard
    lb = wb.create_sheet("Leaderboard", 0)
    lb.sheet_view.showGridLines = False
    widths(lb, [28, 20, 22, 8, 11, 12, 9, 11, 12, 10, 10, 12, 10])
    lb.merge_cells("A1:M1")
    lb["A1"] = "runbrief vs MLflow MCP: one benchmark, five kinds of MLflow data"
    lb["A1"].font = f(20, True)
    lb.row_dimensions[1].height = 32
    n_models = len({x["model"] for x in data})
    lb.merge_cells("A2:M2")
    lb["A2"] = (f"{n_models} models, {len(DATASETS)} datasets, {len(data)} questions answered twice: once with runbrief's "
                f"MCP server, once with MLflow's MCP server. Results as of {date.today():%d %B %Y}.")
    lb["A2"].font = f(10, color=INK2)

    tiles = [(1, 2, "runbrief accuracy", f"=AVERAGE({col('F')})", "0%"),
             (3, 5, "MLflow MCP accuracy", f"=AVERAGE({col('G')})", "0%"),
             (6, 9, "Tokens per question", f"=AVERAGE({col('I')})/AVERAGE({col('H')})", '0.0"x fewer"'),
             (10, 13, "Time per question", f"=AVERAGE({col('K')})/AVERAGE({col('J')})", '0.0"x faster"')]
    for c1, c2, label, formula, fmt in tiles:
        for r in (4, 5):
            lb.merge_cells(start_row=r, start_column=c1, end_row=r, end_column=c2)
            for c in range(c1, c2 + 1):
                cell = lb.cell(r, c)
                cell.fill = PatternFill("solid", start_color=TILE)
                cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        lb.cell(4, c1, label).font = f(9, color=INK2)
        v = lb.cell(5, c1, formula)
        v.font = f(22, True)
        v.number_format = fmt
    lb.row_dimensions[4].height = 18
    lb.row_dimensions[5].height = 38
    lb.merge_cells("A6:M6")
    lb["A6"] = "All questions pooled. Ratios = MLflow MCP average / runbrief average."
    lb["A6"].font = f(9, color=INK2, italic=True)

    # ---- by dataset (all models pooled): the generalisation view
    def table(top, title, keys, label_cols):
        G, H = top, top + 1
        lb.merge_cells(start_row=top - 1, start_column=1, end_row=top - 1, end_column=13)
        lb.cell(top - 1, 1, title).font = f(13, True)
        for c1, c2, label in ((4, 6, "Accuracy"), (7, 9, "Tokens per question"), (10, 12, "Time per question")):
            lb.merge_cells(start_row=G, start_column=c1, end_row=G, end_column=c2)
            lb.cell(G, c1, label).font = f(bold=True)
            lb.cell(G, c1).alignment = Alignment(horizontal="center")
        header(lb, H, label_cols + ["runbrief", "MLflow MCP", "gain", "runbrief", "MLflow MCP", "x fewer",
                                    "runbrief", "MLflow MCP", "x faster", "questions"])
        lb.row_dimensions[H].height = 30
        for c in (4, 7, 10):
            lb.cell(H, c).border = Border(bottom=Side(style="thick", color=RB))
        for c in (5, 8, 11):
            lb.cell(H, c).border = Border(bottom=Side(style="thick", color=MC))
        first = H + 1
        for i, (crit, labels) in enumerate(keys):
            rr = first + i
            vals = labels + [f"=AVERAGEIFS({col('F')},{crit})", f"=AVERAGEIFS({col('G')},{crit})", f"=D{rr}-E{rr}",
                             f"=AVERAGEIFS({col('H')},{crit})", f"=AVERAGEIFS({col('I')},{crit})", f"=H{rr}/G{rr}",
                             f"=AVERAGEIFS({col('J')},{crit})", f"=AVERAGEIFS({col('K')},{crit})", f"=K{rr}/J{rr}",
                             f"=COUNTIFS({crit})"]
            fmts = {4: "0%", 5: "0%", 6: '+0%;-0%;0%', 7: TOKFMT, 8: TOKFMT, 9: '0.0"x"', 10: '0"s"',
                    11: '0"s"', 12: '0.0"x"', 13: "0"}
            for c, v in enumerate(vals, 1):
                cell = lb.cell(rr, c, v)
                cell.font = f(bold=c in (1, 9, 12))
                cell.number_format = fmts.get(c, "General")
                cell.alignment = Alignment(horizontal="left" if c <= 3 else "center", vertical="center")
                cell.border = Border(bottom=THIN)
                if i % 2:
                    cell.fill = PatternFill("solid", start_color=BAND)
            lb.row_dimensions[rr].height = 21
        last = first + len(keys) - 1
        lb.conditional_formatting.add(f"D{first}:D{last}", DataBarRule(start_type="num", start_value=0,
                                      end_type="num", end_value=1, color=RB))
        lb.conditional_formatting.add(f"E{first}:E{last}", DataBarRule(start_type="num", start_value=0,
                                      end_type="num", end_value=1, color=MC))
        lb.conditional_formatting.add(f"F{first}:F{last}", CellIsRule(operator="greaterThan", formula=["0.001"],
                                      font=Font(name="Arial", color="0A7D2C", bold=True)))
        lb.conditional_formatting.add(f"F{first}:F{last}", CellIsRule(operator="lessThan", formula=["-0.001"],
                                      font=Font(name="Arial", color="C62828", bold=True)))
        return H, first, last

    present = [d for d in ORDER if any(x["dataset"] == d for x in data)]
    ds_keys = []
    for d in present:
        lab = DATASETS[d][0]
        ms = sorted({PRETTY.get(x["model"], (x["model"],))[0] for x in data if x["dataset"] == d})
        ds_keys.append((f'{col("A")},"{lab}"', [lab, f"{len(ms)} model{'s' * (len(ms) > 1)}", DATASETS[d][2]]))
    H1, f1, l1 = table(9, "By dataset (all models pooled)", ds_keys, ["Dataset", "Models", "Data"])

    mk = sorted({(ORDER.index(x["dataset"]), x["dataset"], x["model"]) for x in data})
    m_keys = []
    for _, d, m in mk:
        lab = DATASETS[d][0]
        name, agent = PRETTY.get(m, (m, ""))
        m_keys.append((f'{col("A")},"{lab}",{col("B")},"{name}"', [lab, name, agent]))
    top2 = l1 + 4
    H2, f2, l2 = table(top2, "By dataset and model", m_keys, ["Dataset", "Model", "Agent"])
    note = l2 + 2
    lb.merge_cells(start_row=note, start_column=1, end_row=note, end_column=13)
    lb.cell(note, 1, "Gain = runbrief accuracy minus MLflow MCP accuracy. \"x fewer\" / \"x faster\" = MLflow MCP value "
                     "divided by runbrief value. Small samples per row (see 'questions'); pooled numbers are more "
                     "reliable. See Methodology.").font = f(9, color=INK2, italic=True)

    def bars(title, c_rb, c_mc, yfmt, ymin=None, ymax=None, log=False, unit=None):
        ch = BarChart(); ch.type = "col"; ch.grouping = "clustered"; ch.title = title; ch.style = 2
        ch.gapWidth, ch.overlap = 70, -8
        for c, color in ((c_rb, RB), (c_mc, MC)):
            ch.add_data(Reference(lb, min_col=c, min_row=H1, max_row=l1), titles_from_data=True)
            s = ch.series[-1]
            s.graphicalProperties.solidFill = color
            s.graphicalProperties.line.solidFill = "FFFFFF"
            s.dLbls = DataLabelList(); s.dLbls.showVal = True
            s.dLbls.showSerName = s.dLbls.showCatName = s.dLbls.showLegendKey = False
            s.dLbls.numFmt = yfmt
        ch.set_categories(Reference(lb, min_col=1, min_row=f1, max_row=l1))
        ch.y_axis.number_format = yfmt
        ch.y_axis.majorGridlines.spPr = GraphicalProperties(ln=LineProperties(solidFill="EAECF0"))
        if ymin is not None: ch.y_axis.scaling.min = ymin
        if ymax is not None: ch.y_axis.scaling.max = ymax
        if unit: ch.y_axis.majorUnit = unit
        if log: ch.y_axis.scaling.logBase = 10
        ch.legend.position = "b"; ch.legend.overlay = False
        ch.roundedCorners = False
        ch.x_axis.delete = False; ch.y_axis.delete = False
        ch.height, ch.width = 8.5, 24
        return ch

    top = note + 2
    lb.add_chart(bars("Accuracy by dataset", 4, 5, "0%", 0, 1, unit=0.25), f"A{top}")
    lb.add_chart(bars("Tokens per question (log scale, lower is better)", 7, 8, TOKFMT, 1000, 400000, log=True),
                 f"A{top + 18}")
    lb.add_chart(bars("Seconds per question (log scale, lower is better)", 10, 11, '0"s"', 1, 1000, log=True),
                 f"A{top + 36}")
    lb.page_setup.orientation = "landscape"
    lb.page_setup.fitToWidth, lb.page_setup.fitToHeight = 1, 0
    lb.sheet_properties.pageSetUpPr.fitToPage = True

    # ----------------------------------------------------------- Datasets
    ds = wb.create_sheet("Datasets")
    ds.sheet_view.showGridLines = False
    header(ds, 1, ["Dataset", "What it is", "Real or simulated"])
    for i, d in enumerate(present, 2):
        lab, desc, kind = DATASETS[d]
        for c, v in enumerate([lab, desc, kind], 1):
            cell = ds.cell(i, c, v)
            cell.font = f(bold=c == 1)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = Border(bottom=THIN)
    widths(ds, [26, 95, 26])

    # ----------------------------------------------------------- Methodology
    me = wb.create_sheet("Methodology")
    me.sheet_view.showGridLines = False
    header(me, 1, ["Topic", "Detail"])
    notes = [
        ("Goal", "Measure whether AI agents answer questions about many MLflow runs more accurately, with fewer "
                 "tokens and faster, using runbrief instead of MLflow's MCP server, on kinds of MLflow data runbrief "
                 "was not designed around."),
        ("Setup", "Each model answered each question twice: once with only runbrief's MCP server, once with only "
                  "MLflow's MCP server (experiments and runs tools). No shell, file or web access."),
        ("Questions", "LCBench: 6 hand-written questions. Other datasets: 12 questions each, generated from the MLflow "
                      "data itself (best run by a named metric, top-k, failures and their causes, comparisons, "
                      "counts by status, studies and trials, notes, parameter effects). Questions always name the "
                      "metric and its direction, so neither server is helped by guessing."),
        ("Grading", "Automatic, against answers computed from MLflow and the generators' records, never from "
                    "runbrief's own summaries."),
        ("Tokens", "Total tokens used to answer one question (input including cached context, plus output), as "
                   "reported by each agent. Agents count differently: compare servers within a model."),
        ("Time", "Wall-clock seconds from question to answer. Limits: 300 s per answer on the new datasets for "
                 "both servers. LCBench: 90-110 s for runbrief, 110-300 s for MLflow MCP, which favours MLflow MCP."),
        ("Versions", "Only the current runbrief is scored. Runs made with earlier runbrief versions, and runs where "
                     "the server code and its summaries came from different versions, are excluded."),
        ("Models", "Codex models (GPT-6 Luna, GPT-5.6 Luna, GPT-6.1 Sol, GPT-6.2 Sol) ran at low reasoning effort on "
                   "the new datasets, and at their default effort on LCBench. Same settings for both servers."),
        ("Simulated data", "The vision-language dataset has simulated metric values (real MLflow logging); "
                           "it tests the shape and scale of such runs, not real VLM training."),
        ("Sample size", "Each row in 'By dataset and model' has 6-12 questions; one question changes a row by 8-17 "
                        "points. Pooled rows and tiles are more reliable."),
    ]
    for i, (t, d) in enumerate(notes, 2):
        me.cell(i, 1, t).font = f(bold=True)
        me.cell(i, 2, d).font = f()
        me.cell(i, 2).alignment = Alignment(wrap_text=True, vertical="top")
        me.cell(i, 1).alignment = Alignment(vertical="top")
    widths(me, [16, 110])

    wb.active = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return n_models, len(present), len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "runbrief_benchmark.xlsx"))
    a = ap.parse_args()
    m, d, n = build(Path(a.out))
    print(f"{m} models, {d} datasets, {n} question pairs -> {a.out}")


if __name__ == "__main__":
    main()
