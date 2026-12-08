"""Customer-facing benchmark workbook: runbrief vs MLflow's MCP server (current version only).

Usage: uv run --with openpyxl python -m bench.export_customer_xlsx [--out PATH]

Sheets: Leaderboard (KPI tiles, ranked table, charts), Per question (the data every
formula reads), Questions, Methodology. No internal tags, file paths or debugging notes.
The internal multi-version workbook stays in bench/export_xlsx.py.
"""
import argparse
import json
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.drawing.line import LineProperties
from openpyxl.formatting.rule import CellIsRule, DataBarRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from bench.export_xlsx import attach_official_baseline, load

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FONT = "Arial"
# dataviz reference palette slots 1-2 (validated: CVD dE 26.6, normal dE 35.2); orange is
# under 3:1 on white, so every bar carries a printed value label.
RB, MC = "257DE0", "F47230"
INK, INK2, RULE, BAND, TILE = "191919", "666666", "D0D5DD", "F7F8FA", "F2F4F7"
THIN = Side(style="thin", color="EAECF0")
QIDS = ["q01", "q12", "q18", "q22", "q26", "q28"]

PRETTY = {  # model id -> (display name, agent / provider)
    "haiku": ("Claude Haiku", "Claude Code"),
    "gpt-6-luna": ("GPT-6 Luna", "Codex CLI"),
    "gpt-6.2-sol": ("GPT-6.2 Sol", "Codex CLI"),
    "albert/gemma-4-31b-it": ("Gemma 4 31B", "OpenCode (open weights)"),
    "albert/deepseek-v4-flash-0731": ("DeepSeek V4 Flash", "OpenCode (open weights)"),
    "albert/gpt-oss-120b": ("GPT-OSS 120B", "OpenCode (open weights)"),
    "albert/ministral-3-8b-instruct-2512": ("Ministral 3 8B", "OpenCode (open weights)"),
}
TOKFMT = '[>=1000000]0.0,,"M";[>=1000]0,"K";0'


def f(size=10, bold=False, color=INK, italic=False):
    return Font(name=FONT, size=size, bold=bold, color=color, italic=italic)


def widths(ws, w):
    for i, x in enumerate(w, 1):
        ws.column_dimensions[get_column_letter(i)].width = x


def header(ws, row, labels, start=1):
    for i, h in enumerate(labels, start):
        c = ws.cell(row, i, h)
        c.font = f(bold=True)
        c.fill = PatternFill("solid", start_color=TILE)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = Border(bottom=Side(style="medium", color=INK2))


def current_rows():
    rows = attach_official_baseline(load(["leaderboard", "runbrief_v2", "albert_mcp"]))
    rows = [dict(r, tag="runbrief_v2") if r["tag"] == "albert_mcp" else r for r in rows]
    return [r for r in rows if r["tag"] == "runbrief_v2" and r["qid"] in QIDS]


def build(out: Path):
    rows = current_rows()
    cells = {(r["model"], r["qid"], r["arm"]): r for r in rows}
    models = sorted({r["model"] for r in rows})
    questions = {q["id"]: q for q in json.load(open(HERE / "questions.json"))}

    wb = Workbook()

    # ------------------------------------------------------------ Per question (data)
    pq = wb.active
    pq.title = "Per question"
    pq.sheet_view.showGridLines = False
    cols = ["Model", "Agent", "Question", "Category",
            "runbrief correct", "MLflow MCP correct",
            "runbrief tokens", "MLflow MCP tokens",
            "runbrief time (s)", "MLflow MCP time (s)",
            "MLflow MCP timed out", "MLflow MCP context overflow"]
    header(pq, 1, cols)
    pq.row_dimensions[1].height = 32
    r_i = 2
    for m in models:
        name, agent = PRETTY.get(m, (m, ""))
        for q in QIDS:
            rb, mc = cells.get((m, q, "runbrief")), cells.get((m, q, "official"))
            if not (rb and mc):
                continue
            vals = [name, agent, q.upper(), questions[q]["category"],
                    rb["correct"], mc["correct"], rb["tok_total"], mc["tok_total"],
                    round(rb["wall_s"], 1), round(mc["wall_s"], 1), mc["timeout"], mc["overflow"]]
            for c, v in enumerate(vals, 1):
                cell = pq.cell(r_i, c, v)
                cell.font = f()
                cell.border = Border(bottom=THIN)
                cell.alignment = Alignment(horizontal="left" if c <= 2 else "center")
            for c in (7, 8):
                pq.cell(r_i, c).number_format = "#,##0"
            for c in (9, 10):
                pq.cell(r_i, c).number_format = "0.0"
            r_i += 1
    last_pq = r_i - 1
    pq.freeze_panes = "C2"
    pq.auto_filter.ref = f"A1:L{last_pq}"
    widths(pq, [20, 24, 10, 11, 11, 12, 12, 13, 12, 13, 12, 14])
    pq.conditional_formatting.add(f"E2:F{last_pq}", CellIsRule(operator="equal", formula=["0"],
                                  font=Font(name=FONT, color="C62828", bold=True)))

    def col(L):
        return f"'Per question'!${L}$2:${L}${last_pq}"

    MODEL = col("A")

    # ------------------------------------------------------------ Leaderboard
    lb = wb.create_sheet("Leaderboard", 0)
    lb.sheet_view.showGridLines = False
    widths(lb, [5, 20, 24, 11, 12, 9, 11, 12, 11, 11, 12, 11, 13, 4])
    lb.merge_cells("A1:M1")
    lb["A1"] = "runbrief vs MLflow MCP: agent benchmark"
    lb["A1"].font = f(20, True)
    lb.row_dimensions[1].height = 32
    lb.merge_cells("A2:M2")
    n_models = len(models)
    lb["A2"] = (f"{n_models} models answered the same 6 questions about 900 MLflow training runs, once with "
                f"runbrief's MCP server and once with MLflow's MCP server. Results as of {date.today():%d %B %Y}.")
    lb["A2"].font = f(10, color=INK2)

    PQ = "'Per question'!"
    tiles = [(1, 3, "runbrief accuracy", f"=AVERAGE({col('E')})", "0%"),
             (4, 6, "MLflow MCP accuracy", f"=AVERAGE({col('F')})", "0%"),
             (7, 9, "Tokens per question", f"=AVERAGE({col('H')})/AVERAGE({col('G')})", '0.0"x fewer"'),
             (10, 13, "Time per question", f"=AVERAGE({col('J')})/AVERAGE({col('I')})", '0.0"x faster"')]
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
        for c in range(c1, c2 + 1):
            lb.cell(5, c).border = Border(bottom=Side(style="thin", color=RULE))
    lb.row_dimensions[4].height = 18
    lb.row_dimensions[5].height = 38
    lb.merge_cells("A6:M6")
    lb["A6"] = ("Token and time ratios compare the average per question across all models "
                "(MLflow MCP average / runbrief average).")
    lb["A6"].font = f(9, color=INK2, italic=True)

    G, H = 8, 9
    groups = [(4, 6, "Accuracy"), (7, 9, "Tokens per question"), (10, 12, "Time per question")]
    for c1, c2, label in groups:
        lb.merge_cells(start_row=G, start_column=c1, end_row=G, end_column=c2)
        lb.cell(G, c1, label).font = f(bold=True)
        lb.cell(G, c1).alignment = Alignment(horizontal="center")
        for c in range(c1, c2 + 1):
            lb.cell(G, c).border = Border(bottom=Side(style="thin", color=RULE))
    sub = ["#", "Model", "Agent", "runbrief", "MLflow MCP", "gain",
           "runbrief", "MLflow MCP", "x fewer", "runbrief", "MLflow MCP", "x faster",
           "MLflow MCP\ntimeouts"]
    header(lb, H, sub)
    lb.row_dimensions[H].height = 32
    for c in (4, 7, 10):  # series identity: colored rule under the column; text stays ink
        lb.cell(H, c).border = Border(bottom=Side(style="thick", color=RB))
    for c in (5, 8, 11):
        lb.cell(H, c).border = Border(bottom=Side(style="thick", color=MC))
    for c in (2, 3):
        lb.cell(H, c).alignment = Alignment(horizontal="left", vertical="center")

    def mean(rs, k):
        return sum(x[k] for x in rs) / len(rs)

    def key(m):  # export-time order only; numbers in the sheet are formulas
        rb = [cells[(m, q, "runbrief")] for q in QIDS if (m, q, "runbrief") in cells]
        return (-mean(rb, "correct"), mean(rb, "tok_total"))

    ordered = sorted(models, key=key)
    first = H + 1
    last = first + len(ordered) - 1
    for i, m in enumerate(ordered):
        rr = first + i
        name, agent = PRETTY.get(m, (m, ""))
        crit = f"{MODEL},$B{rr}"
        vals = [f"=RANK(D{rr},$D${first}:$D${last},0)", name, agent,
                f"=AVERAGEIFS({col('E')},{crit})", f"=AVERAGEIFS({col('F')},{crit})", f"=D{rr}-E{rr}",
                f"=AVERAGEIFS({col('G')},{crit})", f"=AVERAGEIFS({col('H')},{crit})", f"=H{rr}/G{rr}",
                f"=AVERAGEIFS({col('I')},{crit})", f"=AVERAGEIFS({col('J')},{crit})", f"=K{rr}/J{rr}",
                f"=SUMIFS({col('K')},{crit})"]
        fmts = {4: "0%", 5: "0%", 6: '+0%;-0%;0%', 7: TOKFMT, 8: TOKFMT, 9: '0.0"x"',
                10: '0"s"', 11: '0"s"', 12: '0.0"x"', 13: "0"}
        for c, v in enumerate(vals, 1):
            cell = lb.cell(rr, c, v)
            cell.font = f(bold=c in (2, 9, 12))
            cell.number_format = fmts.get(c, "General")
            cell.alignment = Alignment(horizontal="left" if c in (2, 3) else "center", vertical="center")
            cell.border = Border(bottom=THIN)
            if i % 2:
                cell.fill = PatternFill("solid", start_color=BAND)
        lb.row_dimensions[rr].height = 22
    lb.conditional_formatting.add(f"D{first}:D{last}", DataBarRule(start_type="num", start_value=0,
                                  end_type="num", end_value=1, color=RB))
    lb.conditional_formatting.add(f"E{first}:E{last}", DataBarRule(start_type="num", start_value=0,
                                  end_type="num", end_value=1, color=MC))
    lb.conditional_formatting.add(f"F{first}:F{last}", CellIsRule(operator="greaterThan", formula=["0"],
                                  font=Font(name=FONT, color="0A7D2C", bold=True)))
    lb.conditional_formatting.add(f"F{first}:F{last}", CellIsRule(operator="lessThan", formula=["0"],
                                  font=Font(name=FONT, color="C62828", bold=True)))
    note = last + 2
    lb.merge_cells(start_row=note, start_column=1, end_row=note, end_column=13)
    lb.cell(note, 1, "Ranked by runbrief accuracy. Gain = runbrief accuracy minus MLflow MCP accuracy. "
                     "\"x fewer\" / \"x faster\" = MLflow MCP value divided by runbrief value for that model. "
                     "6 questions per model, one run each: see Methodology.").font = f(9, color=INK2, italic=True)

    def bars(title, c_rb, c_mc, yfmt, ymin=None, ymax=None, log=False, unit=None):
        ch = BarChart(); ch.type = "col"; ch.grouping = "clustered"
        ch.title = title; ch.style = 2
        ch.gapWidth, ch.overlap = 70, -8
        for c, color in ((c_rb, RB), (c_mc, MC)):
            ch.add_data(Reference(lb, min_col=c, min_row=H, max_row=last), titles_from_data=True)
            s = ch.series[-1]
            s.graphicalProperties.solidFill = color
            s.graphicalProperties.line.solidFill = "FFFFFF"
            s.dLbls = DataLabelList(); s.dLbls.showVal = True
            s.dLbls.showSerName = s.dLbls.showCatName = s.dLbls.showLegendKey = False
            s.dLbls.numFmt = yfmt
        ch.set_categories(Reference(lb, min_col=2, min_row=first, max_row=last))
        ch.y_axis.number_format = yfmt
        ch.y_axis.majorGridlines.spPr = GraphicalProperties(ln=LineProperties(solidFill="EAECF0"))
        if ymin is not None: ch.y_axis.scaling.min = ymin
        if ymax is not None: ch.y_axis.scaling.max = ymax
        if unit: ch.y_axis.majorUnit = unit
        if log: ch.y_axis.scaling.logBase = 10
        ch.legend.position = "b"; ch.legend.overlay = False
        ch.roundedCorners = False
        ch.x_axis.delete = False; ch.y_axis.delete = False
        ch.height, ch.width = 9, 24
        return ch

    top = note + 2
    lb.add_chart(bars("Accuracy", 4, 5, "0%", 0, 1, unit=0.25), f"A{top}")
    lb.add_chart(bars("Tokens per question (log scale, lower is better)", 7, 8, TOKFMT, 1000, 1000000, log=True),
                 f"A{top + 19}")
    lb.add_chart(bars("Seconds per question (log scale, lower is better)", 10, 11, '0"s"', 1, 1000, log=True),
                 f"A{top + 38}")
    lb.freeze_panes = lb.cell(first, 1)
    lb.page_setup.orientation = "landscape"
    lb.page_setup.fitToWidth, lb.page_setup.fitToHeight = 1, 0
    lb.sheet_properties.pageSetUpPr.fitToPage = True

    # ------------------------------------------------------------ Questions
    qs = wb.create_sheet("Questions")
    qs.sheet_view.showGridLines = False
    header(qs, 1, ["Question", "Category", "What the agent was asked", "What it tests"])
    tests = {"best": "Ranking runs by a metric", "diagnose": "Explaining one run's failure",
             "compare": "Comparing two runs", "tried": "Searching run notes for intent",
             "cross": "Aggregating across experiments", "failures": "Listing every failed run with its cause"}
    for i, q in enumerate(QIDS, 2):
        for c, v in enumerate([q.upper(), questions[q]["category"], questions[q]["question"],
                               tests.get(questions[q]["category"], "")], 1):
            cell = qs.cell(i, c, v)
            cell.font = f()
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = Border(bottom=THIN)
    widths(qs, [10, 11, 80, 34])

    # ------------------------------------------------------------ Methodology
    me = wb.create_sheet("Methodology")
    me.sheet_view.showGridLines = False
    header(me, 1, ["Topic", "Detail"])
    notes = [
        ("Goal", "Measure whether AI coding agents answer questions about many ML experiment runs more accurately, "
                 "with fewer tokens and faster, when they use runbrief instead of MLflow's MCP server."),
        ("Data", "900 training runs in MLflow across 6 experiments, replayed from the public LCBench learning-curve "
                 "benchmark, with realistic failures (out-of-memory, NaN divergence, time limits, stalled runs, crashes)."),
        ("Setup", "Each model answered each question twice: once with only runbrief's MCP server available, once with "
                  "only MLflow's MCP server (experiments and runs tools). No shell, file or web access in either case."),
        ("Agents", "Claude Code, Codex CLI and OpenCode. Open-weights models were served by an OpenAI-compatible endpoint."),
        ("Accuracy", "Share of questions answered correctly, graded automatically against known answers."),
        ("Tokens", "Total tokens the agent used to answer one question (input, including cached context, plus output), "
                   "as reported by each agent. Agents count tokens differently, so compare the two servers within a "
                   "model rather than across models."),
        ("Time", "Wall-clock seconds from the question to the final answer."),
        ("Time limits", "Claude Haiku, GPT-6 Luna, GPT-6.2 Sol and DeepSeek V4 Flash: 90 s per runbrief answer, "
                        "300 s per MLflow MCP answer, which favours MLflow MCP. Gemma 4 31B, GPT-OSS 120B and "
                        "Ministral 3 8B: 110 s for both; re-running the one MLflow MCP answer that hit this limit "
                        "with 300 s did not change its result."),
        ("Sample size", "6 questions per model, one run each. A one-question difference for a single model is within "
                        "normal run-to-run variation; the totals across all models are more reliable."),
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
    return len(models), last_pq - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "runbrief_benchmark.xlsx"))
    a = ap.parse_args()
    m, n = build(Path(a.out))
    print(f"{m} models, {n} question pairs -> {a.out}")


if __name__ == "__main__":
    main()
