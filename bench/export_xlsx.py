"""Export benchmark results to an Excel leaderboard with live formulas.

Usage: uv run --with openpyxl python -m bench.export_xlsx [--tags leaderboard ...] [--out PATH]

Sheets: Leaderboard (per model, formulas over Results), Stats (per arm, paired wins, per category),
Paired (runbrief vs official on the same question), Results (one row per cell), Notes.
Re-run whenever new results land; everything is recomputed from the JSONL files.
"""
import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

from bench.report import compare_versions, load as load_report
from bench.run import rate_limited

RESULTS = Path(__file__).parent / "results"
ARMS = ["runbrief", "official"]
FONT = "Arial"
# dataviz reference palette, categorical slots 1-2 (validated: CVD dE 26.6, normal dE 35.2).
# Orange is <3:1 on white, so every bar carries a printed value label.
RB, OFF = "257DE0", "F47230"
INK, INK2, RULE, BAND, TILE = "191919", "666666", "D0D5DD", "F7F8FA", "F2F4F7"
HDR_FILL = PatternFill("solid", start_color=TILE)
SUB_FILL = HDR_FILL
TAG_CELL = "$C$9"
THIN = Side(style="thin", color="BFBFBF")


def load(tags):
    rows = []
    for tag in tags:
        # <tag>.jsonl plus per-harness shards <tag>__<harness>.jsonl written by parallel runs;
        # a cell (its `key`) is counted once even if it was also merged into <tag>.jsonl.
        files = [RESULTS / f"{tag}.jsonl"] + sorted(RESULTS.glob(f"{tag}__*.jsonl"))
        records = {}
        for file in files:
            if file.is_file():
                for line in file.read_text().splitlines():
                    if line.strip():
                        record = json.loads(line)
                        records[record["key"]] = record
        for r in records.values():
            arm = "runbrief" if r["arm"] == "ours" else r["arm"]
            if arm not in ARMS:
                continue
            limited = r.get("rate_limited")
            if limited is None:
                limited = r.get("is_error") and rate_limited(r.get("final_text") or "")
            if limited:
                continue
            g = r.get("grade") or {}
            t = r.get("tokens") or {}
            err = json.dumps(r.get("error")) if r.get("error") else ""
            overflow = int(bool(r.get("context_overflow")) or any(
                s in err for s in ("ContextOverflow", "maximum context length", "context_length")))
            rows.append(dict(
                tag=tag, source_tag=tag, dataset=r.get("dataset", "lcbench"),
                cell=r["key"].split("|", 1)[1], harness=r.get("cli", ""), model=r.get("model", ""), agent=r["agent"], arm=arm,
                qid=r["qid"], category=r.get("category", ""), correct=int(bool(g.get("correct"))),
                score=float(g.get("score") or 0), tok_in=t.get("input", 0) or 0,
                tok_uncached=t.get("input_uncached", 0) or 0, tok_out=t.get("output", 0) or 0,
                tok_total=t.get("total", 0) or 0, tool_calls=r.get("tool_calls") or 0,
                wall_s=r.get("wall_s") or 0, cost=r.get("cost_usd") or 0, overflow=overflow,
                error=int(bool(r.get("error") or r.get("is_error"))), timeout=int(bool(r.get("timeout"))),
                isolation="NOT GUARANTEED" if r.get("isolation_violations") else "ok",
                answer=str(r.get("answer") or "")[:200], gold=str(r.get("gold") or "")[:200]))
    return rows


def attach_official_baseline(rows):
    v1 = "leaderboard"
    v2 = "runbrief_v2"
    # v2 compares runbrief v2 against the saved official result for the same model + question.
    # It does not require a v1 runbrief result: the v1 server no longer exists, so a v1 gap
    # (e.g. a provider-quota failure) could never be filled and would silently drop the question.
    after = {r["cell"] for r in rows if r["tag"] == v2 and r["arm"] == "runbrief"}
    official = {r["cell"]: r for r in rows if r["tag"] == v1 and r["arm"] == "official"}
    paired = after & official.keys()
    if not paired:
        return rows
    return [
        r for r in rows if r["tag"] != v2 or (r["cell"] in paired and r["arm"] == "runbrief")
    ] + [dict(r, tag=v2) for cell, r in official.items() if cell in paired]


def style_header(ws, row, ncols, fill=HDR_FILL, color=INK):
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = Font(name=FONT, bold=True, color=color)
        cell.fill = fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(bottom=Side(style="medium", color=INK2))


def body_font(ws):
    for row in ws.iter_rows():
        for cell in row:
            if cell.font is None or cell.font.name != FONT:
                cell.font = Font(name=FONT, bold=cell.font.bold if cell.font else False,
                                 color=cell.font.color if cell.font else None,
                                 italic=cell.font.italic if cell.font else False)


def widths(ws, w):
    for i, x in enumerate(w, 1):
        ws.column_dimensions[get_column_letter(i)].width = x


def build(rows, out: Path, tag: str, unscored_note=""):
    wb = Workbook()

    # ---------------- Results (raw, one row per cell) ----------------
    res = wb.active
    res.title = "Results"
    cols = ["tag", "dataset", "harness", "model", "agent", "arm", "qid", "category", "correct", "score",
            "tokens_in", "tokens_in_uncached", "tokens_out", "tokens_total", "tool_calls", "wall_s",
            "cost_usd", "context_overflow", "error", "timeout", "isolation", "answer", "gold", "source_tag"]
    res.append(cols)
    style_header(res, 1, len(cols))
    for r in sorted(rows, key=lambda r: (r["tag"], r["agent"], r["qid"], r["arm"])):
        res.append([r["tag"], r["dataset"], r["harness"], r["model"], r["agent"], r["arm"], r["qid"], r["category"],
                    r["correct"], r["score"], r["tok_in"], r["tok_uncached"], r["tok_out"], r["tok_total"],
                    r["tool_calls"], r["wall_s"], r["cost"], r["overflow"], r["error"], r["timeout"],
                    r["isolation"], r["answer"], r["gold"], r["source_tag"]])
    n = max(res.max_row, 2)
    for row in res.iter_rows(min_row=2, max_row=n):
        for c in (10,): row[c - 1].number_format = "0.00"
        for c in (11, 12, 13, 14): row[c - 1].number_format = "#,##0"
        row[15].number_format = "0.0"
        row[16].number_format = "$0.000"
    res.freeze_panes = "A2"
    res.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{n}"
    widths(res, [12, 18, 10, 34, 44, 10, 6, 10, 8, 7, 11, 11, 10, 11, 9, 8, 9, 9, 7, 8, 15, 40, 40, 20])

    def rng(col):  # absolute range over Results data for a column name
        L = get_column_letter(cols.index(col) + 1)
        return f"Results!${L}$2:${L}${n}"

    TAG, AGENT, ARM, QID, CAT, DATASET = (rng("tag"), rng("agent"), rng("arm"), rng("qid"),
                                          rng("category"), rng("dataset"))

    # ---------------- Leaderboard ----------------
    from openpyxl.chart.label import DataLabelList
    from openpyxl.formatting.rule import CellIsRule, DataBarRule, FormulaRule

    lb = wb.create_sheet("Leaderboard", 0)
    lb.sheet_view.showGridLines = False
    widths(lb, [6, 34, 17, 11, 11, 9, 12, 12, 11, 12, 9, 20])
    lb.merge_cells("A1:L1")
    lb["A1"] = "runbrief vs MLflow official MCP: model leaderboard"
    lb["A1"].font = Font(name=FONT, bold=True, size=18, color=INK)
    lb.merge_cells("A2:L2")
    lb["A2"] = ("Same agent, same questions: one arm uses runbrief's summary tools, the other MLflow's official "
                "MCP server. Accuracy = questions graded correct. Tokens = mean per question.")
    lb["A2"].font = Font(name=FONT, size=10, color=INK2)
    lb.row_dimensions[1].height = 30

    # KPI tiles: (first col, last col, label, formula, number format)
    tiles = [(1, 2, "Models tested", "=COUNT($D$13:$D$60)", "0"),
             (3, 4, "runbrief accuracy", "=Stats!$C$5", "0%"),
             (5, 6, "official accuracy", "=Stats!$C$6", "0%"),
             (7, 9, "Token ratio (official / runbrief)", "=IFERROR(Stats!$D$6/Stats!$D$5,\"\")", '0.0"x"'),
             (10, 12, "Context overflows (official)", "=Stats!$I$6", "0")]
    for c1, c2, label, f, fmt in tiles:
        for r in (4, 5, 6):
            lb.merge_cells(start_row=r, start_column=c1, end_row=r, end_column=c2) if r != 6 else None
        lb.cell(4, c1, label).font = Font(name=FONT, size=9, color=INK2)
        v = lb.cell(5, c1, f)
        v.font = Font(name=FONT, size=22, bold=True, color=INK)
        v.number_format = fmt
        for r in (4, 5):
            for c in range(c1, c2 + 1):
                cell = lb.cell(r, c)
                cell.fill = PatternFill("solid", start_color=TILE)
                cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        for c in range(c1, c2 + 1):  # thin accent rule under the tile
            lb.cell(5, c).border = Border(bottom=Side(style="thin", color=RULE))
    lb.row_dimensions[4].height = 18
    lb.row_dimensions[5].height = 36

    lb["A9"] = "Benchmark version"
    lb["A9"].font = Font(name=FONT, size=10, color=INK2)
    lb.merge_cells("A9:B9")
    lb["C9"] = tag
    versions = sorted({r["tag"] for r in rows})
    choices = DataValidation(type="list", formula1='"' + ','.join(versions) + '"',
                             showErrorMessage=True)
    choices.error = "Select a benchmark version from the list."
    lb.add_data_validation(choices)
    choices.add("C9")
    lb["C9"].font = Font(name=FONT, bold=True, color="0000FF")
    lb["C9"].fill = PatternFill("solid", start_color="FFF7CC")
    lb["C9"].border = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
    lb["C9"].comment = Comment("leaderboard is Runbrief v1. runbrief_v2 ranks all scored "
                               "v2 models against their matching official results.", "runbrief")
    lb["E9"] = "Choose a version to update the scores and charts"
    lb["E9"].font = Font(name=FONT, size=9, italic=True, color=INK2)

    # two-row grouped header
    G, H = 11, 12
    groups = [(1, 3, ""), (4, 6, "Accuracy"), (7, 9, "Tokens per question"), (10, 11, "Reliability"), (12, 12, "")]
    for c1, c2, label in groups:
        if c2 > c1:
            lb.merge_cells(start_row=G, start_column=c1, end_row=G, end_column=c2)
        cell = lb.cell(G, c1, label)
        cell.font = Font(name=FONT, bold=True, size=10, color=INK)
        cell.alignment = Alignment(horizontal="center")
        for c in range(c1, c2 + 1):
            lb.cell(G, c).border = Border(bottom=Side(style="thin", color=RULE)) if label else Border()
    sub = ["#", "Model", "Harness", "runbrief", "official", "gain", "runbrief", "official", "ratio",
           "official\noverflows", "errors +\ntimeouts", "Isolation"]
    for i, h in enumerate(sub, 1):
        lb.cell(H, i, h)
    style_header(lb, H, len(sub))
    lb.row_dimensions[H].height = 32
    for c in (4, 7):   # series identity: a colored rule under the column, text stays ink
        lb.cell(H, c).border = Border(bottom=Side(style="thick", color=RB))
    for c in (5, 8):
        lb.cell(H, c).border = Border(bottom=Side(style="thick", color=OFF))
    lb.cell(H, 2).alignment = Alignment(horizontal="left", vertical="center")

    tested = {}
    for row in rows:
        models = tested.setdefault(row["tag"], {})
        runs = models.setdefault(row["agent"], [])
        if row["arm"] == "runbrief":
            runs.append(row)

    def ranking(runs):
        if not runs:
            return (0, 0)
        return (-sum(r["correct"] for r in runs) / len(runs),
                sum(r["tok_total"] for r in runs) / len(runs))

    first = H + 1
    model_count = max((len(models) for models in tested.values()), default=0)
    last = max(first + model_count - 1, first)
    lookup_col = 14
    last_lookup = get_column_letter(lookup_col + len(versions) - 1)
    first_lookup = get_column_letter(lookup_col)
    for col, version in enumerate(versions, lookup_col):
        lb.cell(H, col, version)
        models = tested[version]
        ranked = sorted(models, key=lambda agent: (not models[agent], *ranking(models[agent]), agent))
        for i in range(model_count):
            lb.cell(first + i, col, ranked[i] if i < len(ranked) else '=""')
        lb.column_dimensions[get_column_letter(col)].hidden = True

    T = TAG_CELL
    for i in range(model_count):
        rr = first + i
        crit = lambda arm: f'{TAG},{T},{AGENT},$M{rr},{ARM},"{arm}"'
        lb.cell(rr, 13, f'=IFERROR(INDEX(${first_lookup}${first}:${last_lookup}${last},{i + 1},'
                        f'MATCH({T},${first_lookup}${H}:${last_lookup}${H},0)),"")')
        lb.cell(rr, 1, f'=IF(D{rr}="","",RANK(D{rr},$D${first}:$D${last},0))')
        lb.cell(rr, 2, f'=IFERROR(MID($M{rr},FIND(":",$M{rr})+1,LEN($M{rr})),"")')
        lb.cell(rr, 3, f'=IFERROR(LEFT($M{rr},FIND(":",$M{rr})-1),"")')
        lb.cell(rr, 4, f'=IFERROR(AVERAGEIFS({rng("correct")},{crit("runbrief")}),"")')
        lb.cell(rr, 5, f'=IFERROR(AVERAGEIFS({rng("correct")},{crit("official")}),"")')
        lb.cell(rr, 6, f'=IF(OR(D{rr}="",E{rr}=""),"",D{rr}-E{rr})')
        lb.cell(rr, 7, f'=IFERROR(AVERAGEIFS({rng("tokens_total")},{crit("runbrief")}),"")')
        lb.cell(rr, 8, f'=IFERROR(AVERAGEIFS({rng("tokens_total")},{crit("official")}),"")')
        lb.cell(rr, 9, f'=IFERROR(H{rr}/G{rr},"")')
        lb.cell(rr, 10, f'=IF($M{rr}="","",SUMIFS({rng("context_overflow")},{crit("official")}))')
        lb.cell(rr, 11, f'=IF($M{rr}="","",SUMIFS({rng("error")},{TAG},{T},{AGENT},$M{rr})+SUMIFS({rng("timeout")},{TAG},{T},{AGENT},$M{rr}))')
        lb.cell(rr, 12, f'=IF($M{rr}="","",IF(COUNTIFS({TAG},{T},{AGENT},$M{rr},{rng("isolation")},"NOT GUARANTEED")>0,"NOT GUARANTEED","ok"))')
        fmts = {4: "0%", 5: "0%", 6: '+0%;-0%;0%', 7: '[>=1000000]0.0,,"M";[>=1000]0,"K";0',
                8: '[>=1000000]0.0,,"M";[>=1000]0,"K";0', 9: '0.0"x"'}
        band = PatternFill("solid", start_color=BAND) if i % 2 else None
        for c in range(1, 13):
            cell = lb.cell(rr, c)
            cell.number_format = fmts.get(c, "General")
            cell.alignment = Alignment(horizontal="left" if c == 2 else "center", vertical="center")
            cell.border = Border(bottom=Side(style="thin", color="EAECF0"))
            if band:
                cell.fill = band
        lb.cell(rr, 2).font = Font(name=FONT, bold=True, color=INK)
        lb.cell(rr, 9).font = Font(name=FONT, bold=True, color=INK)
        lb.row_dimensions[rr].height = 22
    lb.column_dimensions["M"].hidden = True

    # conditional formats: data bars carry series identity; status colors only with a text value
    lb.conditional_formatting.add(f"D{first}:D{last}", DataBarRule(start_type="num", start_value=0, end_type="num", end_value=1, color=RB))
    lb.conditional_formatting.add(f"E{first}:E{last}", DataBarRule(start_type="num", start_value=0, end_type="num", end_value=1, color=OFF))
    lb.conditional_formatting.add(f"F{first}:F{last}", CellIsRule(operator="greaterThan", formula=["0"], font=Font(name=FONT, color="0A7D2C", bold=True)))
    lb.conditional_formatting.add(f"F{first}:F{last}", CellIsRule(operator="lessThan", formula=["0"], font=Font(name=FONT, color="C62828", bold=True)))
    lb.conditional_formatting.add(f"J{first}:J{last}", CellIsRule(operator="greaterThan", formula=["0"], fill=PatternFill("solid", start_color="FDECEA"), font=Font(name=FONT, color="C62828", bold=True)))
    lb.conditional_formatting.add(f"L{first}:L{last}", FormulaRule(formula=[f'L{first}="NOT GUARANTEED"'], fill=PatternFill("solid", start_color="FFF4E5"), font=Font(name=FONT, color="9A5B00", bold=True)))

    note = last + 2
    lb.cell(note, 1, "Sorted by Runbrief accuracy, then Runbrief tokens for the selected version. Gain = runbrief minus official accuracy. "
                     "Ratio above 1x means runbrief used fewer tokens.").font = Font(name=FONT, size=9, italic=True, color=INK2)
    if unscored_note:
        text = unscored_note.replace('"', '""')
        lb.cell(note + 1, 1, f'=IF(OR({TAG_CELL}="runbrief_v2",{TAG_CELL}="generic_v2"),"{text}","")').font = Font(
            name=FONT, size=9, italic=True, color=INK2)
    lb.freeze_panes = lb.cell(first, 1)
    lb.page_setup.orientation = "landscape"
    lb.page_setup.fitToWidth, lb.page_setup.fitToHeight = 1, 1
    lb.sheet_properties.pageSetUpPr.fitToPage = True

    def bars(sheet, header, end, title, cols, yfmt, ymin=None, ymax=None, log=False):
        ch = BarChart(); ch.type = "col"; ch.grouping = "clustered"
        ch.title = title; ch.style = 2
        ch.gapWidth, ch.overlap = 60, -8
        for col, color in zip(cols, (RB, OFF)):
            ch.add_data(Reference(sheet, min_col=col, min_row=header, max_row=end), titles_from_data=True)
            srs = ch.series[-1]
            srs.graphicalProperties.solidFill = color
            srs.graphicalProperties.line.solidFill = "FFFFFF"
            srs.dLbls = DataLabelList(); srs.dLbls.showVal = True
            srs.dLbls.showSerName = srs.dLbls.showCatName = srs.dLbls.showLegendKey = False
            srs.dLbls.numFmt = yfmt
        ch.set_categories(Reference(sheet, min_col=2, min_row=header + 1, max_row=end))
        ch.y_axis.number_format = yfmt
        from openpyxl.chart.shapes import GraphicalProperties
        from openpyxl.drawing.line import LineProperties
        ch.y_axis.majorGridlines.spPr = GraphicalProperties(ln=LineProperties(solidFill="EAECF0"))
        if not log:
            ch.y_axis.majorUnit = 0.25
        if ymin is not None: ch.y_axis.scaling.min = ymin
        if ymax is not None: ch.y_axis.scaling.max = ymax
        if log: ch.y_axis.scaling.logBase = 10
        ch.legend.position = "b"; ch.legend.overlay = False
        ch.roundedCorners = False
        ch.x_axis.delete = False; ch.y_axis.delete = False
        ch.height, ch.width = 10, 15.5
        return ch

    token_format = '[>=1000000]0.0,,"M";[>=1000]0,"K";0'
    if model_count:
        lb.add_chart(bars(lb, H, last, "Accuracy (runbrief vs official)", (4, 5), "0%", 0, 1),
                     f"A{note + 3}")
        lb.add_chart(bars(lb, H, last, "Tokens per question (log scale)", (7, 8), token_format,
                          1000, 1000000, log=True), f"G{note + 3}")

    # ---------------- Paired ----------------
    pr = wb.create_sheet("Paired", 1)
    phdr = ["tag", "agent", "qid", "category", "runbrief correct", "official correct", "winner",
            "runbrief tokens", "official tokens", "token ratio", "ln(ratio)", "dataset"]
    pr.append(phdr)
    style_header(pr, 1, len(phdr))
    keyset = {}
    for r in rows:
        keyset.setdefault((r["tag"], r["dataset"], r["agent"], r["qid"]), {})[r["arm"]] = r["category"]
    pairs = sorted((tg, agent, qid, v["runbrief"], dataset)
                   for (tg, dataset, agent, qid), v in keyset.items() if set(ARMS) <= set(v))
    for i, (tg, agent, qid, cat, dataset) in enumerate(pairs, start=2):
        c = lambda arm: f'{TAG},A{i},{DATASET},L{i},{AGENT},B{i},{QID},C{i},{ARM},"{arm}"'
        pr.append([tg, agent, qid, cat,
                   f"=AVERAGEIFS({rng('correct')},{c('runbrief')})",
                   f"=AVERAGEIFS({rng('correct')},{c('official')})",
                   f'=IF(E{i}>F{i},"runbrief",IF(E{i}<F{i},"official","tie"))',
                   f"=AVERAGEIFS({rng('tokens_total')},{c('runbrief')})",
                   f"=AVERAGEIFS({rng('tokens_total')},{c('official')})",
                   f"=IFERROR(I{i}/H{i},\"\")",
                   f"=IFERROR(LN(J{i}),\"\")", dataset])
        for col, fmt in {8: "#,##0", 9: "#,##0", 10: '0.0"x"', 11: "0.00"}.items():
            pr.cell(i, col).number_format = fmt
    pn = max(pr.max_row, 2)
    pr.freeze_panes = "A2"
    widths(pr, [12, 44, 6, 10, 10, 10, 10, 12, 12, 11, 9, 18])

    # ---------------- Stats ----------------
    st = wb.create_sheet("Stats", 1)
    st.sheet_view.showGridLines = False
    st["A1"] = "Stats for results tag:"; st["B1"] = "=Leaderboard!$C$9"
    st["A1"].font = Font(name=FONT, bold=True, size=13); st["B1"].font = Font(name=FONT, bold=True, size=13, color="008000")
    st["A3"] = "Per arm (all models)"; st["A3"].font = Font(name=FONT, bold=True)
    shdr = ["Arm", "Cells", "Accuracy", "Mean tokens", "Min tokens", "Max tokens", "Mean tool calls",
            "Mean time (s)", "Context overflows", "Errors", "Timeouts", "Cost (USD)"]
    for i, h in enumerate(shdr, 1):
        st.cell(4, i, h)
    style_header(st, 4, len(shdr))
    for j, arm in enumerate(ARMS, start=5):
        cr = f'{TAG},$B$1,{ARM},"{arm}"'
        vals = [arm, f"=COUNTIFS({cr})",
                f"=IFERROR(AVERAGEIFS({rng('correct')},{cr}),\"\")",
                f"=IFERROR(AVERAGEIFS({rng('tokens_total')},{cr}),\"\")",
                f"=_xlfn.MINIFS({rng('tokens_total')},{cr})",
                f"=_xlfn.MAXIFS({rng('tokens_total')},{cr})",
                f"=IFERROR(AVERAGEIFS({rng('tool_calls')},{cr}),\"\")",
                f"=IFERROR(AVERAGEIFS({rng('wall_s')},{cr}),\"\")",
                f"=SUMIFS({rng('context_overflow')},{cr})",
                f"=SUMIFS({rng('error')},{cr})", f"=SUMIFS({rng('timeout')},{cr})",
                f"=SUMIFS({rng('cost_usd')},{cr})"]
        for i, v in enumerate(vals, 1):
            st.cell(j, i, v)
        for col, fmt in {3: "0%", 4: "#,##0", 5: "#,##0", 6: "#,##0", 7: "0.0", 8: "0.0", 12: "$0.00"}.items():
            st.cell(j, col).number_format = fmt

    P = lambda L: f"Paired!${L}$2:${L}${pn}"
    st["A9"] = "Paired comparison (same model, same question, both arms)"; st["A9"].font = Font(name=FONT, bold=True)
    items = [("Question pairs", f'=COUNTIFS({P("A")},$B$1)', "0"),
             ("runbrief wins", f'=COUNTIFS({P("A")},$B$1,{P("G")},"runbrief")', "0"),
             ("official wins", f'=COUNTIFS({P("A")},$B$1,{P("G")},"official")', "0"),
             ("ties", f'=COUNTIFS({P("A")},$B$1,{P("G")},"tie")', "0"),
             ("Geometric-mean token ratio (official / runbrief)",
              f'=IFERROR(EXP(AVERAGEIFS({P("K")},{P("A")},$B$1)),"")', '0.0"x"'),
             ("Pairs where official used fewer tokens", f'=COUNTIFS({P("A")},$B$1,{P("J")},"<1")', "0")]
    for k, (label, f, fmt) in enumerate(items, start=10):
        st.cell(k, 1, label); st.cell(k, 2, f).number_format = fmt

    st["A18"] = "Accuracy by category"; st["A18"].font = Font(name=FONT, bold=True)
    for i, h in enumerate(["Category", "runbrief accuracy", "official accuracy", "runbrief cells", "official cells"], 1):
        st.cell(19, i, h)
    style_header(st, 19, 5)
    cats = sorted({r["category"] for r in rows if r["tag"] == tag}) or [""]
    for k, cat in enumerate(cats, start=20):
        st.cell(k, 1, cat)
        for col, arm in ((2, "runbrief"), (3, "official")):
            st.cell(k, col, f'=IFERROR(AVERAGEIFS({rng("correct")},{TAG},$B$1,{CAT},$A{k},{ARM},"{arm}"),"")').number_format = "0%"
            st.cell(k, col + 2, f'=COUNTIFS({TAG},$B$1,{CAT},$A{k},{ARM},"{arm}")')
    widths(st, [46, 14, 12, 12, 12, 12, 14, 12, 16, 8, 9, 11])

    wb.active = lb

    # ---------------- Notes ----------------
    nt = wb.create_sheet("Notes")
    notes = [
        ("What this is", "Head-to-head benchmark: the same agent and question answered with runbrief's MCP server vs MLflow's official MCP server (MLFLOW_MCP_TOOLS=experiments,runs)."),
        ("Dataset aggregation", "Leaderboard scores combine the matched questions from all datasets in the selected version. The Results and Paired sheets identify each dataset separately."),
        ("Data", "900 LCBench runs replayed into MLflow (6 experiments) with injected failures; questions auto-graded against gold answers (bench/questions.py)."),
        ("Source files", "bench/results/<tag>.jsonl, one JSON line per cell; transcripts in bench/results/transcripts/. Re-export: uv run --with openpyxl python -m bench.export_xlsx"),
        ("Tokens", "Per cell: input (including cached prompt tokens) + output, as reported by each CLI. Harnesses count differently, so compare arms within a model, not across harnesses."),
        ("Token ratio", "official mean tokens / runbrief mean tokens; above 1 means runbrief used fewer. The Stats sheet also gives the geometric mean over paired questions."),
        ("Context overflow", "Cells whose error mentions ContextOverflow / maximum context length. A cell can overflow and still be graded correct if the answer came first."),
        ("Isolation", "Each cell runs in an empty temp dir with throwaway DB copies and only the MCP server under test. 'NOT GUARANTEED' = the harness could read local files (e.g. an always-on shell)."),
        ("V2 model coverage", "The generic v2 leaderboard combines GPT-6 Luna and DeepSeek Runbrief reruns with saved matching official results. Results includes each dataset and source tag."),
        ("Official v2 baseline", "V2 rows sourced from leaderboard reuse the matching original official results. The Albert benchmark ran both servers."),
        ("Run names", "Runbrief v2 shows the MLflow run name in a separate leaderboard column alongside its alias."),
        ("Provider quota", "Quota failures are excluded from accuracy and mean tokens. The v2 leaderboard identifies unscored models."),
        ("Sample size", "Few questions per model, one repetition. Treat differences of one question as noise."),
    ]
    nt.append(["Topic", "Detail"]); style_header(nt, 1, 2)
    for t, d in notes:
        nt.append([t, d])
    for row in nt.iter_rows(min_row=2):
        row[0].font = Font(name=FONT, bold=True)
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    widths(nt, [18, 120])

    for ws in wb.worksheets:
        body_font(ws)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return len(rows), len(tested.get(tag, {})), len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["leaderboard", "runbrief_v2", "albert_mcp"])
    ap.add_argument("--show", help="initial tag shown on the Leaderboard sheet")
    ap.add_argument("--out", default=str(RESULTS / "leaderboard.xlsx"))
    a = ap.parse_args()
    unscored = []
    baseline, rerun = (RESULTS / f"{tag}.jsonl" for tag in ("leaderboard", "runbrief_v2"))
    if {"leaderboard", "runbrief_v2"} <= set(a.tags) and baseline.is_file() and rerun.is_file():
        comparison = compare_versions(load_report([baseline, rerun]), "leaderboard", "runbrief_v2")
        if not comparison.empty:
            limited = comparison[(comparison["paired cells"] == 0) & (comparison["v2 rate-limited"] > 0)]
            unscored.extend(f"{row.harness} {row.model} (provider quota)" for row in limited.itertuples())
    hosted = RESULTS / "opencode_free_isolated.jsonl"
    if "runbrief_v2" in a.tags and hosted.is_file():
        with hosted.open() as records:
            attempts = [json.loads(line) for line in records if line.strip()]
        unavailable = {r["agent"] for r in attempts} - {r["agent"] for r in attempts if r["tool_calls"]}
        if unavailable:
            unscored.append(f"{len(unavailable)} OpenCode-hosted free models (no MCP calls)")
    if "generic_v2" in a.tags:
        attempts = []
        for path in RESULTS.glob("generic_rerun_*.jsonl"):
            for line in path.read_text().splitlines():
                if line.strip():
                    record = json.loads(line)
                    if record.get("rate_limited"):
                        attempts.append(record.get("agent", "unknown"))
        if attempts:
            names = ", ".join(sorted(set(attempts)))
            unscored.append(f"{names} (Albert API daily token limit; attempts excluded)")
    unscored_note = "Unscored in v2: " + "; ".join(unscored) if unscored else ""

    rows = attach_official_baseline(load(a.tags))
    if {"runbrief_v2", "albert_mcp"} <= {r["tag"] for r in rows}:
        rows = [dict(r, tag="runbrief_v2") if r["tag"] == "albert_mcp" else r for r in rows]
    versions = {r["tag"] for r in rows}
    initial = a.show or ("runbrief_v2" if "runbrief_v2" in versions else a.tags[0])
    if initial == "albert_mcp" and initial not in versions and "runbrief_v2" in versions:
        initial = "runbrief_v2"
    n, m, p = build(rows, Path(a.out), initial, unscored_note)
    print(f"{n} cells, {m} models, {p} paired questions -> {a.out}")


if __name__ == "__main__":
    main()
