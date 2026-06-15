"""
exporter.py — PDF & Word Report Generator
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Generates professional downloadable reports from the analysis.

PDF: ReportLab-based, charcoal + gold theme
Word: python-docx-based, matching the OEL report style
"""

import io
import re
import datetime
import pandas as pd
from pathlib import Path

# ── Word Export ───────────────────────────────────────────────────────────────
def export_word(
    dataset_name: str,
    df: "pd.DataFrame",
    profile,
    eda_narrative: list[str],
    health: dict,
    charts: list[dict],
    stats_results: list = None,
    global_narr: str = "",
) -> bytes:
    """Generate a Word .docx report. Returns bytes."""
    from docx import Document
    from docx.shared import Pt, RGBColor, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    CHARCOAL = RGBColor(0x1C, 0x1C, 0x1E)
    GOLD     = RGBColor(0xB8, 0x96, 0x3E)
    SLATE    = RGBColor(0x4A, 0x4A, 0x4A)
    GRAY     = RGBColor(0x88, 0x88, 0x88)

    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin    = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin   = Inches(1.15)
        section.right_margin  = Inches(1.15)

    def h1(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(text.upper())
        run.bold = True
        run.font.name = "Georgia"
        run.font.size = Pt(15)
        run.font.color.rgb = CHARCOAL
        # Gold bottom border via XML
        pPr = p._p.get_or_add_pPr()
        pBdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "12")
        bottom.set(qn("w:color"), "B8963E")
        pBdr.append(bottom)
        pPr.append(pBdr)
        doc.add_paragraph()
        return p

    def h2(text):
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Georgia"
        run.font.size = Pt(12)
        run.font.color.rgb = CHARCOAL
        return p

    def body(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(text)
        run.font.name = "Cambria"
        run.font.size = Pt(11)
        run.font.color.rgb = SLATE
        return p

    def bullet(text):
        p = doc.add_paragraph(style="List Bullet")
        run = p.add_run(text)
        run.font.name = "Cambria"
        run.font.size = Pt(11)
        run.font.color.rgb = SLATE

    def add_table(headers, rows, col_widths=None):
        table = doc.add_table(rows=1 + len(rows), cols=len(headers))
        table.style = "Table Grid"
        # Header
        hdr = table.rows[0]
        for i, h in enumerate(headers):
            cell = hdr.cells[i]
            cell.paragraphs[0].clear()
            run = cell.paragraphs[0].add_run(h)
            run.bold = True
            run.font.name = "Georgia"
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            from docx.oxml.ns import qn as _qn
            from docx.oxml import OxmlElement as _el
            tc   = cell._tc
            tcPr = tc.get_or_add_tcPr()
            shd  = _el("w:shd")
            shd.set(_qn("w:val"), "clear")
            shd.set(_qn("w:color"), "auto")
            shd.set(_qn("w:fill"), "1C1C1E")
            tcPr.append(shd)
        # Data rows
        for ri, row in enumerate(rows):
            tr = table.rows[ri + 1]
            fill = "F5F0E8" if ri % 2 == 0 else "FAFAF8"
            for ci, val in enumerate(row):
                cell = tr.cells[ci]
                cell.paragraphs[0].clear()
                run = cell.paragraphs[0].add_run(str(val))
                run.font.name = "Cambria"
                run.font.size = Pt(10)
                run.font.color.rgb = SLATE
                from docx.oxml.ns import qn as _qn
                from docx.oxml import OxmlElement as _el
                tc   = cell._tc
                tcPr = tc.get_or_add_tcPr()
                shd  = _el("w:shd")
                shd.set(_qn("w:val"), "clear")
                shd.set(_qn("w:color"), "auto")
                shd.set(_qn("w:fill"), fill)
                tcPr.append(shd)
        doc.add_paragraph()

    # ── Cover ─────────────────────────────────────────────────────────────────
    cover = doc.add_paragraph()
    cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cover.add_run("DataLens Analytics Report")
    r.bold = True; r.font.name = "Georgia"; r.font.size = Pt(24); r.font.color.rgb = CHARCOAL

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = sub.add_run(f"Dataset: {dataset_name}  ·  Generated: {datetime.date.today()}")
    rs.font.name = "Cambria"; rs.font.size = Pt(12); rs.font.color.rgb = GOLD

    doc.add_paragraph()

    # ── 1. Dataset Overview ────────────────────────────────────────────────────
    h1("1. Dataset Overview")
    add_table(
        ["Property", "Value"],
        [
            ["File Name",      dataset_name],
            ["Rows",           f"{df.shape[0]:,}"],
            ["Columns",        str(df.shape[1])],
            ["Numeric Cols",   str(len(profile.numeric_cols))],
            ["Categorical Cols",str(len(profile.categorical_cols))],
            ["Datetime Cols",  str(len(profile.datetime_cols))],
            ["Has Geospatial", "Yes" if profile.has_geospatial else "No"],
            ["Has Text",       "Yes" if profile.has_text else "No"],
            ["Data Quality",   f"{health.get('Total', 0)}/100 — {health.get('Grade', '')}"],
        ]
    )

    # ── 2. EDA Narrative ──────────────────────────────────────────────────────
    h1("2. Key Observations")
    for point in eda_narrative:
        clean = re.sub(r"\*+", "", point)
        bullet(clean)
    doc.add_paragraph()

    # ── 3. Global Narrative ───────────────────────────────────────────────────
    if global_narr:
        h1("3. Executive Summary")
        for para in global_narr.split("\n\n"):
            clean = re.sub(r"\*+", "", para).strip()
            if clean:
                body(clean)
        doc.add_paragraph()

    # ── 4. Visualizations & Insights ─────────────────────────────────────────
    h1("4. Visualization Insights")
    charts_with = [c for c in charts if c.get("insight")]
    if charts_with:
        for i, chart in enumerate(charts_with, 1):
            h2(f"{i}. {chart['meta']['title']}")
            clean = re.sub(r"\*+|💡|⚡|🤖", "", chart["insight"]).strip()
            body(clean)
    else:
        body("Generate insights in the app to include them in this report.")
    doc.add_paragraph()

    # ── 5. Statistical Tests ──────────────────────────────────────────────────
    if stats_results:
        h1("5. Statistical Tests")
        add_table(
            ["Test", "Columns", "Statistic", "p-value", "Significant", "Interpretation"],
            [
                [r.test_name, " × ".join(r.columns),
                 str(r.statistic), str(r.p_value),
                 "Yes" if r.significant else "No",
                 re.sub(r"`|\*+", "", r.interpretation)[:120]]
                for r in stats_results
            ]
        )

    # ── 6. Decision Summary ───────────────────────────────────────────────────
    h1("6. Decision Summary")
    decisions = []
    for c in charts:
        if c.get("insight"):
            for line in c["insight"].split("\n"):
                if "decision:" in line.lower():
                    d = re.sub(r"\*+|💡", "", line).replace("Decision:", "").strip()
                    if d:
                        decisions.append((c["meta"]["title"], d))
                    break

    if decisions:
        add_table(
            ["Chart", "Recommended Decision"],
            [[title, dec] for title, dec in decisions]
        )
    else:
        body("Generate insights in the app to populate this section.")

    doc.add_paragraph()
    footer_p = doc.add_paragraph()
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = footer_p.add_run(f"DataLens Analytics  ·  AIN-375L OEL  ·  {datetime.date.today()}")
    fr.font.size = Pt(9); fr.font.color.rgb = GRAY; fr.italic = True

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ── PDF Export ────────────────────────────────────────────────────────────────
def export_pdf(
    dataset_name: str,
    df: "pd.DataFrame",
    profile,
    eda_narrative: list[str],
    health: dict,
    charts: list[dict],
    stats_results: list = None,
    global_narr: str = "",
) -> bytes:
    """Generate a PDF report. Returns bytes."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, HRFlowable, PageBreak)
        from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
    except ImportError:
        return b""

    CHARCOAL_RL = colors.HexColor("#1C1C1E")
    GOLD_RL     = colors.HexColor("#B8963E")
    SLATE_RL    = colors.HexColor("#4A4A4A")
    LIGHT_RL    = colors.HexColor("#FAFAF8")
    GOLD_LIGHT  = colors.HexColor("#F5E6C8")

    buf  = io.BytesIO()
    doc  = SimpleDocTemplate(buf, pagesize=A4,
                              leftMargin=2.2*cm, rightMargin=2.2*cm,
                              topMargin=2.2*cm, bottomMargin=2.2*cm)
    styles = getSampleStyleSheet()

    S_TITLE  = ParagraphStyle("Title2",  fontName="Times-Bold",   fontSize=22,
                               textColor=CHARCOAL_RL, alignment=TA_CENTER, spaceAfter=6)
    S_SUB    = ParagraphStyle("Sub",     fontName="Times-Italic", fontSize=12,
                               textColor=GOLD_RL,     alignment=TA_CENTER, spaceAfter=20)
    S_H1     = ParagraphStyle("H1",      fontName="Times-Bold",   fontSize=13,
                               textColor=CHARCOAL_RL, spaceBefore=18, spaceAfter=6,
                               borderPadding=(0,0,4,0))
    S_H2     = ParagraphStyle("H2",      fontName="Times-Bold",   fontSize=11,
                               textColor=CHARCOAL_RL, spaceBefore=10, spaceAfter=4)
    S_BODY   = ParagraphStyle("Body2",   fontName="Times-Roman",  fontSize=10,
                               textColor=SLATE_RL,    leading=15, alignment=TA_JUSTIFY,
                               spaceAfter=6)
    S_BULLET = ParagraphStyle("Bullet2", fontName="Times-Roman",  fontSize=10,
                               textColor=SLATE_RL,    leading=14, leftIndent=16,
                               spaceAfter=4)

    def h1(text):
        return [
            HRFlowable(width="100%", thickness=0.5, color=GOLD_RL, spaceAfter=4),
            Paragraph(text.upper(), S_H1),
            HRFlowable(width="100%", thickness=2,   color=GOLD_RL, spaceAfter=10),
        ]

    def tbl(headers, rows):
        data = [headers] + rows
        col_w = (A4[0] - 4.4*cm) / len(headers)
        t = Table(data, colWidths=[col_w]*len(headers), repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND",  (0,0), (-1,0),  CHARCOAL_RL),
            ("TEXTCOLOR",   (0,0), (-1,0),  colors.white),
            ("FONTNAME",    (0,0), (-1,0),  "Times-Bold"),
            ("FONTSIZE",    (0,0), (-1,-1), 9),
            ("FONTNAME",    (0,1), (-1,-1), "Times-Roman"),
            ("TEXTCOLOR",   (0,1), (-1,-1), SLATE_RL),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[LIGHT_RL, GOLD_LIGHT]),
            ("GRID",        (0,0), (-1,-1), 0.4, colors.HexColor("#D4C9B0")),
            ("TOPPADDING",  (0,0), (-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1), 5),
            ("LEFTPADDING", (0,0), (-1,-1), 6),
            ("RIGHTPADDING",(0,0), (-1,-1), 6),
            ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ]))
        return t

    story = []

    # Cover
    story += [
        Spacer(1, 2*cm),
        Paragraph("DataLens Analytics Report", S_TITLE),
        Paragraph(f"Dataset: {dataset_name}  ·  {datetime.date.today()}", S_SUB),
        HRFlowable(width="100%", thickness=3, color=GOLD_RL, spaceAfter=30),
    ]

    # 1. Overview
    story += h1("1. Dataset Overview")
    story.append(tbl(
        ["Property", "Value"],
        [
            ["File", dataset_name],
            ["Rows", f"{df.shape[0]:,}"],
            ["Columns", str(df.shape[1])],
            ["Numeric Columns", str(len(profile.numeric_cols))],
            ["Categorical Columns", str(len(profile.categorical_cols))],
            ["Datetime Columns", str(len(profile.datetime_cols))],
            ["Data Quality Score", f"{health.get('Total',0)}/100 — {health.get('Grade','')}"],
        ]
    ))
    story.append(Spacer(1, 0.4*cm))

    # 2. Observations
    story += h1("2. Key Observations")
    for point in eda_narrative:
        clean = re.sub(r"\*+", "", point)
        story.append(Paragraph(f"• {clean}", S_BULLET))
    story.append(Spacer(1, 0.3*cm))

    # 3. Executive summary
    if global_narr:
        story += h1("3. Executive Summary")
        for para in global_narr.split("\n\n"):
            clean = re.sub(r"\*+", "", para).strip()
            if clean:
                story.append(Paragraph(clean, S_BODY))

    # 4. Insights
    story += h1("4. Visualization Insights")
    charts_with = [c for c in charts if c.get("insight")]
    for i, chart in enumerate(charts_with, 1):
        story.append(Paragraph(f"{i}. {chart['meta']['title']}", S_H2))
        clean = re.sub(r"\*+|💡|⚡|🤖", "", chart["insight"]).strip()
        story.append(Paragraph(clean, S_BODY))

    # 5. Stats
    if stats_results:
        story += h1("5. Statistical Tests")
        story.append(tbl(
            ["Test", "Columns", "p-value", "Sig.", "Interpretation"],
            [
                [r.test_name, " × ".join(r.columns), str(r.p_value),
                 "Yes" if r.significant else "No",
                 re.sub(r"`|\*+", "", r.interpretation)[:100]]
                for r in stats_results
            ]
        ))

    # 6. Decisions
    story += h1("6. Decision Summary")
    decisions = []
    for c in charts:
        if c.get("insight"):
            for line in c["insight"].split("\n"):
                if "decision:" in line.lower():
                    d = re.sub(r"\*+|💡", "", line).replace("Decision:", "").strip()
                    if d:
                        decisions.append([c["meta"]["title"], d])
                    break
    if decisions:
        story.append(tbl(["Chart", "Recommended Decision"], decisions))
    else:
        story.append(Paragraph("Generate insights in the app to populate this section.", S_BODY))

    story.append(Spacer(1, 1*cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=GOLD_RL))
    story.append(Paragraph(
        f"DataLens Analytics  ·  AIN-375L OEL  ·  {datetime.date.today()}",
        ParagraphStyle("Footer", fontName="Times-Italic", fontSize=8,
                       textColor=colors.grey, alignment=TA_CENTER, spaceBefore=6)
    ))

    doc.build(story)
    return buf.getvalue()


# ── CSV export of cleaned data ────────────────────────────────────────────────
def export_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")
