"""Render ``docs/capstone_report.md`` into a formatted PDF.

A small Markdown -> PDF converter built on ReportLab, mirroring ``build_docx.py``:
cover page, headings, tables, fenced code, images, lists and page numbers.
Rebuild with::

    uv run python docs/build_pdf.py
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    XPreformatted,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "capstone_report.md"
TARGET = ROOT / "docs" / "Campus_Attendance_Capstone_Report.pdf"

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for alias, filename in (
    ("DejaVu", "DejaVuSans.ttf"),
    ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
    ("DejaVu-Italic", "DejaVuSans-Oblique.ttf"),
    ("DejaVuMono", "DejaVuSansMono.ttf"),
):
    pdfmetrics.registerFont(TTFont(alias, str(FONT_DIR / filename)))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Italic")

NAVY = colors.HexColor("#042148")
BLUE = colors.HexColor("#0070C0")
GREY = colors.HexColor("#667085")
PALE = colors.HexColor("#E8EEF7")
CODE_BG = colors.HexColor("#F4F6FA")

INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`|\*[^*]+?\*|\[[^\]]+\]\([^)]+\))")


def _style(name: str, **kwargs) -> ParagraphStyle:
    defaults = dict(fontName="DejaVu", fontSize=10, leading=14.2, textColor=colors.black)
    defaults.update(kwargs)
    return ParagraphStyle(name, **defaults)


BODY = _style("body", spaceAfter=6)
H1 = _style("h1", fontName="DejaVu-Bold", fontSize=19, leading=24, textColor=NAVY, spaceBefore=6, spaceAfter=10)
H2 = _style("h2", fontName="DejaVu-Bold", fontSize=14.5, leading=19, textColor=NAVY, spaceBefore=12, spaceAfter=6)
H3 = _style("h3", fontName="DejaVu-Bold", fontSize=11.5, leading=16, textColor=BLUE, spaceBefore=10, spaceAfter=4)
H4 = _style("h4", fontName="DejaVu-Bold", fontSize=10.5, leading=14, textColor=GREY, spaceBefore=8, spaceAfter=4)
BULLET = _style("bullet", leftIndent=14, bulletIndent=3, spaceAfter=3)
QUOTE = _style("quote", leftIndent=16, textColor=GREY, fontName="DejaVu-Italic", spaceAfter=6)
CELL = _style("cell", fontSize=8.3, leading=11)
CELL_HEAD = _style("cell-head", fontName="DejaVu-Bold", fontSize=8.3, leading=11, textColor=NAVY)
CODE = _style(
    "code", fontName="DejaVuMono", fontSize=7.8, leading=10.5,
    backColor=CODE_BG, borderPadding=7, leftIndent=6, spaceBefore=4, spaceAfter=9,
)
COVER_KICKER = _style("cover-kicker", fontName="DejaVu-Bold", fontSize=11, textColor=BLUE, alignment=TA_CENTER)
COVER_TITLE = _style("cover-title", fontName="DejaVu-Bold", fontSize=31, leading=38, textColor=NAVY, alignment=TA_CENTER)
COVER_SUB = _style("cover-sub", fontSize=14, textColor=GREY, alignment=TA_CENTER)
COVER_NOTE = _style("cover-note", fontName="DejaVu-Italic", fontSize=9.5, textColor=GREY, alignment=TA_CENTER)


def _esc(text: str) -> str:
    return html.escape(text, quote=False)


def inline(text: str) -> str:
    """Translate a limited Markdown inline syntax to ReportLab markup."""
    out: list[str] = []
    for token in INLINE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            out.append(f"<b>{inline(token[2:-2])}</b>")
        elif token.startswith("`") and token.endswith("`"):
            out.append(f'<font face="DejaVuMono" size="9" color="#9A3E1F">{_esc(token[1:-1])}</font>')
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            out.append(f"<i>{_esc(token[1:-1])}</i>")
        elif token.startswith("[") and "](" in token:
            label, url = token[1:-1].split("](", 1)
            out.append(f'<link href="{_esc(url)}"><u><font color="#0070C0">{_esc(label)}</font></u></link>')
        else:
            out.append(_esc(token))
    return "".join(out)


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("DejaVu", 8)
    canvas.setFillColor(GREY)
    canvas.drawCentredString(A4[0] / 2, 1.05 * cm, f"Campus Attendance capstone  |  page {doc.page}")
    canvas.restoreState()


def _cover(story: list) -> None:
    meta = {
        "Course": "AML001 - Data Handling, Visualization & Feature Engineering",
        "Student": "user Kindo",
        "Project": "Campus attendance intelligence",
        "Repository": "github.com/gurnoorkaur-sudo/campus-attendance-intelligence",
        "Data": "100% synthetic (seed 42)",
        "Date": "November 2026",
    }
    for _ in range(3):
        story.append(Spacer(1, 0.9 * cm))
    story.append(Paragraph("AML001  ·  CAPSTONE PROJECT", COVER_KICKER))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Campus Attendance Intelligence", COVER_TITLE))
    story.append(Paragraph("Student Attendance-Risk Early Warning System", COVER_SUB))
    story.append(Spacer(1, 0.9 * cm))
    table = Table([[Paragraph(f"<b>{_esc(k)}</b>", CELL), Paragraph(_esc(v), CELL)] for k, v in meta.items()],
                  colWidths=[3.6 * cm, 12.4 * cm])
    table.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#D0D5DD")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(table)
    story.append(Spacer(1, 0.7 * cm))
    story.append(Paragraph(
        "All datasets in this project are synthetic and generated from a fixed seed. "
        "No real student, institution or attendance records are used.", COVER_NOTE))
    story.append(PageBreak())


def _table(rows: list[list[str]]) -> Table:
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    weights = [max(len(row[i]) for row in rows) or 1 for i in range(width)]
    total = sum(weights)
    available = 17 * cm
    col_widths = [max(1.9 * cm, available * w / total) for w in weights]
    factor = min(1.0, available / sum(col_widths))
    col_widths = [w * factor for w in col_widths]

    data = [[Paragraph(inline(cell), CELL_HEAD if i == 0 else CELL) for cell in row]
            for i, row in enumerate(rows)]
    table = Table(data, colWidths=col_widths, repeatRows=1, hAlign="CENTER")
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C2D0")),
        ("BACKGROUND", (0, 0), (-1, 0), PALE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFBFD")]),
    ]))
    return table


def convert(source: Path = SOURCE, target: Path = TARGET) -> Path:
    lines = source.read_text(encoding="utf-8").splitlines()
    doc = SimpleDocTemplate(
        str(target), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=1.8 * cm,
        title="Campus Attendance Capstone Report", author="user Kindo",
    )
    story: list = []
    _cover(story)

    index = 0
    in_code = False
    code_lines: list[str] = []
    table_rows: list[list[str]] = []
    seen_h1 = False

    def flush_table() -> None:
        nonlocal table_rows
        if table_rows:
            story.append(_table(table_rows))
            story.append(Spacer(1, 5))
            table_rows = []

    while index < len(lines):
        line = lines[index].rstrip()

        if line.startswith("```"):
            if in_code:
                story.append(XPreformatted(_esc("\n".join(code_lines)), CODE))
                code_lines = []
                in_code = False
            else:
                flush_table()
                in_code = True
            index += 1
            continue

        if in_code:
            code_lines.append(line)
            index += 1
            continue

        if line.startswith("|") and line.endswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):
                index += 1
                continue
            table_rows.append(cells)
            index += 1
            continue
        flush_table()

        stripped = line.strip()
        if not stripped:
            index += 1
            continue

        if stripped == "---":
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#D0D5DD")))
            story.append(Spacer(1, 6))
            index += 1
            continue

        match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if match:
            caption, relative = match.groups()
            path = (source.parent / relative).resolve()
            if path.exists():
                picture = Image(str(path))
                scale = min((16.8 * cm) / picture.imageWidth, (9.5 * cm) / picture.imageHeight, 1.0)
                picture.drawWidth = picture.imageWidth * scale
                picture.drawHeight = picture.imageHeight * scale
                picture.hAlign = "CENTER"
                story.append(picture)
                story.append(Paragraph(_esc(caption), COVER_NOTE))
                story.append(Spacer(1, 8))
            index += 1
            continue

        heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            if level == 1:
                if seen_h1:
                    story.append(PageBreak())
                seen_h1 = True
                style = H1
            else:
                style = {2: H2, 3: H3, 4: H4}[level]
            story.append(Paragraph(inline(heading.group(2)), style))
            index += 1
            continue

        if stripped.startswith(">"):
            story.append(Paragraph(inline(stripped.lstrip("> ").strip()), QUOTE))
            index += 1
            continue

        bullet = re.match(r"^[-*+]\s+(.*)$", stripped)
        if bullet:
            story.append(Paragraph(inline(bullet.group(1)), BULLET, bulletText="•"))
            index += 1
            continue

        numbered = re.match(r"^(\d+)[.)]\s+(.*)$", stripped)
        if numbered:
            story.append(Paragraph(inline(numbered.group(2)), BULLET, bulletText=f"{numbered.group(1)}."))
            index += 1
            continue

        story.append(Paragraph(inline(stripped), BODY))
        index += 1

    flush_table()
    if in_code and code_lines:
        story.append(XPreformatted(_esc("\n".join(code_lines)), CODE))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return target


if __name__ == "__main__":
    if not SOURCE.exists():
        sys.exit(f"Missing report source: {SOURCE}")
    destination = convert()
    print(f"wrote {destination} ({destination.stat().st_size / 1024:.0f} KB)")
