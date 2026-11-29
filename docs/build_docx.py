"""Render ``docs/capstone_report.md`` into a formatted Word document.

A tiny Markdown -> DOCX converter tailored to the report: headings, paragraphs,
bullet/numbered lists, pipe tables, fenced code blocks, block quotes, inline
bold/italic/code and embedded images with captions. Keeping it local means the
document can be rebuilt from source with one command and no pandoc install.

Usage::

    uv run python docs/build_docx.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "capstone_report.md"
TARGET = ROOT / "docs" / "Campus_Attendance_Capstone_Report.docx"

NAVY = RGBColor(0x04, 0x21, 0x48)
BLUE = RGBColor(0x00, 0x70, 0xC0)
GREY = RGBColor(0x66, 0x70, 0x85)

INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`|\*[^*]+?\*|\[[^\]]+\]\([^)]+\))")


def _shade(cell, hex_color: str) -> None:
    element = OxmlElement("w:shd")
    element.set(qn("w:val"), "clear")
    element.set(qn("w:color"), "auto")
    element.set(qn("w:fill"), hex_color)
    cell._tc.get_or_add_tcPr().append(element)


def _add_runs(paragraph, text: str) -> None:
    """Parse a subset of inline Markdown into formatted runs."""
    for token in INLINE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0x9A, 0x3E, 0x1F)
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        elif token.startswith("[") and "](" in token:
            label, url = token[1:-1].split("](", 1)
            run = paragraph.add_run(label)
            run.font.color.rgb = BLUE
            run.underline = True
        else:
            paragraph.add_run(token)


def _add_page_number_footer(section) -> None:
    paragraph = section.footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Campus Attendance capstone  |  page ")
    run.font.size = Pt(8)
    run.font.color.rgb = GREY
    field_begin = OxmlElement("w:fldChar")
    field_begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = "PAGE"
    field_end = OxmlElement("w:fldChar")
    field_end.set(qn("w:fldCharType"), "end")
    run._r.append(field_begin)
    run._r.append(instruction)
    run._r.append(field_end)


def _style_document(document: Document) -> None:
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.12

    for name, size, color in (
        ("Heading 1", 20, NAVY),
        ("Heading 2", 14.5, NAVY),
        ("Heading 3", 12, BLUE),
        ("Heading 4", 11, GREY),
    ):
        style = document.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True

    section = document.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)
    _add_page_number_footer(section)


def _cover(document: Document, title: str, subtitle: str, meta: dict[str, str]) -> None:
    for _ in range(3):
        document.add_paragraph()
    heading = document.add_paragraph()
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = heading.add_run("AML001  ·  CAPSTONE PROJECT")
    run.font.size = Pt(11)
    run.font.bold = True
    run.font.color.rgb = BLUE
    run.font.name = "Calibri"

    title_paragraph = document.add_paragraph()
    title_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_paragraph.add_run(title)
    title_run.font.size = Pt(30)
    title_run.font.bold = True
    title_run.font.color.rgb = NAVY

    subtitle_paragraph = document.add_paragraph()
    subtitle_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle_paragraph.add_run(subtitle)
    subtitle_run.font.size = Pt(14)
    subtitle_run.font.color.rgb = GREY

    document.add_paragraph()
    table = document.add_table(rows=0, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for key, value in meta.items():
        cells = table.add_row().cells
        cells[0].text = key
        cells[1].text = value
        for paragraph in cells[0].paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(10)
        for paragraph in cells[1].paragraphs:
            for run in paragraph.runs:
                run.font.size = Pt(10)

    document.add_paragraph()
    note = document.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = note.add_run(
        "All datasets in this project are generated locally for demonstration purposes. "
        "No real student, institution or attendance records are used."
    )
    run.italic = True
    run.font.size = Pt(9.5)
    run.font.color.rgb = GREY

    document.add_page_break()


def _table(document: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    width = max(len(row) for row in rows)
    table = document.add_table(rows=0, cols=width)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, row in enumerate(rows):
        cells = table.add_row().cells
        for column in range(width):
            text = row[column] if column < len(row) else ""
            paragraph = cells[column].paragraphs[0]
            _add_runs(paragraph, text)
            for run in paragraph.runs:
                run.font.size = Pt(9)
                if index == 0:
                    run.bold = True
            if index == 0:
                _shade(cells[column], "E8EEF7")
    document.add_paragraph().paragraph_format.space_after = Pt(2)


def _code(document: Document, lines: list[str]) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.18)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph_format = paragraph.paragraph_format
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:fill"), "F4F6FA")
    paragraph._p.get_or_add_pPr().append(shading)
    run = paragraph.add_run("\n".join(lines))
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)


def _image(document: Document, target: Path, caption: str) -> None:
    if not target.exists():
        document.add_paragraph(f"[missing image: {target}]")
        return
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(target), width=Inches(6.2))
    if caption:
        label = document.add_paragraph()
        label.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = label.add_run(caption)
        run.italic = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = GREY


def convert(source: Path = SOURCE, target: Path = TARGET) -> Path:
    text = source.read_text(encoding="utf-8")
    lines = text.splitlines()

    title = "Campus Attendance Intelligence"
    subtitle = "Student Attendance-Risk Early Warning System"
    meta = {
        "Course": "AML001 - Data Handling, Visualization & Feature Engineering",
        "Student": "Gurnoor Kaur",
        "Project": "Campus attendance intelligence",
        "Repository": "github.com/gurnoorkaur-sudo/campus-attendance-intelligence",
        "Date": "November 2026",
    }

    document = Document()
    document.core_properties.author = "Gurnoor Kaur"
    document.core_properties.title = title
    _style_document(document)
    _cover(document, title, subtitle, meta)

    index = 0
    in_code = False
    code_lines: list[str] = []
    table_rows: list[list[str]] = []

    def flush_table() -> None:
        nonlocal table_rows
        if table_rows:
            _table(document, table_rows)
            table_rows = []

    while index < len(lines):
        line = lines[index].rstrip()

        if line.startswith("```"):
            if in_code:
                _code(document, code_lines)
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
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.space_before = Pt(2)
            paragraph.paragraph_format.space_after = Pt(6)
            border = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:color"), "D0D5DD")
            border.append(bottom)
            paragraph._p.get_or_add_pPr().append(border)
            index += 1
            continue

        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image_match:
            caption, relative = image_match.groups()
            _image(document, (source.parent / relative).resolve(), caption)
            index += 1
            continue

        heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            content = heading.group(2)
            if level == 1:
                document.add_page_break()
            paragraph = document.add_heading(level=level)
            _add_runs(paragraph, content)
            index += 1
            continue

        if stripped.startswith(">"):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.left_indent = Inches(0.25)
            run = paragraph.add_run(stripped.lstrip("> ").strip())
            run.italic = True
            run.font.color.rgb = GREY
            index += 1
            continue

        bullet = re.match(r"^[-*+]\s+(.*)$", stripped)
        if bullet:
            paragraph = document.add_paragraph(style="List Bullet")
            _add_runs(paragraph, bullet.group(1))
            index += 1
            continue

        numbered = re.match(r"^\d+[.)]\s+(.*)$", stripped)
        if numbered:
            paragraph = document.add_paragraph(style="List Number")
            _add_runs(paragraph, numbered.group(1))
            index += 1
            continue

        paragraph = document.add_paragraph()
        _add_runs(paragraph, stripped)
        index += 1

    flush_table()
    if in_code and code_lines:
        _code(document, code_lines)

    target.parent.mkdir(parents=True, exist_ok=True)
    document.save(target)
    return target


if __name__ == "__main__":
    if not SOURCE.exists():
        sys.exit(f"Missing report source: {SOURCE}")
    destination = convert()
    print(f"wrote {destination} ({destination.stat().st_size / 1024:.0f} KB)")
