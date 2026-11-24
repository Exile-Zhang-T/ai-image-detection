from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "presentation" / "CV_Team17_Presentation_Script_and_QA_v5.md"
OUTPUT = ROOT / "presentation" / "out" / "CV_Team17_Presentation_Script_and_QA_v5.pdf"
FONT_PATH = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")

NAVY = colors.HexColor("#10233A")
MUTED = colors.HexColor("#5B6B7C")
ACCENT = colors.HexColor("#C0392B")
BLUE = colors.HexColor("#2E6FA7")
RULE = colors.HexColor("#D7DEE6")
LIGHT = colors.HexColor("#F2F5F8")
WHITE = colors.white


def inline_markup(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(
        r"`([^`]+)`",
        r'<font color="#2E6FA7">\1</font>',
        text,
    )
    return text


def parse_table(lines: list[str], widths: list[float], style: ParagraphStyle) -> Table:
    rows: list[list[Paragraph]] = []
    header_style = ParagraphStyle(
        "TableHead",
        parent=style,
        textColor=WHITE,
        fontName="ArialUnicode",
    )
    for idx, line in enumerate(lines):
        if idx == 1 and re.fullmatch(r"\|?[\s:|-]+\|?", line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        paragraph_style = header_style if idx == 0 else style
        rows.append([Paragraph(inline_markup(cell), paragraph_style) for cell in cells])

    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                ("FONTNAME", (0, 0), (-1, -1), "ArialUnicode"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("LEADING", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.35, RULE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT]),
            ]
        )
    )
    return table


def add_page(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 16 * mm, 192 * mm, 16 * mm)
    canvas.setFont("ArialUnicode", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "Team 17  |  MAIE5421 / ARIN5201  |  CV Final Project")
    canvas.drawRightString(192 * mm, 10 * mm, f"{doc.page}")
    canvas.restoreState()


def build_story(markdown: str, styles):
    lines = markdown.splitlines()
    story = []
    i = 0
    rule_count = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        stripped = raw.strip()
        if not stripped:
            story.append(Spacer(1, 3.2 * mm))
            i += 1
            continue
        if stripped == "<!-- pagebreak -->":
            story.append(PageBreak())
            i += 1
            continue
        if stripped == "---":
            rule_count += 1
            if rule_count == 1:
                story.append(PageBreak())
            else:
                story.append(HRFlowable(width="100%", thickness=0.7, color=RULE, spaceBefore=6, spaceAfter=6))
            i += 1
            continue
        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            col_count = len([c for c in table_lines[0].strip().strip("|").split("|")])
            if col_count == 5:
                widths = [20 * mm, 34 * mm, 24 * mm, 96 * mm]
                if "时间" in table_lines[0]:
                    widths = [25 * mm, 37 * mm, 26 * mm, 86 * mm]
            elif col_count == 3:
                widths = [72 * mm, 45 * mm, 55 * mm]
            elif col_count == 4:
                widths = [42 * mm, 33 * mm, 46 * mm, 51 * mm]
            else:
                widths = [172 * mm / max(col_count, 1)] * col_count
            story.append(parse_table(table_lines, widths, styles["TableText"]))
            story.append(Spacer(1, 3 * mm))
            continue
        if stripped.startswith("# "):
            story.append(Paragraph(inline_markup(stripped[2:]), styles["TitleCN"]))
            story.append(Spacer(1, 4 * mm))
        elif stripped.startswith("## "):
            story.append(Paragraph(inline_markup(stripped[3:]), styles["H1CN"]))
            story.append(Spacer(1, 2.2 * mm))
        elif stripped.startswith("### "):
            story.append(Paragraph(inline_markup(stripped[4:]), styles["H2CN"]))
            story.append(Spacer(1, 1.8 * mm))
        elif stripped.startswith("- "):
            story.append(Paragraph("• " + inline_markup(stripped[2:]), styles["BulletCN"]))
        elif re.match(r"^\d+\.\s", stripped):
            story.append(Paragraph(inline_markup(stripped), styles["NumberCN"]))
        elif stripped.startswith("**Q") and stripped.endswith("**"):
            story.append(Paragraph(inline_markup(stripped), styles["QuestionCN"]))
        elif stripped.startswith("A："):
            story.append(Paragraph(inline_markup(stripped), styles["AnswerCN"]))
        else:
            story.append(Paragraph(inline_markup(stripped), styles["BodyCN"]))
        i += 1
    return story


def main() -> None:
    if not FONT_PATH.exists():
        raise FileNotFoundError(FONT_PATH)

    pdfmetrics.registerFont(TTFont("ArialUnicode", str(FONT_PATH)))
    base = getSampleStyleSheet()
    styles = {
        "TitleCN": ParagraphStyle(
            "TitleCN",
            parent=base["Title"],
            fontName="ArialUnicode",
            fontSize=25,
            leading=33,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=9,
        ),
        "H1CN": ParagraphStyle(
            "H1CN",
            parent=base["Heading1"],
            fontName="ArialUnicode",
            fontSize=16,
            leading=22,
            textColor=NAVY,
            spaceBefore=10,
            spaceAfter=5,
        ),
        "H2CN": ParagraphStyle(
            "H2CN",
            parent=base["Heading2"],
            fontName="ArialUnicode",
            fontSize=11.5,
            leading=16,
            textColor=BLUE,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "BodyCN": ParagraphStyle(
            "BodyCN",
            parent=base["BodyText"],
            fontName="ArialUnicode",
            fontSize=9.5,
            leading=15,
            textColor=colors.HexColor("#263849"),
            spaceAfter=3,
        ),
        "BulletCN": ParagraphStyle(
            "BulletCN",
            parent=base["BodyText"],
            fontName="ArialUnicode",
            fontSize=9.3,
            leading=14.5,
            leftIndent=10,
            firstLineIndent=-7,
            textColor=colors.HexColor("#263849"),
            spaceAfter=1.6,
        ),
        "NumberCN": ParagraphStyle(
            "NumberCN",
            parent=base["BodyText"],
            fontName="ArialUnicode",
            fontSize=9.3,
            leading=14.5,
            leftIndent=14,
            firstLineIndent=-10,
            textColor=colors.HexColor("#263849"),
            spaceAfter=1.6,
        ),
        "QuestionCN": ParagraphStyle(
            "QuestionCN",
            parent=base["BodyText"],
            fontName="ArialUnicode",
            fontSize=9.3,
            leading=14,
            textColor=NAVY,
            backColor=LIGHT,
            borderColor=RULE,
            borderWidth=0.4,
            borderPadding=(5, 7, 5, 7),
            spaceBefore=4,
            spaceAfter=2,
        ),
        "AnswerCN": ParagraphStyle(
            "AnswerCN",
            parent=base["BodyText"],
            fontName="ArialUnicode",
            fontSize=9.1,
            leading=14,
            textColor=colors.HexColor("#263849"),
            leftIndent=10,
            spaceAfter=4,
        ),
        "TableText": ParagraphStyle(
            "TableText",
            parent=base["BodyText"],
            fontName="ArialUnicode",
            fontSize=7.6,
            leading=9.6,
            textColor=colors.HexColor("#263849"),
        ),
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=20 * mm,
        title="Team 17 Presentation Script and Q&A",
        author="Team 17",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=add_page)])
    story = build_story(SOURCE.read_text(encoding="utf-8"), styles)
    doc.build(story)
    print(OUTPUT)


if __name__ == "__main__":
    main()
