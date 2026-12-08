"""Export evaluation results to Excel and PDF."""

import io
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.ttfonts import TTFError
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#1d1d1f")
MUTED = colors.HexColor("#86868b")
PRIMARY = colors.HexColor("#0066cc")
HAIRLINE = colors.HexColor("#e0e0e0")
PARCHMENT = colors.HexColor("#f5f5f7")

_FONT_REGISTERED = False


def _register_korean_font() -> str:
    global _FONT_REGISTERED
    font_name = "ExportFont"
    if _FONT_REGISTERED:
        return font_name

    candidates = [
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    ]
    for path in candidates:
        if not Path(path).exists():
            continue
        try:
            pdfmetrics.registerFont(TTFont(font_name, path))
            _FONT_REGISTERED = True
            return font_name
        except (TTFError, OSError):
            continue

    _FONT_REGISTERED = True
    return "Helvetica"


def build_export_rows(result: dict) -> list[dict]:
    level_label = result.get("learner_level_label") or result.get("learner_level") or ""
    rows = []
    for item in result["items"]:
        rows.append({
            "강의명": result["lecture_name"],
            "학습자 수준": level_label,
            "항목 코드": item["code"],
            "항목명": item["name"],
            "가중치": item["weight_pct"],
            "점수 (1~5)": item["score"] if item["score"] is not None else "-",
            "가중 점수": item["weighted_score"] if item["weighted_score"] is not None else "-",
            "평가 근거": item["reason"],
        })
    rows.append({
        "강의명": result["lecture_name"],
        "학습자 수준": level_label,
        "항목 코드": "총점",
        "항목명": result["grade"],
        "가중치": "100%",
        "점수 (1~5)": "",
        "가중 점수": result["total_score"],
        "평가 근거": "",
    })
    return rows


def _pdf_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def generate_excel_bytes(result: dict) -> bytes:
    df = pd.DataFrame(build_export_rows(result))
    buffer = io.BytesIO()
    df.to_excel(buffer, index=False, engine="openpyxl")
    buffer.seek(0)
    return buffer.getvalue()


def generate_pdf_bytes(result: dict) -> bytes:
    font = _register_korean_font()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=f"{result['lecture_name']} 평가 결과",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "Title",
        parent=styles["Normal"],
        fontName=font,
        fontSize=22,
        leading=28,
        textColor=INK,
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontName=font,
        fontSize=11,
        leading=16,
        textColor=MUTED,
        spaceAfter=16,
    )
    section_style = ParagraphStyle(
        "Section",
        parent=styles["Normal"],
        fontName=font,
        fontSize=14,
        leading=20,
        textColor=INK,
        spaceBefore=14,
        spaceAfter=8,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName=font,
        fontSize=10,
        leading=15,
        textColor=INK,
        spaceAfter=6,
    )
    item_title_style = ParagraphStyle(
        "ItemTitle",
        parent=styles["Normal"],
        fontName=font,
        fontSize=11,
        leading=15,
        textColor=INK,
        spaceAfter=4,
    )

    story = []
    story.append(Paragraph(_pdf_escape(result["lecture_name"]), title_style))

    meta_parts = [f"총점 {result['total_score']:.2f}", result["grade"]]
    if result.get("learner_level_label"):
        meta_parts.append(result["learner_level_label"])
    if result.get("has_original"):
        meta_parts.append(f"원본 {result['original_chars']:,}자")
    else:
        meta_parts.append("단독 평가")
    meta_parts.append(f"강의 {result['lecture_chars']:,}자")
    story.append(Paragraph(_pdf_escape(" · ".join(meta_parts)), subtitle_style))

    summary_data = [["항목", "점수", "가중치"]]
    for item in result["items"]:
        summary_data.append([
            f"{item['code']} {item['name']}",
            str(item["score"] if item["score"] is not None else "-"),
            item["weight_pct"],
        ])
    summary_table = Table(summary_data, colWidths=[95 * mm, 20 * mm, 25 * mm])
    summary_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, HAIRLINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PARCHMENT]),
        ("GRID", (0, 0), (-1, -1), 0.25, HAIRLINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 10))

    categories = {
        "A": "내용 품질",
        "B": "표현 품질",
        "C": "학습 설계 품질",
        "D": "형식 및 구조 품질",
    }
    for cat, cat_name in categories.items():
        items = [i for i in result["items"] if i["category"] == cat]
        if not items:
            continue
        story.append(Paragraph(_pdf_escape(f"{cat}. {cat_name}"), section_style))
        for item in items:
            story.append(Paragraph(
                _pdf_escape(f"{item['code']} {item['name']} — {item['score']}점 ({item['weight_pct']})"),
                item_title_style,
            ))
            story.append(Paragraph(_pdf_escape(item["reason"]), body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def safe_filename(lecture_name: str, ext: str) -> str:
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in lecture_name[:40])
    return f"result_{safe or 'lecture'}.{ext}"
