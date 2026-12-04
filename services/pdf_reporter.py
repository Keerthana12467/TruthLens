"""PDF safety report generator using ReportLab.

Generates sanitized, in-memory PDF documents for saved analysis reports without
exposing local server paths, temporary storage details, or sensitive internals.
"""
import io
import logging
from typing import Dict
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from services.errors import ServiceError

log = logging.getLogger("truthlens.pdf")


class PDFReportError(ServiceError):
    pass


def _safe(value: object, fallback: str = "N/A") -> str:
    text = str(value).strip() if value is not None else ""
    return escape(text or fallback)


def generate_pdf_report(report: Dict[str, object]) -> bytes:
    """Build a PDF safety report from a sanitized analysis report dictionary."""
    if not isinstance(report, dict) or not report:
        raise PDFReportError(400, "invalid_report_data", "Report data is empty or invalid.")

    try:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm,
            title="TruthLens Voice Safety Report",
            author="TruthLens Voice Safety Intelligence",
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "TruthLensTitle",
            parent=styles["Title"],
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0f2537"),
            spaceAfter=4,
        )
        subtitle_style = ParagraphStyle(
            "TruthLensSubtitle",
            parent=styles["Normal"],
            fontSize=9.5,
            textColor=colors.HexColor("#4b5d73"),
            spaceAfter=12,
        )
        section_style = ParagraphStyle(
            "TruthLensSection",
            parent=styles["Heading2"],
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor("#0f3c5c"),
            spaceBefore=10,
            spaceAfter=4,
        )
        body_style = ParagraphStyle(
            "TruthLensBody",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor("#1d2939"),
        )
        notice_style = ParagraphStyle(
            "TruthLensNotice",
            parent=styles["Normal"],
            fontSize=9,
            leading=13,
            textColor=colors.HexColor("#7a4b00"),
            backColor=colors.HexColor("#fff8e6"),
            borderColor=colors.HexColor("#f0c36d"),
            borderWidth=0.6,
            borderPadding=7,
        )
        transcript_style = ParagraphStyle(
            "TruthLensTranscript",
            parent=styles["Normal"],
            fontSize=9,
            leading=13.5,
            textColor=colors.HexColor("#101828"),
            backColor=colors.HexColor("#f4f7fa"),
            borderColor=colors.HexColor("#d0d7de"),
            borderWidth=0.5,
            borderPadding=8,
        )

        story = [
            Paragraph("TruthLens — Voice Safety Intelligence Report", title_style),
            Paragraph(
                "Explainable voice-transcript screening summary (advisory only; not a definitive fraud verdict).",
                subtitle_style,
            ),
        ]

        is_demo = bool(report.get("is_demo_fallback", True))
        trained_real = bool(report.get("trained_on_real_dataset", False))
        if is_demo or not trained_real:
            story.append(
                Paragraph(
                    "<b>EXPERIMENTAL / DEMO ML NOTICE:</b> Machine-learning probability in this report "
                    "is produced by an experimental demo fallback model and does <b>not</b> represent "
                    "validated real-world accuracy.",
                    notice_style,
                )
            )
            story.append(Spacer(1, 8))

        breakdown = report.get("score_breakdown") or {}
        if not isinstance(breakdown, dict):
            breakdown = {}

        meta_rows = [
            ["Report ID", _safe(report.get("id"), "Unsaved"), "Created (UTC)", _safe(report.get("created_at"))],
            ["Filename", _safe(report.get("filename"), "recording"), "Language", _safe(report.get("language"), "auto")],
            ["Risk Score", f"{int(report.get('risk_score', 0))} / 100", "Risk Level", _safe(report.get("risk_level"), "UNCERTAIN")],
            ["Classification", _safe(report.get("classification"), "uncertain"), "Confidence", _safe(report.get("confidence"), "low")],
            [
                "NLP Score",
                f"{int(breakdown.get('nlp_score', 0))} / 100",
                "ML Signal",
                f"{round(float(report.get('ml_probability', 0.0)) * 100, 1)}% ({'experimental demo' if is_demo else 'trained dataset'})",
            ],
        ]

        table = Table(meta_rows, colWidths=[30 * mm, 57 * mm, 30 * mm, 57 * mm])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef4f8")),
                    ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eef4f8")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1d2939")),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.extend([table, Spacer(1, 8)])

        story.append(Paragraph("Assessment Summary", section_style))
        story.append(Paragraph(_safe(report.get("summary")), body_style))

        flags = report.get("flags") or []
        story.append(Paragraph("Detected Risk Signals", section_style))
        if flags:
            for flag in flags:
                story.append(Paragraph(f"&bull; {_safe(flag)}", body_style))
        else:
            story.append(Paragraph("No configured suspicious warning phrases were detected.", body_style))

        matched_phrases = report.get("matched_phrases") or []
        if matched_phrases:
            joined = ", ".join(f'"{_safe(p)}"' for p in matched_phrases)
            story.append(Paragraph(f"<b>Exact Matched Phrases:</b> {joined}", body_style))

        mitigated = report.get("mitigated_cues") or []
        if mitigated:
            story.append(Paragraph("Protective / Negated Context Cues (Not Counted as Threats)", section_style))
            for item in mitigated:
                story.append(Paragraph(f"&bull; {_safe(item)}", body_style))

        story.append(Paragraph("Transcript", section_style))
        transcript_text = _safe(report.get("transcript"), "(No transcript text)")
        story.append(Paragraph(transcript_text.replace("\n", "<br/>"), transcript_style))

        story.append(Paragraph("Safety Guidance", section_style))
        story.append(Paragraph(_safe(report.get("advice")), body_style))

        story.append(Spacer(1, 10))
        story.append(
            Paragraph(
                f"<i>Disclaimer: {_safe(report.get('disclaimer'), 'Prototype decision-support output only.')}</i>",
                subtitle_style,
            )
        )

        doc.build(story)
        return buffer.getvalue()
    except ServiceError:
        raise
    except Exception:
        log.exception("Failed to generate PDF safety report")
        raise PDFReportError(500, "pdf_generation_failed", "Could not generate PDF safety report.")
