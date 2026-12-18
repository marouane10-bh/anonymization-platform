"""PDF version of the audit report."""

import io
from collections.abc import Sequence
from html import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Flowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.reporting.json_report import AuditReport

_MAX_ROWS = 60
_STYLES = getSampleStyleSheet()
_BODY = ParagraphStyle("body", parent=_STYLES["BodyText"], fontSize=9, leading=12)
_CELL = ParagraphStyle("cell", parent=_BODY, fontSize=8, leading=10, wordWrap="CJK")
_HEADING = ParagraphStyle("heading", parent=_STYLES["Heading2"], fontSize=12, spaceBefore=10)


def _words(value: str) -> str:
    return value.replace("_", " ")


def _table(rows: Sequence[Sequence[object]], widths: list[float], header: bool = True) -> Table:
    cells = [[Paragraph(escape(str(v)), _CELL) for v in row] for row in rows]
    table = Table(cells, colWidths=[w * mm for w in widths], repeatRows=int(header))
    style = [
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c5ccd6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9edf3")))
    table.setStyle(TableStyle(style))
    return table


def _bullets(items: Sequence[str]) -> list[Flowable]:
    return [Paragraph(f"• {escape(item)}", _BODY) for item in items]


def render_pdf(report: AuditReport) -> bytes:
    run = report.processing
    validation = run.validation
    story: list[Flowable] = [Paragraph("Anonymization audit report", _STYLES["Title"])]

    general: list[tuple[str, object]] = [
        ("Processing identifier", run.processing_id),
        ("Date and time (UTC)", f"{run.created_at:%Y-%m-%d %H:%M:%S}"),
        ("Input", f"{run.kind}, {run.input_format}, {run.width} x {run.height}"),
    ]
    if run.video:
        audio = "copied, not anonymized" if run.video.audio_preserved else "none"
        general += [
            ("Duration", f"{run.video.duration_seconds} s, {run.video.frames} frames"),
            ("Audio", audio),
        ]
    general += [
        ("Processing time", f"{run.duration_ms / 1000:.1f} s"),
        ("Policy", f"{run.policy_version} (SHA-256 {run.policy_sha256})"),
        ("Original SHA-256", run.original_sha256),
        ("Anonymized SHA-256", run.anonymized_sha256),
    ]
    story.append(_table(general, [45, 135], header=False))

    story.append(Paragraph("Validation", _HEADING))
    story.append(
        _table(
            [
                ("Automatic validation", _words(validation.status)),
                ("Manual review", _words(report.review_status)),
                ("Uncertain detections", report.uncertain_detections),
                ("Review actions", report.manual_reviews),
                ("Manual corrections", run.manual_corrections),
                ("Residual detections", validation.residual_count),
                ("Categories checked", ", ".join(map(_words, validation.checked_categories))),
                (
                    "Checked by a second model",
                    ", ".join(map(_words, validation.independently_checked)) or "none",
                ),
                (
                    "NOT CHECKED",
                    ", ".join(map(_words, validation.unchecked_categories)) or "none",
                ),
            ],
            [45, 135],
            header=False,
        )
    )
    story += _bullets([*validation.reasons, *run.warnings])

    story.append(Paragraph("Coverage, rules and results by category", _HEADING))
    rows: list[Sequence[object]] = [
        ("Category", "Model", "Method", "Auto / review / floor", "Found", "Hidden", "Confidence")
    ]
    for item in run.coverage:
        rule = run.rules[item.category]
        stats = run.statistics.get(item.category)
        rows.append(
            (
                _words(item.category),
                f"{item.model_name} {item.model_version}"
                if item.model_name
                else _words(item.status),
                _words(rule.method),
                f"{rule.auto_threshold:g} / {rule.review_threshold:g} / {rule.detection_floor:g}",
                stats.detected if stats else 0,
                stats.anonymized if stats else 0,
                f"mean {stats.mean_confidence:.2f}, min {stats.min_confidence:.2f}"
                if stats
                else "-",
            )
        )
    story.append(_table(rows, [25, 45, 23, 30, 13, 14, 30]))

    if run.decisions:
        story.append(Paragraph("Detections", _HEADING))
        rows = [("No.", "Category", "Kind", "Confidence", "Band", "Action", "Review")]
        for number, decision in enumerate(run.decisions[:_MAX_ROWS], start=1):
            rows.append(
                (
                    number,
                    _words(decision.detection.type),
                    _words(decision.detection.label or "-"),
                    f"{decision.detection.confidence:.3f}",
                    decision.band,
                    _words(decision.method) if decision.method else "flagged only",
                    "yes" if decision.needs_review else "no",
                )
            )
        story.append(_table(rows, [12, 32, 38, 24, 20, 34, 20]))
        if (hidden := len(run.decisions) - _MAX_ROWS) > 0:
            story.append(Paragraph(f"{hidden} more in the JSON report.", _BODY))

    if report.reviews:
        story.append(Paragraph("Review history", _HEADING))
        rows = [("Date and time (UTC)", "Action", "Regions")]
        rows += [(f"{r.at:%Y-%m-%d %H:%M:%S}", r.action, r.regions) for r in report.reviews]
        story.append(_table(rows, [60, 60, 30]))

    story.append(Paragraph("Limitations", _HEADING))
    story += _bullets([validation.disclaimer, *report.limitations])
    story.append(Spacer(1, 4 * mm))

    buffer = io.BytesIO()
    SimpleDocTemplate(
        buffer,
        pagesize=A4,
        title="Anonymization audit report",
        author="Anonymization platform",
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    ).build(story)
    return buffer.getvalue()
