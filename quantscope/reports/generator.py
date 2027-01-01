"""Factual deterministic research summaries and safe CSV/PDF exports."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ResearchReport:
    """Content package created from caller-supplied, already-calculated facts."""

    title: str
    sections: dict[str, Any]
    summary: tuple[str, ...]


def _number(value: Any, percent: bool = False) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "unavailable"
    if not np.isfinite(numeric):
        return "unavailable"
    return f"{numeric:.2%}" if percent else f"{numeric:.4g}"


def build_research_report(sections: Mapping[str, Any]) -> ResearchReport:
    """Create summaries only from present facts; unavailable fields stay explicit."""
    data = dict(sections)
    metadata = data.get("metadata", {})
    ticker = ", ".join(metadata.get("tickers", [])) or "selected instruments"
    start, end = metadata.get("start_date", "unknown"), metadata.get("end_date", "unknown")
    summary = [f"Coverage: {ticker}; requested window {start} through {end}."]
    performance = data.get("performance")
    if isinstance(performance, Mapping):
        summary.append("Portfolio/price performance: total return " +
            f"{_number(performance.get('total_return'), True)}; max drawdown " +
            f"{_number(performance.get('max_drawdown'), True)}.")
    else:
        summary.append("Performance metrics are unavailable for this report.")
    comparison = data.get("model_comparison")
    if isinstance(comparison, pd.DataFrame) and not comparison.empty:
        summary.append(f"Model comparison includes {len(comparison)} measured rows; see the attached table.")
    elif isinstance(comparison, list) and comparison:
        summary.append(f"Model comparison includes {len(comparison)} measured rows; see the attached table.")
    else:
        summary.append("Model comparison is unavailable; no scores were generated.")
    reliability = data.get("reliability")
    if isinstance(reliability, Mapping):
        state = str(reliability.get("state", "unavailable"))
        summary.append(f"Reliability assessment: {state}.")
    else:
        summary.append("Reliability assessment is unavailable.")
    news = data.get("sentiment")
    if isinstance(news, Mapping) and news.get("historical_data_available"):
        summary.append(f"Sentiment findings use {news.get('observations', 'unavailable')} timestamped observations.")
    else:
        summary.append("Historical news sentiment is unavailable; no headline performance result is claimed.")
    return ResearchReport(str(data.get("title", "QuantScope Research Report")), data, tuple(summary))


def _flatten(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    rows: list[tuple[str, Any]] = []
    if isinstance(value, pd.DataFrame):
        return _flatten(value.to_dict(orient="records"), prefix)
    if isinstance(value, Mapping):
        for key, item in value.items():
            rows.extend(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        rows.append((prefix, json.dumps(value, ensure_ascii=False, default=str)))
    else:
        rows.append((prefix, value))
    return rows


def _spreadsheet_safe(value: Any) -> Any:
    """Prefix untrusted textual formula starters; keep numeric cells numeric."""
    if isinstance(value, str) and re.match(r"^\s*[=+@-]", value):
        return "'" + value
    if value is None:
        return ""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else ""
    return value


def dataframe_csv(frame: pd.DataFrame, *, index: bool = False) -> bytes:
    """Export a table as UTF-8 CSV with spreadsheet formula starters escaped."""
    safe = frame.copy()
    for column in safe.columns:
        if safe[column].dtype == object or pd.api.types.is_string_dtype(safe[column].dtype):
            safe[column] = safe[column].map(_spreadsheet_safe)
    return safe.to_csv(index=index).encode("utf-8-sig")


def report_csv(report: ResearchReport) -> bytes:
    """Export a two-column fact register protected from spreadsheet formulas."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["field", "value"])
    for line_number, line in enumerate(report.summary, start=1):
        writer.writerow([f"summary.{line_number}", _spreadsheet_safe(line)])
    for key, value in _flatten(report.sections):
        writer.writerow([_spreadsheet_safe(key), _spreadsheet_safe(value)])
    return stream.getvalue().encode("utf-8-sig")


def report_pdf(report: ResearchReport) -> bytes:
    """Render a compact, deterministic PDF using the local ReportLab package."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        raise RuntimeError("PDF export requires ReportLab; install requirements.txt.") from exc
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=.65 * inch, leftMargin=.65 * inch,
                                 topMargin=.65 * inch, bottomMargin=.65 * inch, title=report.title)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="QSBody", parent=styles["BodyText"], alignment=TA_LEFT, leading=14,
                              spaceAfter=7, fontName="Helvetica"))
    story = [Paragraph(escape(report.title), styles["Title"]),
             Paragraph("QuantScope · reproducible financial research", styles["Italic"]), Spacer(1, 14),
             Paragraph("Summary", styles["Heading2"])]
    story.extend(Paragraph(escape(line), styles["QSBody"]) for line in report.summary)
    story.append(Spacer(1, 8))
    for section_name, content in report.sections.items():
        story.append(Paragraph(escape(str(section_name).replace("_", " ").title()), styles["Heading2"]))
        if isinstance(content, pd.DataFrame):
            table_data = [list(map(str, content.columns))]
            table_data.extend([[str(_spreadsheet_safe(value)) for value in row]
                               for row in content.head(100).itertuples(index=False, name=None)])
            table = Table(table_data, repeatRows=1)
            table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#153248")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), .25, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 7), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf2f7")])]))
            story.append(table)
        else:
            for key, value in _flatten(content):
                text = f"<b>{escape(key)}</b>: {escape(str(value))}"
                story.append(Paragraph(text, styles["QSBody"]))
    document.build(story)
    return buffer.getvalue()
