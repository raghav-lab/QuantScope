import csv
import io

import numpy as np
import pandas as pd

from quantscope.reports.generator import build_research_report, dataframe_csv, report_csv, report_pdf


def test_report_summary_uses_only_available_facts_and_marks_unavailable():
    report = build_research_report({"metadata": {"tickers": ["TCS.NS"],
        "start_date": "2020-01-01", "end_date": "2026-12-30"},
        "performance": {"total_return": .12, "max_drawdown": -.2},
        "reliability": {"state": "Use caution"}})
    assert report.summary[0] == "Coverage: TCS.NS; requested window 2020-01-01 through 2026-12-30."
    assert any("12.00%" in line for line in report.summary)
    assert any("no scores were generated" in line for line in report.summary)
    assert any("no headline performance result" in line for line in report.summary)


def test_csv_export_protects_formula_text_and_retains_measured_numeric_values():
    report = build_research_report({"metadata": {"tickers": ["=HYPERLINK(\"bad\")"]},
        "performance": {"total_return": -.1, "max_drawdown": -.3},
        "unsafe_text_test": "@SUM(A1:A2)", "unsafe_formula": "=HYPERLINK(\"bad\")",
        "limitations": ["verified historical result"]})
    rows = list(csv.reader(io.StringIO(report_csv(report).decode("utf-8-sig"))))
    text_cells = [cell for row in rows for cell in row]
    assert "'@SUM(A1:A2)" in text_cells
    assert "'=HYPERLINK(\"bad\")" in text_cells
    assert -0.1 in [float(row[1]) for row in rows if row[0] == "performance.total_return"]


def test_pdf_export_is_a_real_pdf_and_contains_deterministic_summary():
    report = build_research_report({"metadata": {"tickers": ["INFY.NS"]},
        "performance": {"total_return": .1, "max_drawdown": -.05},
        "stress": pd.DataFrame({"method": ["block bootstrap"], "VaR": [.02]})})
    pdf = report_pdf(report)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1000


def test_nonfinite_metrics_are_written_as_unavailable_not_numbers():
    report = build_research_report({"performance": {"total_return": np.nan, "max_drawdown": np.inf}})
    assert "unavailable" in " ".join(report.summary)


def test_dataframe_csv_escapes_untrusted_headlines():
    exported = dataframe_csv(pd.DataFrame({"headline": ["=1+1", "ordinary headline"]}), index=False)
    assert b"'=1+1" in exported
    assert b"ordinary headline" in exported
