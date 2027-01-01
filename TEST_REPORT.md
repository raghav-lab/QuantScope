# Test and verification report

## Automated checks

Run from the repository root with the local environment:

```bash
python -m compileall -q app.py quantscope scripts tests
python -m pytest -q
```

The full suite passed **65 tests** on 1 January 2027 (Python 3.13.2). It covers the existing analytics, backtest, optimizer, and ML behavior plus replay accounting, persistence and deterministic resume, future-data mutation, validation boundaries, raw CSV safety, drift and matured-outcome metrics, explanation fallbacks and additive waterfalls, timestamped news alignment and A/B/C splits, seeded stress paths, report exports, and Streamlit navigation. The pushed feature branch and pull request both passed GitHub Actions on Python 3.11 and 3.12 after the workflow upgraded its setuptools build tooling.

## Browser checks

Playwright Chromium exercised all 14 sidebar destinations at 1440×1000 and confirmed that the visible Streamlit exception count and browser page errors stayed at zero. The mobile 390×844 viewport auto-collapsed the sidebar and had no horizontal overflow. Desktop and mobile screenshots in `docs/screenshots/` were captured against a clean local database with no market rows.

Major flows exercised against an isolated SQLite fixture: create and resume a replay from a local synthetic raw CSV, queue a human BUY and advance the clock; render reliability and explanation charts, select Logistic Regression and render its additive waterfall while the nonadditive tree fallback is correctly labeled; run a seeded stress simulation and download its results; import locally generated timestamped fixture headlines, run the technical/sentiment/fused comparison, and download aligned sentiment; and download the PDF report. Fixture data stayed under `/tmp` and is not committed. These are browser smoke checks of key flows, not exhaustive testing of every control combination.

## Optional dependencies

The base environment tests the logistic explanation and tree perturbation fallbacks. SHAP and FinBERT are optional and were not installed for this run, so their external-model inference paths are not claimed as executed. ReportLab PDF generation was exercised locally.

## Dependency audit

`scripts/dependency_audit.py` passes with one explicitly documented unresolved finding: Pillow 13.0.0 is affected by [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9), and no patched release was listed on 1 January 2027. QuantScope does not import `PIL.ImageMath`, process TIFF files, or call the affected ImageMath division/modulo operations. Pillow remains a Streamlit/ReportLab dependency. The audit script permits this exact finding only while the advisory lists no fix; new findings or a published fix fail the gate and require review.

## Docker

The final image built as `quantscope:research-platform-upgrade`. A local container returned HTTP 200 with body `ok` from `/_stcore/health`, and its Docker health status reached `healthy`. The test container was stopped afterward; this is not a deployment or provider-rights approval.
