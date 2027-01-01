# Test and verification report

Verified on 1 January 2027, Python 3.13.2, from the production-readiness branch. The public demo path was tested with isolated temporary state.

## Automated checks

```bash
.venv/bin/python -m compileall -q app.py public_demo.py quantscope scripts tests
.venv/bin/python -m pytest -q
QUANTSCOPE_RUN_MODEL_INTEGRATION=1 .venv/bin/python -m pytest -q
.venv/bin/python scripts/dependency_audit.py
```

Compilation passed. The standard suite passed **70 tests**, with two opt-in model-integration checks skipped. The final full opt-in run passed **72 tests** in 17.76 seconds. It ran actual SHAP 0.54.1 inference for Logistic Regression, Random Forest, and Gradient Boosting, including local additivity, output units, waterfalls, and global importance. It also ran CPU FinBERT inference using Transformers 5.27.1 and PyTorch 2.16.0 for positive, negative, and neutral example sentences and checked normalized probabilities. The FinBERT test is an inference smoke check, not a model-accuracy or financial-news result.

Other coverage includes synthetic-data determinism and bounds, provider-call prevention in public mode, separate in-memory replay sessions, replay accounting and deterministic resume, future-data mutation, validation boundaries, CSV safety, drift and matured-outcome metrics, timestamped news alignment, seeded stress paths, exports, and Streamlit navigation.

## Browser checks

Playwright Chromium exercised all 14 dashboard destinations at 1440, 1280, 768, and 390 pixel widths (56 page/viewport combinations). There were no horizontal overflows, browser page errors, or visible Streamlit exceptions. A separate two-context check confirmed that replay state and an uploaded CSV filename from one browser session did not appear in another; public mode created no files in its isolated `QUANTSCOPE_HOME`.

Fresh desktop and mobile screenshots are in `docs/screenshots/`. A representative synthetic public-demo page is shown; the visible banner identifies generated prices. Browser checks are smoke coverage of navigation and layout, not exhaustive verification of every control combination.

## Dependency audit

The dependency audit completed with one known unfixed finding: Pillow 13.0.0, CVE-2026-137940. No fix version was listed by the audit. QuantScope does not import `PIL.ImageMath` or accept TIFF files; the audit script allows this exact no-fix advisory and fails on additional findings or when a fixed version is published. Recheck after a Pillow fix becomes available.

## Docker and continuous integration

`docker build -t quantscope:production-readiness .` passed. A local container launched with `QUANTSCOPE_ENTRYPOINT=public_demo.py` returned HTTP 200 and body `ok` from `/_stcore/health`; Playwright confirmed the synthetic-demo banner and Market Time Machine rendered without a Streamlit exception. The container was stopped afterward. This was a local check, not a hosted deployment.

The CI matrix targets Python 3.11 and 3.12 and runs dependency audit, pytest, and compilation. All four push and pull-request jobs passed for [PR #2](https://github.com/raghav-lab/QuantScope/pull/2), which was merged into `main` on 1 January 2027.
