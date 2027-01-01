# Test and verification report

Verified on 1 January 2027, Python 3.13.2. This report keeps the earlier research-platform baseline and adds the comprehensive UI redesign results below. The public demo path was tested with isolated temporary state.

## Automated checks

```bash
.venv/bin/python -m compileall -q app.py public_demo.py quantscope scripts tests
.venv/bin/python -m pytest -q
QUANTSCOPE_RUN_MODEL_INTEGRATION=1 .venv/bin/python -m pytest -q
.venv/bin/python scripts/dependency_audit.py
```

The earlier research-platform baseline passed **70 standard tests** and **72 tests** with both optional integrations enabled. The final UI redesign passed compilation and **73 standard tests**, with two optional model-integration checks skipped. The full opt-in run passed **75 tests**. It ran actual SHAP inference for Logistic Regression, Random Forest, and Gradient Boosting, including local additivity, output units, waterfalls, and global importance. It also ran CPU FinBERT inference for positive, negative, and neutral example sentences and checked normalized probabilities. The FinBERT test is an inference smoke check, not a model-accuracy or financial-news result.

Other coverage includes synthetic-data determinism and bounds, provider-call prevention in public mode, separate in-memory replay sessions, replay accounting and deterministic resume, future-data mutation, validation boundaries, CSV safety, drift and matured-outcome metrics, timestamped news alignment, seeded stress paths, exports, and Streamlit navigation.

## Browser checks

The earlier public-demo baseline exercised all 14 dashboard destinations at four widths (56 page/viewport combinations). The redesign sweep exercised all 16 destinations at **eight requested sizes** (128 page/viewport combinations): 1920×1080, 1440×900, 1366×768, 1280×800, 1024×768, 768×1024, 390×844, and 360×800. It found no horizontal overflows, heading overflows, mobile sidebar overlays, browser errors, or Streamlit exceptions.

The workflow journey passed onboarding Next/Previous/Skip/Restart, Beginner/Advanced switching, Quick Start, replay persistence after refresh, session isolation, pending order and next-session fill, Human vs AI comparison, strategy backtest, stress simulation, PDF/CSV downloads, and mobile navigation. Desktop/mobile screenshots are in `docs/screenshots/ui-redesign-after/`; matching baseline images are in `docs/screenshots/ui-redesign-before/`. Screenshots were reviewed visually after the final responsive and date-axis changes. These are browser smoke checks, not exhaustive verification of every possible control combination.

## Dependency audit

The dependency audit completed with one known unfixed finding: Pillow 13.0.0, CVE-2026-137940. No fix version was listed by the audit. QuantScope does not import `PIL.ImageMath` or accept TIFF files; the audit script allows this exact no-fix advisory and fails on additional findings or when a fixed version is published. Recheck after a Pillow fix becomes available.

## Docker and continuous integration

`docker build -t quantscope:production-readiness .` passed for the earlier baseline. The final redesign image `quantscope:ui-redesign` also built successfully. Its `public_demo.py` container reported healthy, returned `ok` from `/_stcore/health`, and passed a Playwright check for the redesigned dashboard heading, generated-market label, and practice-mode banner. The container was stopped afterward. This was a local check, not a hosted deployment.

The CI matrix targets Python 3.11 and 3.12 and runs dependency audit, pytest, and compilation. All four push and pull-request jobs passed for [PR #2](https://github.com/raghav-lab/QuantScope/pull/2), which was merged into `main` on 1 January 2027.

## Hosted URL status after UI redesign merge

All four GitHub Actions matrix jobs (Python 3.11 and 3.12 on push and pull request) passed for [PR #3](https://github.com/raghav-lab/QuantScope/pull/3), merged into `main` as `36521c777477efd51b2918986c94b1a62b747f7a` on 1 January 2027.

The existing Streamlit URL returned HTTP 200 for its page shell, but the anonymous request was redirected through `share.streamlit.io/-/auth/app` to the Streamlit `/-/login` flow. Chromium remained on an empty app shell for 45 seconds, rendered no `main h1`, and showed no application content. The UI redesign is not verified live. To finish the existing deployment, sign in to Streamlit Community Cloud with the GitHub account that can access `raghav-lab/QuantScope`, authorize the repository if prompted, and make the existing app public with `main` / `public_demo.py`; then verify all 16 routes anonymously. See `DEPLOYMENT.md`.
