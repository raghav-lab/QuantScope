# QuantScope validation record

Local run date: 31 December 2026.

## Automated checks

- Pytest: **18 passed**, no failures or skips, on Python 3.13.2.
- Python compile check: `python -m compileall -q app.py quantscope scripts tests` passed.
- Live Streamlit health endpoint: `/_stcore/health` returned `ok`.
- Headless Chromium: all seven dashboard pages rendered; no browser page errors or console errors were reported.
- Interactive checks: virtual backtest ran; equal weight, minimum-volatility, maximum historical Sharpe, and custom-weight portfolio modes rendered; CSV import displayed the upload as `User CSV`, and the stock analysis CSV download completed.
- Responsive check: at a 390px viewport, `document.documentElement.scrollWidth - window.innerWidth` was 0 pixels.

Provider-backed UI checks used the local SQLite cache populated by `scripts/run_experiment.py`. No generated market fixture was presented as provider data. The four-row CSV import check was labeled `User CSV` and was not kept in the repository.

## Docker

The Docker image built successfully with Python 3.12. A local container started and returned `ok` from `/_stcore/health`; the smoke-test container was removed after the check. The Docker context excludes local market-data screenshots and local cache files.

## Dependency audit

`pip-audit` reported one transitive Pillow finding: Pillow 13.0.0, CVE-2026-137940, involving `ImageMath` integer division/modulo with a crafted mode-I image. The configured package index did not offer the patched Pillow 13.1.0 release at audit time. QuantScope's upload control accepts CSV only and the application does not call `ImageMath`; the finding is still unresolved and should be rechecked when the patched package is available.

The audit initially also flagged the installed Pytest 8.4.2 version; the project dependency was updated to Pytest 9.0.3 or newer, and the subsequent audit no longer reported that finding.

## Screenshots

`docs/screenshots/methodology.png` is the data-free dashboard capture committed with the repository. Market, stock, ML, backtest, and portfolio screenshots are local inspection artifacts because they display provider-derived market history; they are not included in the public repo.
