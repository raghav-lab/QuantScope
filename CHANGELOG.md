# Changelog

## Public demo and production readiness — 1 January 2027

- Added a separate public entrypoint with deterministic synthetic market bars, no provider calls, no replay database writes, and browser-session isolation for uploads and replay state.
- Added a first-run explainer, explicit synthetic-data labels, responsive layout updates, and a no-headlines empty state; removed the external font request from the dashboard.
- Reduced the median 4-asset, 50-session replay workload from 2,139.8 ms to 191.5 ms across three sequential runs by reusing session slices and point-in-time signal data and skipping impossible early ML evaluations.
- Batched SHAP global explanations and FinBERT inference. Ran real SHAP inference for Logistic Regression, Random Forest, and Gradient Boosting and real CPU FinBERT inference; see [TEST_REPORT.md](TEST_REPORT.md).
- Raised optional Transformers and PyTorch minimums after dependency review. The audit reports one known unfixed Pillow ImageMath advisory; the affected operations and TIFF input are not used by QuantScope.
- Added a reproducible performance probe, public deployment instructions, public-demo tests, and separate resume versions. Streamlit Community Cloud deployment still awaits manual account authorization.

## Research platform upgrade — 1 January 2027

- Added point-in-time event-driven Market Time Machine with next-open virtual orders, cash/holding constraints, dated dividends and splits, competitor ledgers, SQLite persistence, and deterministic replay verification.
- Added PSI/KS drift monitoring, training-fitted volatility regimes, calibration and matured rolling metrics, disagreement, validation-derived prediction abstention and drift thresholds, and test-period strategy comparison.
- Added optional SHAP explanations with explicit model-specific fallbacks, historical and hypothetical portfolio stress simulation, CSV news sentiment with Asia/Kolkata cutoff alignment and optional FinBERT, and factual PDF/CSV report exports.
- Grouped Streamlit navigation, made the Time Machine the default page, added raw CSV import and upload limits, and added desktop/mobile screenshots without provider market rows.
- Preserved the existing adjusted-price market overview, stock analysis, ML lab, backtesting, portfolio optimizer, risk analytics, and methodology pages.
- Retained the negative six-stock experiment and documented that no fresh untouched post-development holdout or licensed historical news data is available.
