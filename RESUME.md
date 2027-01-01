# QuantScope — Indian Equity Analytics and Virtual Strategy Research

**Technology:** Python, Pandas, NumPy, scikit-learn, Streamlit, Plotly, SQLite, SciPy, Pytest

## Resume bullets

- Built a modular Indian equity research platform and event-driven historical replay with next-open fills, costs, dated splits and dividends, point-in-time strategy signals, six competitor portfolios, deterministic SQLite resume, and tests for accounting and future-data leakage.
- Developed a chronological direction-model pipeline with 19 technical features, purged train/validation/test splits, walk-forward checks, and Logistic Regression, Random Forest, Gradient Boosting, and majority baselines; across six stocks and 10,392 price rows, selected accuracy was 42.3%–53.0%, but no selected model beat the majority baseline on holdout F1.
- Added model reliability diagnostics (PSI, KS, calibration, matured outcomes, and validation-derived abstention), explainability with additive waterfalls where supported, seeded VaR/CVaR stress simulations, provenance-aware timestamped news experiments, and fact-only PDF/CSV reports; the local suite passes 65 tests.

The 10,392-row experiment is the retained 2020–2026 baseline, not a fresh untouched holdout. The moving-average strategy lagged gross buy-and-hold on five of six stocks in that measured run. See [`BENCHMARKS.md`](BENCHMARKS.md) and [`TEST_REPORT.md`](TEST_REPORT.md) for methodology and verification scope.
