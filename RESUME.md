# QuantScope resume bullets

**Technology:** Python, Pandas, NumPy, scikit-learn, Streamlit, Plotly, SQLite, SciPy, SHAP, Transformers, Pytest

Each role version has two concise bullets and three detailed bullets. Choose the version closest to the position; the bullets report the retained research results and engineering checks without implying trading performance.

## Version 1 — Quantitative research / financial analytics

### Concise

- Built an Indian equity research workbench with point-in-time replay, chronological ML evaluation, portfolio risk analysis, explainability, and timestamped news workflows.
- Evaluated six stocks over 10,392 price rows; none of the selected direction models beat the majority-class baseline on holdout F1.

### Detailed

- Implemented a virtual market replay with close-time signals, next-open orders, explicit costs, dated splits and dividends, cash/share constraints, and deterministic session resume.
- Added PSI/KS monitoring, calibration and matured-outcome metrics, validation-selected abstention, seeded portfolio stress simulations, and historical VaR/CVaR summaries.
- Preserved the negative model results and documented that they are not a fresh post-development holdout or evidence of a profitable strategy.

## Version 2 — Python / software engineering

### Concise

- Built a modular Python and Streamlit application spanning 14 dashboard pages, backed by separate market-data, simulation, ML, reliability, news, and reporting modules.
- Reduced a repeatable 4-asset, 50-session replay workload from a 2,139.8 ms median to 191.5 ms (11.2× faster across three runs).

### Detailed

- Added deterministic synthetic-only public mode with no market-provider calls, disabled durable replay persistence, and per-browser isolation for replay and uploaded files.
- Verified all 14 page destinations at four viewport widths (56 route/viewport combinations), with no horizontal overflow, browser errors, or visible Streamlit exceptions.
- Added tests for accounting, future-data boundaries, session isolation, external-model inference, and responsive flows; documented local and pending manual Streamlit Community Cloud deployment.

## Version 3 — Applied ML / model evaluation

### Concise

- Built a purged chronological classification pipeline with 19 trailing technical features, train-fitted preprocessing, walk-forward checks, and a majority baseline.
- Ran real SHAP inference across Logistic Regression, Random Forest, and Gradient Boosting and real CPU FinBERT inference with batched, normalized outputs.

### Detailed

- Tested local SHAP additivity and output units for linear and tree estimators, with deterministic training-only background sampling and batch-based global importance.
- Tested CPU FinBERT label mapping and batched three-class probabilities; kept its networked model integration opt-in and out of the public hosted dependency set.
- Reported the retained six-stock test honestly: selected model F1 ranged from 0.409 to 0.622, while the majority baseline ranged from 0.606 to 0.706 and outperformed each model.

See [BENCHMARKS.md](BENCHMARKS.md), [TEST_REPORT.md](TEST_REPORT.md), and [LIMITATIONS.md](LIMITATIONS.md) for workload details and scope.
