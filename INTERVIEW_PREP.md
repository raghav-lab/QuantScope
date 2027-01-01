# QuantScope interview preparation

## 30-second explanation

I built QuantScope to study how an end-to-end financial analytics system handles price data, risk measurement, model validation, and trading costs. It retrieves adjusted Indian equity history, cleans and caches it in SQLite, engineers trailing technical features, and compares classification models using purged chronological validation. It also runs virtual next-open strategy backtests and portfolio risk analysis in a Streamlit dashboard. The emphasis is on transparent assumptions and honest out-of-sample results, not claiming that a model predicts profitable trades.

## 90-second explanation

QuantScope is a Python research dashboard for Indian equities. The ingestion layer retrieves daily adjusted OHLCV bars through yfinance or accepts a user CSV, cleans duplicate dates and missing bars, and caches normalized data in SQLite. Pandas and NumPy power the return and risk calculations; Plotly provides interactive charts; Streamlit ties the workflows together.

For the ML lab, each row uses information known at that close: moving-average gaps, RSI, MACD, Bollinger position, volatility, return lags, momentum, and volume changes. The target is whether the next adjusted close is higher. I split by time, leave a one-session purge at boundaries, fit the logistic scaler only on training observations, select a model from validation F1, and report the final test period separately. Logistic Regression, Random Forest, Gradient Boosting, and a majority baseline are compared, with expanding-window walk-forward checks. The latest probability is a separate model refit on all labels known through the latest close; it is not treated as an evaluated outcome.

The app also has an event-driven replay engine with a historical clock, raw prices, dated corporate actions, persisted event journals, and repeatable sessions. Model reliability uses PSI/KS, calibration, matured outcomes, regimes, and validation-selected abstention; it does not label feature drift as concept drift. Other modules explain model scores with optional SHAP, stress portfolios with seeded paths, and align user-supplied news CSVs to India-market closes. The original six-stock experiment found that the selected models failed to beat the majority baseline on F1. That result motivated reliability work, but it cannot serve as a fresh untouched estimate after development.

## Five-minute technical walkthrough

**0:00–0:40 — Problem and result.** QuantScope is an end-to-end local research platform for Indian equities. It makes data and timing assumptions visible and compares financial models with simple baselines. The existing 2020–2026 experiment found that none of six selected models beat the majority baseline on holdout F1.

**0:40–1:30 — Data path.** Adjusted bars feed indicators, portfolio and risk analysis. Replay uses a separate unadjusted path with dividends and split dates, since retrospective adjusted history can embed actions that were not yet known. SQLite caches normalized prices locally and stores replay snapshots and event/trade rows.

**1:30–2:20 — Model evaluation.** Features are trailing and use data through close `t`; labels ask whether the next close is higher. Splits are chronological with a one-row purge. The scaler is inside the Logistic Regression training pipeline. Validation selects a model and reliability thresholds; final test metrics are not used to tune them. The latest probability is separate from matured test outcomes.

**2:20–3:10 — Reliability and explainability.** PSI and KS compare current input distributions to a training reference. PSI movement is a warning about feature distributions, not proof of concept drift. Calibration, Brier score, disagreement, regime summaries, and matured rolling performance add evidence. Abstention is fit on validation confidence margins. SHAP is optional; if unavailable, the UI labels an exact logistic decomposition or a nonadditive tree perturbation fallback.

**3:10–4:00 — Replay and stress.** Replay advances by market sessions, queues human and strategy orders after the close, and fills at the next available open. Fees and slippage are explicit; cash cannot go negative and shares cannot be oversold. Stress testing separates observed crisis windows from hypothetical shocks and uses seeded bootstrap or correlated-normal paths. Rate sensitivity is a user assumption, not an estimated causal effect.

**4:00–4:40 — News and reports.** There is no configured news provider or licensed archive. A user can import timestamped CSV, align it to the first eligible 15:30 Asia/Kolkata close, run the lexicon or opt-in CPU FinBERT, and compare technical-only, sentiment-only, and combined models. Reports are deterministic and only include supplied facts.

**4:40–5:00 — Limits.** Daily bars cannot model order-book fills, source licensing limits public market-data display, optional NLP/explainability models need extra resources, and no new independent market holdout or real historical news is available. The project is a research and engineering artifact, not an investment product.

## Architecture in plain language

1. **Streamlit** reads the user's ticker, history window, strategy settings, and portfolio selection.
2. **Data ingestion** asks yfinance for adjusted daily bars or reads an uploaded CSV. Data is normalized and cached in **SQLite**.
3. **Pandas and NumPy** calculate indicators, returns, and risk statistics.
4. **scikit-learn** trains models on earlier observations and evaluates later observations. Pipelines keep fitted preprocessing with the model.
5. **The backtest engine** converts close-time signals into next-open virtual executions and applies costs.
6. **SciPy** solves long-only portfolio optimization constraints; Monte Carlo allocations are generated with NumPy.
7. **Plotly** renders charts and the dashboard exports results as CSV.

## Important complexity estimates

- **Trailing features:** with `n` daily rows and a fixed set of `f` features, vectorized rolling calculations are approximately `O(n × f)` time and `O(n × f)` output memory.
- **A replay step:** order processing is `O(A + P)` for `A` instruments and `P` pending orders, plus indicator/model work. The ML competitor refits on up to `n` past labeled rows and `f` features; exact fitting cost depends on estimator convergence and class balance.
- **Replay journal:** new events and trades append by sequence, while each current snapshot still carries the portfolio state and equity history. Storage grows with sessions, orders, events, and trades.
- **Feature drift:** PSI is `O(n)` per feature for a fixed bin count. The KS statistic sorts its input samples, approximately `O(n log n)` per feature.
- **Stress simulation:** generating paths is `O(S × H × A)` time and memory for `S` simulations, horizon `H`, and `A` assets. Correlated covariance factorization is `O(A³)`.
- **News matching:** exact duplicate keys and explicit alias checks are linear in headline count for a fixed alias list; optional FinBERT inference cost depends on headline length and the downloaded model.

## Technology choices

- **Python**: readable data and modeling ecosystem, plus a language I can use across application and research code.
- **Pandas / NumPy**: time-indexed price data, vectorized transformations, and numerical calculations.
- **scikit-learn**: consistent estimators, pipelines, classification metrics, and explicit train/test interfaces.
- **Streamlit**: fast, interactive research UI without a separate frontend and API stack.
- **Plotly**: interactive price, risk, confusion-matrix, and portfolio visualizations.
- **SQLite**: a zero-service local cache with transactions and a standard SQL interface.
- **yfinance**: a no-cost way to explore historical prices; it is unofficial and has provider and licensing limitations.
- **SciPy**: constrained portfolio optimization with a sum-to-one constraint and nonnegative bounds.
- **Pytest and GitHub Actions**: repeatable correctness checks and CI on supported Python versions.

## Core concepts to explain

### Data collection and adjustment

The data service requests `auto_adjust=True`, so the provider supplies split and distribution adjusted OHLC values. Dates are normalized, duplicates removed, and bars with missing or inconsistent prices discarded. The cache is local and has a freshness timestamp. A stale cache can be used if the provider request fails, and the UI marks it as stale. A CSV may supply `Adj Close`; QuantScope scales OHLC by its ratio to `Close`.

This is not an official exchange feed. The service can change, rate-limit requests, or revise history. A real commercial system needs a licensed provider, stronger point-in-time data controls, and documented corporate-action handling.

### Algorithms

- **Logistic Regression** learns a linear score of features and maps it through a logistic function to a class probability. Standardization helps its optimization; the scaler is trained on training data only.
- **Random Forest** averages many decision trees trained on bootstrapped samples and feature subsets. It captures nonlinear interactions and is less sensitive to scaling, but may not extrapolate well.
- **Gradient Boosting** adds shallow trees sequentially to reduce earlier residual errors. It can model nonlinear patterns but needs careful regularization and chronological evaluation.
- **Majority baseline** always predicts the most common training label. It checks whether a more complex model improves on a trivial class-frequency rule.

Features include return lags, price gaps from moving averages, RSI, MACD, Bollinger z-score and width, trailing volatility, momentum, and volume changes. They use data up to the current close only.

### Why chronological splits matter

Financial rows have an order. Randomly putting future days into training allows a model to learn from regimes that occur after the validation or test dates. A chronological split approximates the question: train on earlier observations, then predict later ones. Since the target uses the next session, a one-row purge prevents a training label from reaching into the next split.

### Leakage

Data leakage means the model or preprocessing sees information that would not be available at prediction time. Examples include using tomorrow's close as a feature, computing a scaler over the full dataset before splitting, or letting a target window cross a split boundary. QuantScope creates trailing features, shifts the target forward, uses purged chronological boundaries, and fits the scaler inside the training pipeline.

### Backtesting

A backtest applies a defined signal rule to historical observations. It is not evidence of future profits. QuantScope forms each signal at today's close and executes at the next open, then calculates open-to-open returns. Costs and slippage are applied when exposure changes. Real execution would also need spread, market impact, liquidity, partial fills, taxes, broker fees, and instrument-specific rules.

### Sharpe and drawdown

Sharpe is average excess return divided by return variability, annualized with √252. It rewards return relative to total volatility. Maximum drawdown is the largest percentage decline from a previous compounded-equity peak. Sharpe can look high in a quiet sample while drawdown reveals a severe loss path, so both should be inspected.

### Portfolio optimization

The minimum-volatility allocation minimizes `sqrt(wᵀΣw)` subject to weights summing to one and no short positions. The maximum historical Sharpe allocation maximizes historical annualized mean return divided by annualized volatility under the same constraints. The diversification ratio compares weighted standalone volatility with portfolio volatility; effective holdings is `1 / sum(weight²)`. These inputs are estimates, and the optimized weights can be unstable. Monte Carlo points show sampled long-only historical allocations, not future scenarios.

## Likely technical questions and answers

1. **What problem does QuantScope solve?** It provides a reproducible workflow to inspect adjusted Indian equity history, quantify risk, compare models, and simulate strategies with costs in one dashboard.
2. **Why use adjusted prices?** Splits and cash distributions can change quoted prices without representing the same economic return. Adjusted prices help create a more comparable historical series, subject to provider quality.
3. **Why is yfinance a limitation?** It is unofficial, may be rate-limited, may revise data, and is not a guaranteed licensed real-time feed.
4. **How do you avoid duplicate data requests?** Normalized rows and fetch timestamps are stored in SQLite; a fresh full-coverage cache hit avoids a provider call.
5. **Why remove missing price rows?** Price-based formulas need valid price pairs. The app drops missing price bars instead of filling fabricated tradable prices. Missing volume is set to zero.
6. **What is a simple return?** `P_t / P_(t-1) - 1`, a one-period percentage change.
7. **Why compound returns?** Investment growth is multiplicative across time; adding periodic returns is generally incorrect for multi-period performance.
8. **How is CAGR computed?** Terminal compounded wealth is annualized by the ratio of trading sessions per year to observed periods.
9. **Why annualize volatility by √252?** Under an approximate independent, identically distributed return assumption, variance scales with time, so standard deviation scales with its square root.
10. **What does Sharpe measure?** Excess return per unit of total return volatility. It is not a probability of profit and is sensitive to sample assumptions.
11. **How does Sortino differ from Sharpe?** Sortino uses downside deviation rather than all-return volatility in its denominator.
12. **What does maximum drawdown tell you?** The largest observed peak-to-trough decline in compounded wealth; it describes loss path severity, not expected future loss.
13. **Explain VaR and CVaR.** Historical VaR is a return quantile expressed as a loss magnitude. CVaR averages observed losses at or beyond that cutoff.
14. **What does beta mean?** It is sample covariance with a benchmark divided by benchmark variance. A beta near one means similar measured sensitivity in that sample, not guaranteed behavior.
15. **What does RSI measure?** A bounded transformation of smoothed gains and losses over a lookback window. It is descriptive momentum, not an automatic reversal prediction.
16. **What is MACD?** The difference between short and long exponential moving averages, often compared with a smoothed signal line.
17. **What is a Bollinger z-score?** The distance of price from a rolling mean measured in rolling standard deviations.
18. **Why use lagged returns?** They let a model test whether recent return history contains predictive information without including future values.
19. **Why not shuffle the financial data?** Shuffling mixes future regimes into training and understates the difficulty of forecasting forward.
20. **What is the one-row purge for?** A label at time `t` uses the next session. Purging protects the validation and test boundary from training labels whose outcome reaches across it.
21. **What is data leakage?** Any future or held-out information influencing features, preprocessing, selection, or training before it should be known.
22. **Why put StandardScaler in a Pipeline?** The scaler is fitted only on that model's training rows and applied unchanged to later rows, preventing full-data normalization leakage.
23. **Why include a majority baseline?** It shows whether model complexity beats a trivial prediction of the most common training class.
24. **Why report several classification metrics?** Accuracy can hide class imbalance. Precision, recall, F1, ROC-AUC, and the confusion matrix expose different error patterns.
25. **Why does the final test stay untouched?** It provides a final estimate after validation-based model selection. Repeatedly tuning against it would make it part of development.
26. **What is walk-forward validation?** An expanding training window predicts the next chronological block. It checks whether results are stable across time periods.
27. **How does the backtester avoid same-close fills?** It shifts the close-time signal one session and applies it at the next session's open.
28. **How are costs modeled?** Cost and slippage in basis points are multiplied by changes in signed exposure. This is a simplified virtual cost model, not full market impact.
29. **What does the drawdown stop do?** Once realized equity drops beyond the configured peak-to-trough limit, subsequent exposure is set to zero.
30. **What would you improve next?** Use licensed point-in-time data, calibrate probabilities using development-only folds, add stronger execution and liquidity assumptions, and validate across more regimes and assets. The current probability is a separate refit on labels known through the latest close; its future outcome is not yet measured.

31. **Why does replay request raw OHLC rather than adjusted closes?** Retrospective adjustments can alter prices before a future split or dividend. Raw bars plus dated actions let the ledger apply each action only when its effective date arrives.
32. **How does replay avoid future leakage?** The clock bounds bars returned to signals. Every close signal uses the bounded slice, labels whose next close is not known are excluded, and orders fill at the next available ticker open.
33. **What happens on a holiday or missing symbol session?** The simulation advances over the union of available market sessions. An order stays pending until its symbol has the next available open.
34. **How do split and dividend events affect an open position?** A split changes share count and average basis; a dividend credits cash for shares held before the ex-date open. A pending order's share count is split-adjusted as well.
35. **How is deterministic replay checked?** SQLite stores the immutable session configuration, raw market snapshot, command journal, events, and trades. The engine reruns the commands and compares a stable state hash.
36. **What is PSI good for?** It summarizes how category shares in a current feature distribution differ from reference shares using reference-fitted bins. It is a shift signal and does not say the model's predictive relationship changed.
37. **What does a KS p-value tell you?** Under the two-sample test assumptions, it measures how surprising the observed maximum CDF gap is if samples share a distribution. It does not measure practical impact and repeated tests need care.
38. **How is the abstention threshold selected?** The system evaluates confidence margins from validation predictions and chooses the threshold with the best validation F1, with coverage as a tie-breaker. The holdout is not used to choose it.
39. **How do you avoid scoring an unknown future outcome?** Prediction rows include prediction and outcome dates. Rolling metrics exclude any row whose outcome date is later than the current as-of date.
40. **What is the regime classifier?** It uses trailing 20-session volatility and return, price versus a 50-session average, and volatility cutoffs fitted on training data. The rules are descriptive and use no future sessions.
41. **Why use entropy as uncertainty?** A binary probability near 0.5 has higher Bernoulli entropy than a probability near 0 or 1. It measures probability ambiguity, not whether the model is correct.
42. **How do SHAP values differ from feature importance?** SHAP gives per-row attribution relative to a background value under an attribution method; many built-in importances are global summaries. Neither establishes that a feature caused the outcome.
43. **What is the logistic fallback explanation?** For a standardized linear model, each scaled feature times its coefficient is an additive log-odds term. Intercept plus those terms equals the model decision score, which the code checks.
44. **Why is the tree fallback called nonadditive?** It changes one feature at a time around a median baseline. Interactions and feature order mean the deltas need not sum to the prediction difference.
45. **Why bootstrap return rows?** Historical bootstrap resamples observed cross-asset return rows, preserving same-day co-movement. Block bootstrap also keeps short contiguous sequences to preserve short-run dependence.
46. **What does correlation stress do?** In the correlated-normal method it blends estimated correlations toward +1 while keeping estimated marginal volatility. It is a hypothetical dependence assumption, not a forecast.
47. **How do you calculate recovery time?** For each simulated equity path that falls below its starting value, count sessions from its first below-start observation to the first later return to or above one. Paths without recovery remain missing.
48. **How do you align news around the close?** A headline published by 15:30 Asia/Kolkata can be assigned to that session. Later headlines and non-session days move to the next supplied price session.
49. **Why is the sentiment experiment unavailable in the public project?** There is no source with verified historical coverage and redistribution rights. Users can provide a timestamped CSV; the project will not fabricate headlines or imply unsupported results.
50. **How do reports avoid an LLM making up facts?** PDF and CSV reports use deterministic templates and caller-supplied calculations. Missing metrics are marked unavailable; there is no generated investment recommendation or LLM dependency.

## Challenges and solutions

- **Unreliable or missing network data:** explicit errors, SQLite fallback, CSV import, and mock-provider unit tests.
- **Corporate actions:** ask yfinance for adjusted OHLC and clearly disclose that adjustment quality follows the provider.
- **Data leakage risk:** causal trailing features, shifted labels, purged boundaries, and train-only preprocessing.
- **Execution timing:** define close-time signals, next-open fills, and open-to-open return intervals in code and documentation.
- **Overstated backtest performance:** charge costs and slippage, include buy-and-hold, report gross and net results, and present the holdout independently.
- **Portfolio instability:** restrict optimization to long-only, fully invested allocations and label outputs as historical estimates.

## Limitations and next improvements

Daily bars do not represent intraday execution. yfinance is unofficial. The ML probabilities are not calibrated. No current independent holdout or licensed historical news data is available. More robust work would need point-in-time licensed data, a new held-aside evaluation period, regime-aware monitoring, and an execution model validated against actual market microstructure.

## Production-readiness update

The public entrypoint is separate from the local research entrypoint. It generates deterministic synthetic OHLCV in process, displays fictional demo tickers, makes no market-provider calls, and disables durable replay storage. User uploads and replay state remain in that browser session. There are no synthetic or real headlines. This lets reviewers exercise pages and calculations without treating the generated data as market evidence.

The repeatable replay benchmark on four synthetic instruments over 50 sessions fell from a 2,139.8 ms median to 191.5 ms (11.2× faster) across three runs after precomputing bounded signal inputs and skipping ML fitting before its training warm-up. The same probe measured app start, first content, model work, stress simulation, and SQLite separately; those results did not show a clear change. This is a local synthetic benchmark, not a hosted capacity result.

Optional external inference paths were also executed: actual SHAP local/global explanations for three supported estimator types, and CPU FinBERT inference for positive, negative, and neutral example text. These are integration checks, not a financial news study or an accuracy claim. The dependency audit retains one known, unfixed Pillow ImageMath advisory; the app does not use the affected operations or accept TIFF inputs.

The synthetic demo is ready for Streamlit Community Cloud, but deployment is not yet live. The repository owner must sign in and authorize GitHub access in Streamlit; follow [DEPLOYMENT.md](DEPLOYMENT.md) after authorization.
