# Methodology

## Returns and risk

For price `P_t`, simple return is `r_t = P_t / P_(t-1) - 1`; compounded return is `∏(1+r_t)-1`. Annualized volatility is sample standard deviation times `sqrt(252)`. Sharpe is mean daily excess return divided by sample standard deviation of excess returns, then annualized by `sqrt(252)`. Maximum drawdown is the minimum of `wealth_t / max(wealth_0...wealth_t) - 1`, with initial wealth equal to one.

Historical VaR at confidence `c` is `-Q_(1-c)(r)`. CVaR is the mean loss at or beyond that empirical quantile. These are estimates from an observed sample, not guaranteed bounds. The market index source `^NSEI` is a price index rather than a total-return index.

## Chronological ML

- Features are trailing indicators known at close `t`; the binary label is `1[Close_(t+1) > Close_t]`.
- Rows are chronological. The split is 60% training, 20% validation, and 20% test, with a one-row boundary purge because a label consumes the next session.
- Logistic Regression includes `StandardScaler` inside its pipeline so scaling is fitted on the model's training slice. Tree estimators do not need scaling.
- Validation F1 chooses among Logistic Regression, Random Forest, and Gradient Boosting. The majority class is the simple baseline. The selected candidate is refit through the development rows with the test-boundary label purged; test results are evaluated separately.
- The current-close probability is a distinct refit on labels whose outcomes are already known at that close. It is not labeled as a matured test outcome.
- Performance measurements from the 2020–2026 baseline are preserved in `reports/EXPERIMENT.md`. They were exposed during feature development, so the upgrade does not represent them as a new untouched holdout.

## Reliability

Population Stability Index uses bins learned only from the reference sample:

`PSI = Σ_i (p_i - q_i) ln(p_i / q_i)`

where `p` is the reference share and `q` is the current share; a small epsilon prevents zero-bin divisions. It detects feature-distribution movement, not changes in the feature-to-outcome relationship. The two-sample Kolmogorov–Smirnov statistic compares empirical CDFs for continuous features and reports its p-value; multiple feature testing and small samples affect interpretation.

Normalized Bernoulli prediction uncertainty is entropy `H(p)=-p ln p-(1-p)ln(1-p)`, in nats. Model disagreement is the sample standard deviation of candidate models' positive-class probabilities. The calibration table compares mean predicted probability with observed positive share by probability bin. Brier score is the mean squared difference between probability and binary outcome.

The abstention threshold is selected from observed confidence margins in validation rows by F1, with coverage as tie-breaker. Drift warning PSI is selected from validation rolling PSI against validation classification errors. Test rows do not choose either threshold. A feature drift warning does not confirm concept drift. Accuracy, F1, and Brier score are reported only after the matching next-session outcome date is at or before the as-of clock.

Regime thresholds use the 25th and 75th percentiles of annualized 20-session realized volatility in the training period. In the middle volatility band, bullish/bearish labels require a 20-session return and price versus 50-session SMA to agree; otherwise the label is sideways. High/low volatility labels take precedence. The first sessions without full trailing windows are insufficient history.

## Replay execution

Orders are market-style virtual orders filled at the next available raw open. For a buy, modeled fill is `open × (1 + slippage_bps/10,000)`; for a sell it is `open × (1 - slippage_bps/10,000)`. Fee is `quantity × fill_price × transaction_cost_bps/10,000`; reported total transaction costs include fee and the absolute slippage price difference. Buys reject if notional plus fee exceeds cash; sells reject if quantity exceeds holdings. Shorting and negative cash are not allowed.

The replay ledger uses raw prices. A split multiplies shares and pending-order quantities and divides average cost. On the ex-date, cash dividend is shares held before that session's open times the per-share action. Strategy signals use only split/dividend adjustments observed by the current replay date. Automated models refit a scaled Logistic Regression only on known labels, after the configured minimum training history.

## Stress testing

- Historical scenario replay compounds the selected assets' observed daily returns under a constant-mix allocation. It is an observed window, not a hypothetical path.
- Historical bootstrap samples observed cross-asset return rows independently. Block bootstrap samples contiguous blocks to preserve short-run serial dependence as well as same-day co-movement.
- Correlated-normal draws use multivariate normal log returns. Covariance is estimated from available log returns, symmetrized by numerical eigendecomposition, and tiny negative eigenvalues are floored. Correlation stress blends the estimated correlation matrix toward an all-ones matrix while retaining marginal standard deviations.
- Volatility scaling multiplies centered log-return deviations from the historical mean. Broad-market, sector, and rate assumptions are composed into a one-time first-session asset-return shock. A liquidity cost is charged once on that first portfolio return.
- VaR and CVaR are quantiles of terminal portfolio loss across the seeded paths. Drawdown and recovery are path measures. Asset loss attribution is a linear historical-mean estimate `-weight × mean_daily_return × horizon`; it is not pathwise causal attribution.

The default crash amount is the selected explicit market shock; bank/technology declines and the user-entered rate sensitivity are assumptions. Rate sensitivity is a direct user input, not a fitted causal rate model. None of the methods predicts a future event.

## News and sentiment

CSV timestamps are parsed into Asia/Kolkata. A headline published by 15:30 local time can attach to that session's close. Later publications, weekends, and holidays attach to the next provided market session. Duplicate URLs or ticker/title/minute keys are removed. Each row keeps source, timestamp, optional URL, and retrieval timestamp.

The default sentiment baseline is a small lexicon and is not a finance-trained classifier. FinBERT is optional and CPU-only; the model is loaded on explicit action. Company linking uses explicit aliases, not general NER. Model A uses technical features, B timestamp-aligned sentiment features, and C both. The comparison uses logistic regression and purged chronological training/validation/test boundaries. It requires user-supplied timestamped news; no historical headlines are fabricated or shipped.

## Explainability and reports

SHAP is optional. Logistic explanations are on the log-odds scale; tree SHAP is requested on positive-class probability when supported. The background rows are model-development rows only. If SHAP is absent or unsupported, the system labels exact logistic decomposition or nonadditive one-feature perturbation fallback. Contribution size is not a percentage and does not establish causation.

Reports format only the metrics and text provided by completed workflows. Unavailable fields remain unavailable. CSV exports prefix spreadsheet formula starters, and PDF text is escaped before rendering.
