# QuantScope research platform upgrade

Branch: `feature/research-platform-upgrade`

## Baseline

- [x] Inspect repository, docs, architecture, dependency configuration, and tests.
- [x] Run baseline suite: 18 passed on Python 3.13.2.
- [x] Confirm working tree was clean before branch creation.

## Implementation milestones

- [x] Market Time Machine: event-driven ledger, point-in-time market clock, next-open orders, SQLite persistence, deterministic replay, and leakage/accounting tests.
- [x] Reliability monitor: PSI, KS drift, matured-label metrics, calibration, disagreement, regimes, validation-derived abstention thresholds, and tests.
- [x] Stress simulator: deterministic historical/block bootstrap and correlated scenario engines, risk summaries, and tests.
- [x] Explainable AI: optional lazy SHAP support, supported-model fallback, local explanations, and additivity tests.
- [x] News intelligence: provenance-aware CSV ingestion, timezone/cutoff-safe alignment, lightweight sentiment fallback, optional FinBERT interface, and tests.
- [x] Research reports: deterministic summary plus CSV/PDF exports with provenance and limitations.
- [x] Dashboard integration: grouped navigation, functional replay/reliability/stress/explainability/news/report flows, loading and empty states.
- [x] Documentation: architecture, methodology, data sources, benchmarks, validation, limitations, changelog, interview prep, and verified resume bullets.
- [x] Security and dependency audit; the only remaining finding is the documented Pillow advisory with no patched compatible release available.
- [x] Run local tests, browser checks, and Docker build/health.
- [ ] Push the feature branch and verify both GitHub Actions matrix jobs.
- [ ] Review for regressions, then merge to `main` only after all relevant checks pass.

## Research integrity gates

- Historical market bars and news must be bounded by the simulation clock.
- Replay orders fill at the next available raw open; split and dividend events are applied at their effective dates.
- Validation may select thresholds; the final holdout must not.
- Drift is evidence of changed input distributions, not proof of concept drift.
- Historical news results remain unavailable unless timestamped licensed data is supplied.
- Synthetic data is restricted to automated tests.
- Never commit raw provider data, local databases, credentials, or private screenshots.
