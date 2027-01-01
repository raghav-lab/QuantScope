# QuantScope research platform upgrade

Research-platform baseline: merged as `2ceea4d` on `main`.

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
- [x] Push the feature branch and verify both GitHub Actions matrix jobs.
- [x] Review for regressions and merge to `main` after all relevant checks passed.

## Public-demo production readiness

- [x] Add a separately selectable, deterministic public demo with synthetic-only bars and no provider calls.
- [x] Keep public replay, cache, and uploads isolated from durable local databases and other browser sessions.
- [x] Exercise all 14 pages at 1440, 1280, 768, and 390 pixel widths; check overflow, browser errors, and Streamlit exceptions.
- [x] Run actual SHAP inference for Logistic Regression, Random Forest, and Gradient Boosting and actual CPU FinBERT inference with normalized outputs.
- [x] Benchmark the identical seeded workload against baseline commit `2ceea4d`; record the replay improvement and the remaining workload medians without broader claims.
- [x] Tighten optional model dependency floors after the advisory audit; document the one unfixed Pillow finding.
- [x] Add a public deployment guide for Streamlit Community Cloud and Docker.
- [x] Run final local and GitHub Actions checks, publish the authorized PR, and merge after checks pass.
- [ ] Sign in to Streamlit Community Cloud, authorize `raghav-lab/QuantScope`, make the existing app public, and verify its current URL without creating a replacement deployment.

## Comprehensive UI/UX redesign

### Baseline and audit

- [x] Read the product, data, methodology, validation, limitations, deployment, and interview documentation.
- [x] Run the baseline standard suite: 70 passed, 2 optional model tests skipped.
- [x] Capture four baseline pages at 1440×900 and 390×844 in `docs/screenshots/ui-redesign-before/`.
- [x] Review the existing 14 destination structure from beginner, recruiter, and researcher perspectives; record findings in `UI_UX_AUDIT.md`.
- [x] Check the existing live URL before and after merge anonymously; it redirects through Streamlit sign-in and does not render an app heading.

### Implementation

- [x] Add a useful Dashboard as the default route, with truthful empty states and working feature links.
- [x] Replace the destination dropdown with compact grouped page links, icons, active state, and stable direct URLs.
- [x] Add persistent Beginner and Advanced modes; keep all underlying calculations identical.
- [x] Move market/date/import controls to the pages that use them.
- [x] Make Market Time Machine quick start, order estimates, pending execution, playback, holdings, and history easy to follow.
- [x] Add a resumable 60-second guided tour and searchable glossary.
- [x] Add concise metric help, Indian currency formatting, clearer dates/units, chart labels, and responsive reusable components.
- [x] Keep public mode synthetic-only and disclose generated prices, session privacy, local research support, and investment limitations compactly.

### Verification and delivery

- [x] Test all routes and core workflows across the eight requested viewports, including refresh/deep links and session isolation.
- [x] Capture matching after screenshots for major pages; inspect them visually.
- [x] Run existing and new tests, Docker build/health, and the public-demo browser smoke check.
- [x] Push the feature branch, pass all four GitHub Actions jobs, and merge PR #3.
- [x] Update README, screenshots, audit, and final test report.
- [x] Retry the merged live URL anonymously; document the Streamlit login/public-access block and exact manual step.
- [ ] Complete the Streamlit authorization/public-access steps in `DEPLOYMENT.md`, then verify all 16 routes anonymously.

## Research integrity gates

- Historical market bars and news must be bounded by the simulation clock.
- Replay orders fill at the next available raw open; split and dividend events are applied at their effective dates.
- Validation may select thresholds; the final holdout must not.
- Drift is evidence of changed input distributions, not proof of concept drift.
- Historical news results remain unavailable unless timestamped licensed data is supplied.
- Public demo data is synthetic and prominently labeled; it is never used as evidence of market performance.
- Public demo mode makes no market provider calls, invents no headlines, and disables durable replay storage.
- Local provider rows, licensed news, credentials, user databases, and private screenshots are never committed.
- Never commit raw provider data, local databases, credentials, or private screenshots.
