# QuantScope UI/UX audit

## Baseline

Audited the local public-demo entrypoint on 1 January 2027. The standard suite passed 70 tests; two optional model integration tests were skipped. Before screenshots for Market Time Machine, Market Overview, Explainable AI, and Risk Analytics are saved at desktop (1440×900) and mobile (390×844) sizes in `docs/screenshots/ui-redesign-before/`.

The provided Streamlit URL was opened anonymously. Streamlit completed its auth redirect, but the app stayed on a blank loading spinner for more than two minutes and rendered no `h1` or dashboard controls. That prevents a truthful live-site visual audit for now. Local inspection and browser screenshots show the current deployed code shape; live behavior will be retried after the redesign.

## Findings

### Beginner

- The default route is a replay configuration form. It asks users to choose instruments, date, capital, fees, and slippage before they understand what the product does.
- One selectbox hides 14 destinations. Its long grouped labels are clipped, and there is no persistent active page, feature overview, or learning path.
- The first screen uses terms such as “deterministic replay,” “synthetic equities,” basis points, “queue order,” and “unrealized P&L” without nearby plain-language definitions.
- The demo disclaimer and quick-start expander consume the top of every page. The disclaimer is accurate but too long for repeated page navigation.
- Users must configure the entire simulation before seeing a practice portfolio or a guided first trade.

### Recruiter

- The existing work is technically substantial, but the default form does not surface point-in-time replay, ML validation, explainability, risk, or research integrity within a quick scan.
- The feature set is available only through the destination dropdown; there is no dashboard tying the workflows together or directing a reviewer to the strongest project demos.
- No onboarding flow or concise feature descriptions explain what a visitor can complete in one minute.

### Financial researcher

- Technical pages expose useful metrics and methodology, but common ticker/date/upload controls occupy the global sidebar even on pages that do not use them.
- Chart labels and units vary; chart axes, tables, and explanations often require users to infer what a metric means.
- Replay’s configuration and execution controls are mixed together. Orders are queued correctly, but the pending state and next-open execution rule are not prominent enough to teach the workflow.
- The custom dark palette is coherent, but many pages inherit the same large heading and wide chart layout. The repeated large disclaimer takes space away from analysis.

## Planned redesign

- Use Streamlit’s supported page/navigation APIs for grouped, direct-link destinations while keeping the existing calculations and both entrypoints.
- Make Dashboard the landing route and add Learn Finance as a glossary destination.
- Put a persistent experience-mode switch in the navigation frame; default new sessions to Beginner.
- Put data controls next to the analysis that consumes them; give Market Time Machine separate quick and custom paths.
- Add accurate metric definitions, dates, units, symbols, data-status messages, guided tour state, and accessible chart/table presentation.
- Keep the practice-mode notice compact and expand it for generated-data, privacy, local-research, and investment-limit details.

## Implemented redesign

- Added a dashboard landing page with direct actions, truthful empty portfolio metrics, a clearly named generated-market example in public mode, four working feature cards, and activity based only on actual session trades.
- Replaced the destination dropdown with grouped links for all 16 pages, page-local market/date/upload controls, active-page labels, direct route paths, and Streamlit's collapsible mobile sidebar.
- Added Beginner and Advanced modes, a 7-step tour, a searchable finance/ML glossary, contextual metric help, Indian currency formatting, and reusable responsive chart/table helpers.
- Reworked the Market Time Machine around Quick Start, custom settings, transparent fee/slippage estimates, order-pending explanations, session controls, holdings, trade history, and strategy comparison. Short replay charts show day labels; long history charts show month labels.
- Added a short-lived public replay registry keyed by a random session URL so refresh and internal navigation keep the same run without writing public replay state or uploaded CSV content to a database. State expires after six inactive hours, is cleared on worker restart, and the session URL must not be shared.
- Made Human vs AI comparisons show ranked cards, Indian-formatted values, readable trade counts, strategy explanations, and a factual summary of return and drawdown.
- Captured and visually reviewed final desktop/mobile screenshots in `docs/screenshots/ui-redesign-after/`; baseline captures remain in `docs/screenshots/ui-redesign-before/`.

## Final local verification

- Chromium checked all 16 direct routes at the eight requested viewport sizes: 128 checks, no horizontal overflow, clipped headings, mobile sidebar overlays, or visible app exceptions.
- Browser journeys passed tour controls, mode switching, Quick Start, refresh persistence, session isolation, pending order and next-session fill, Human vs AI, backtest, stress simulation, PDF/CSV downloads, and mobile navigation.
- The standard suite passed 73 tests with two optional model checks skipped; the opt-in suite passed all 75 tests. Docker built, reported healthy, and passed a browser smoke check of the public dashboard.

## Hosted status

After PR #3 merged, the existing URL returned its Streamlit page shell, then redirected anonymously through `share.streamlit.io/-/auth/app` to the `/-/login` flow. Chromium remained on an empty shell for 45 seconds and rendered no heading or application content. The redesign has not been represented as live. The remaining manual action is to sign in to Streamlit Community Cloud with the GitHub account that can access `raghav-lab/QuantScope`, authorize that repository if prompted, and enable public access on the existing app at `main` / `public_demo.py`. The detailed handoff is in `DEPLOYMENT.md`.
