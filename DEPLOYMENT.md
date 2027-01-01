# Public demo deployment

## Existing app and current status

Keep the existing app at <https://quantscope-zd3eahndvrghdamlyevuzm.streamlit.app/>. The UI redesign is merged on `main`, but the current anonymous request redirects through Streamlit's sign-in flow and does not render the app. Do not create a second app or change the URL while resolving access.

To complete the existing deployment:

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) using the GitHub account `raghav-lab`.
2. Authorize Streamlit to access `raghav-lab/QuantScope` if prompted, then open the existing QuantScope app in the workspace.
3. In the existing app's settings, confirm branch `main` and main file `public_demo.py`; enable public access so an anonymous visitor can open it.
4. Let Community Cloud sync the merged `main` branch. If the app does not update, use its Reboot control and check the deployment logs for a startup error.
5. Open the existing URL in a signed-out browser. Verify the practice-mode banner, dashboard, all 16 routes, the synthetic-only market labels, and empty news state before describing the deployment as live.

No secrets are needed. Do not place market-provider credentials or private files in the hosted app.

## Public behavior and hosting limits

The public demo uses `public_demo.py`, deterministic generated prices, no market-data provider requests, no bundled headlines, and the base `requirements.txt`. It disables database replay persistence. Replay state and uploaded CSV content stay in temporary process memory under a random session URL, survive refresh while that worker runs, and expire after six inactive hours or a worker restart. Sharing the URL shares that replay; do not upload sensitive files.

The app also supports permitted historical market research and user-supplied files in local mode. Optional SHAP and FinBERT packages are excluded from the hosted environment to keep deployment small and avoid model downloads. Community Cloud may hibernate an app after inactivity, so its first request after sleep can take longer. Public apps can be indexed by search engines; avoid uploading private files.

## Docker alternative

Build the same public mode locally:

```bash
docker build -t quantscope .
docker run --rm -p 8501:8501 -e QUANTSCOPE_ENTRYPOINT=public_demo.py quantscope
```

The container health endpoint is `http://localhost:8501/_stcore/health`.
