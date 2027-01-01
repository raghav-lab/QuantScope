# Public demo deployment

QuantScope's public demo is prepared for Streamlit Community Cloud. It uses the `public_demo.py` entrypoint, a deterministic generated price series, no external market provider, no bundled news, no secrets, and the base `requirements.txt`. Public-demo state is held in each browser session; no local SQLite database is created for replay or cache persistence.

## Deploy after repository access is authorized

1. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with the GitHub account that can access `raghav-lab/QuantScope`.
2. Create a new app using repository `raghav-lab/QuantScope`, branch `main`, and main file path `public_demo.py`.
3. Leave the secrets field empty and deploy.
4. If the desired subdomain is available, set it to `quantscope`; otherwise use the generated URL.
5. Open the app and verify the synthetic-data banner, all 14 dashboard pages, and the empty news state. Record the resulting URL in the README only after that smoke check.

Streamlit requires sign-in and GitHub repository authorization to create the hosted app. No app URL can be claimed before those steps are completed. Streamlit's setup guide covers account creation and deployment configuration: [create an account](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/create-your-account) and [deploy an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Public behavior and hosting limits

The app is public. Streamlit notes that public apps can be indexed by search engines; avoid uploading private files. Community Cloud can hibernate apps after 12 hours of inactivity, so the first request after sleep may take longer. See [app management](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) and [search indexability](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app/indexability).

The deployment contains synthetic prices only. It has no yfinance calls, no persisted market cache or replay journal, no real company aliases, and no news archive. The optional SHAP and FinBERT packages are excluded from the hosted environment to keep deployment small and avoid model downloads. Users can still explore deterministic calculations using generated OHLCV bars.

## Docker alternative

Build the same public mode locally:

```bash
docker build -t quantscope .
docker run --rm -p 8501:8501 -e QUANTSCOPE_ENTRYPOINT=public_demo.py quantscope
```

The container health endpoint is `http://localhost:8501/_stcore/health`.
