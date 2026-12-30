# EUR/USD V6 frontend on Cloudflare Workers Static Assets

## Product and runtime boundary

- Cloudflare Workers Static Assets serves the React/Vite single-page frontend. It does not host the Python forecasting engine.
- Render continues to run the FastAPI V6 backend, forecast simulations, model fitting, schedulers, and memory-intensive research workloads.
- The browser calls the Render V6 API directly over HTTPS. No Worker API proxy is required for this initial deployment.
- Supabase remains backend-only persistence. No Supabase credentials belong in browser code.
- This is a V6 staging frontend branch. Do not change Render's service root or start command.

## GitHub repository and Workers Builds setup

In Cloudflare, use **Workers & Pages → Create application → From Git repository → Continue with GitHub**, then select **Antoniodecaprio/eurusd-backend**.

The repository contains frontend/wrangler.jsonc. With the Workers Builds root directory set to frontend, Wrangler reads that file and serves the Vite output in dist/. The configuration sets SPA fallback to index.html, so client-side navigation does not return a missing-page error.

Use these settings:

| Cloudflare setting | Value |
|---|---|
| Worker project name | eurusd-v6 |
| Git repository | Antoniodecaprio/eurusd-backend |
| Production branch during staging | v6-cloudflare-frontend |
| Root directory (Advanced) | frontend |
| Build command | npm run build |
| Deploy command | npx wrangler deploy |
| Preview command | npx wrangler preview |
| Preview builds | Enabled |
| Build variable | VITE_API_BASE_URL=https://eurusd-v6-staging-keiu.onrender.com |

Keep the project name consistent with the name field in frontend/wrangler.jsonc. Do not leave the Worker name as eurusd-backend; that is the repository name, not the frontend deployment name.

For this first staging rollout, the configured production branch of this Worker project is intentionally v6-cloudflare-frontend, because that is the branch containing the frontend and Wrangler configuration. This makes pushes to the feature branch update the staging Worker at its workers.dev hostname. Do not attach a custom domain at this stage. Once the preview is accepted and PR #46 is merged into v6-development, change the Worker's production branch to v6-development. That makes the accepted V6 branch the source of subsequent deployments.

Set VITE_API_BASE_URL in the production Build variables to https://eurusd-v6-staging-keiu.onrender.com. When Worker Preview settings are configured, set the same variable in Preview build variables so preview bundles also call the V6 staging API. It is a public URL, not a secret.

Cloudflare Workers Builds uses the Build command to compile the Vite app, then the Deploy command to publish the Worker and static assets. The Preview command creates branch previews; it is not a production deployment. Keep the preview-build option enabled while testing this branch.

## Alternative static-file upload

The repository's GitHub Actions workflow builds the site and uploads a eurusd-v6-static-dist artifact containing frontend/dist/. This artifact is a fallback for Cloudflare's manual static-file upload route. Prefer Workers Builds for ongoing development because Git pushes can build and deploy the site automatically.

For manual upload, download the artifact from the successful V6 frontend build Actions run, extract it, and upload the contents of its dist directory—not the source repository and not the frontend source directory.

## Render CORS allowlist

The V6 API reads allowed browser origins from Render's CORS_ORIGINS environment variable. Once Cloudflare has assigned the Worker a workers.dev hostname:

1. Copy the exact HTTPS origin, for example https://eurusd-v6.<your-account-subdomain>.workers.dev.
2. Add that origin to the existing CORS_ORIGINS value on the V6 staging Render service.
3. Preserve all existing allowed origins; do not replace the variable blindly.
4. Redeploy the V6 staging API and test browser requests from the deployed Worker origin.

If a custom domain is attached later, add its exact HTTPS origin too. Do not use a wildcard origin as a shortcut.

## Frontend capabilities currently wired

The Cloudflare frontend is an independent product design, not a copy of the Floot app. It has five responsive workspaces:

- **Overview:** V6 service status, market-data quality by timeframe, source policy and AIRE health.
- **Forecast:** timestamped simulation path, empirical interval, probability summaries, technical context and experimental manual-only signal diagnostics.
- **Charts:** provider-selected OHLC candles, interactive candlestick display, EMA overlays, chart-analysis indicators and market structure.
- **Intelligence:** persisted currency-derived forecast, freshness, validation diagnostics, currency-feature/source metadata and AIRE model health.
- **Research:** Forecast Arena leaderboard/history, benchmark comparison and on-demand chronological forecast validation.

The mobile layout uses a persistent bottom tab bar with visible labels, touch-sized controls, responsive cards, readable type, safe-area padding and an installable PWA shell. The service worker caches only the frontend shell and static assets; it deliberately does not cache Render API or forecast responses.

The chart labels the Bybit EURUSDUSDT market separately as a USDT-settled perpetual derivative, not OTC spot EUR/USD. Research prices are not broker-executable bid/ask quotes.

## Validation before production

1. Connect the repository and deploy the v6-cloudflare-frontend branch as a Worker Preview.
2. Confirm the Cloudflare build and preview URL.
3. Add the exact Worker origin to Render CORS_ORIGINS, redeploy V6 staging, and reload the frontend.
4. Test all five tabs at phone and desktop widths. Verify loading, error, retry, empty and successful-data states.
5. Confirm chart provider labels and completed-candle filtering; confirm no stale API response is served from the service worker.
6. Confirm forecast calibration limitations and manual-only execution are visible.
7. Only after the preview is accepted should the production branch be changed to the chosen V6 integration branch and production routing/domain be enabled.

## Security and operational checks

- No API secrets or write credentials are included in browser assets.
- The frontend only calls existing V6 read endpoints and the user-initiated read-only validation endpoint.
- No broker order submission is implemented.
- Forecast, chart and research compute remains on Render behind its existing controls; the Workers deployment is static-asset delivery.
- Cloudflare preview origin and production origin must both be allowlisted in Render CORS when they are used.
- No V6 backend deployment, merge into v6-development, or Cloudflare production rollout is performed by the frontend build itself.
