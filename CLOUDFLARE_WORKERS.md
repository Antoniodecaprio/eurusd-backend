# EUR/USD V6 frontend on Cloudflare Workers Static Assets

## Product and runtime boundary

- Cloudflare Workers Static Assets serves the React/Vite single-page frontend. It does not host the Python forecasting engine.
- Render continues to run the FastAPI V6 backend, forecast simulations, model fitting, schedulers, and memory-intensive research workloads.
- The browser calls the same-origin Cloudflare Worker for the currency-derived chart endpoint. The Worker forwards only that allowlisted read request to Render and injects the protected `V6_SYNTHETIC_API_KEY`; the key is never shipped in browser assets.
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
| Production branch during staging | v6-development |
| Root directory (Advanced) | frontend |
| Build command | npm run build |
| Deploy command | npx wrangler deploy |
| Preview command | npx wrangler preview |
| Preview builds | Enabled |
| Build variable | VITE_API_BASE_URL=https://eurusd-v6-staging-keiu.onrender.com (remaining direct V6 API workspaces) |
| Worker variable | V6_API_BASE_URL=https://eurusd-v6-staging-keiu.onrender.com |
| Worker secret | V6_SYNTHETIC_API_KEY (must match the Render V6 service secret) |

Keep the project name consistent with the name field in frontend/wrangler.jsonc. Do not leave the Worker name as eurusd-backend; that is the repository name, not the frontend deployment name.

The frontend and Worker configuration now live on v6-development after PR #46. Set the Cloudflare Workers Builds production branch to v6-development so accepted V6 chart and frontend changes deploy from the integrated branch. Do not attach a custom domain until the staging Worker is verified.

Set VITE_API_BASE_URL in the production Build variables to https://eurusd-v6-staging-keiu.onrender.com. When Worker Preview settings are configured, set the same variable in Preview build variables so preview bundles also call the V6 staging API. It is a public URL, not a secret.

Cloudflare Workers Builds uses the Build command to compile the Vite app, then the Deploy command to publish the Worker and static assets. The Preview command creates branch previews; it is not a production deployment. Keep the preview-build option enabled while testing this branch.

## Alternative static-file upload

The repository's GitHub Actions workflow builds the site and uploads a eurusd-v6-static-dist artifact containing frontend/dist/. This artifact is a fallback for Cloudflare's manual static-file upload route. Prefer Workers Builds for ongoing development because Git pushes can build and deploy the site automatically.

For manual upload, download the artifact from the successful V6 frontend build Actions run, extract it, and upload the contents of its dist directory—not the source repository and not the frontend source directory.

## Render CORS allowlist

The V6 API reads allowed browser origins from Render's CORS_ORIGINS environment variable. Once Cloudflare has assigned the Worker a workers.dev hostname:

1. Copy the exact HTTPS origin, for example https://eurusd-v6.<your-account-subdomain>.workers.dev.
2. Keep that origin in the existing CORS_ORIGINS value on the V6 staging Render service for the remaining browser-to-Render workspaces.
3. Preserve all existing allowed origins; do not replace the variable blindly.
4. Redeploy the V6 staging API and test browser requests from the deployed Worker origin. The currency-derived chart path itself is same-origin through the Worker.

If a custom domain is attached later, add its exact HTTPS origin too. Do not use a wildcard origin as a shortcut.

## Frontend capabilities currently wired

The Cloudflare frontend is an independent product design, not a copy of the Floot app. It has five responsive workspaces:

- **Overview:** V6 service status, market-data quality by timeframe, source policy and AIRE health.
- **Forecast:** timestamped simulation path, empirical interval, probability summaries, technical context and experimental manual-only signal diagnostics.
- **Charts:** provider-selected OHLC candles, interactive candlestick display, EMA overlays, chart-analysis indicators and market structure.
- **Intelligence:** persisted currency-derived forecast, freshness, validation diagnostics, currency-feature/source metadata and AIRE model health.
- **Research:** Forecast Arena leaderboard/history, benchmark comparison and on-demand chronological forecast validation.

The mobile layout uses a persistent bottom tab bar with visible labels, touch-sized controls, responsive cards, readable type, safe-area padding and an installable PWA shell. The service worker caches only the frontend shell and static assets; it deliberately does not cache Render API or forecast responses.

The Charts workspace displays the existing currency-derived EUR/USD OHLC archive (GBP, JPY or CHF cross route) through the Worker proxy. It does not request TradingView market data, Twelve Data candles or Bybit candles. These are reconstructed midpoint candles from the existing BiQuote component-pair capture; they are not broker bid/ask quotes, and route agreement is not independent confirmation. The existing technical studies are calculated from completed derived candles only.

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


## Currency-derived chart proxy secret

Set the GitHub Actions repository secret `V6_SYNTHETIC_API_KEY` to the same value configured as `V6_SYNTHETIC_API_KEY` on the Render V6 staging service. The workflow writes it to the Worker as a Cloudflare secret immediately before deployment. Do not add this value to a Vite build variable, frontend source file, or committed `.dev.vars` file.

The Worker exposes only the read-only `/api/v6/synthetic-fx/chart-analysis` route, validates the route/timeframe/limit, and forwards the request to Render with the secret header. The endpoint is intended for the public chart UI; this shared server credential protects the backend origin but is not per-user authentication.

The derived chart route selector is GBP, JPY or CHF. The DIRECT route is excluded because it is the separate direct EUR/USD reference candle path, not a cross-currency-derived series. Only candles explicitly marked complete enter the chart and its indicator calculations. Model eligibility is displayed as metadata and does not silently filter the candles displayed on the chart.
