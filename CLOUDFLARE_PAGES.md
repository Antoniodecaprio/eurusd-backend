# V6 frontend hosting on Cloudflare Pages

## Architecture

- Cloudflare Pages serves the static React/Vite frontend from `frontend/dist`.
- Render continues to run the FastAPI V6 research/forecasting API. Do not move Python model fitting, simulations, schedulers, or retained research caches into Cloudflare Workers.
- The browser calls Render directly over HTTPS. No Worker proxy is required for the initial release.
- Supabase remains the persistence layer used by the backend.

## Pages project settings

Create a Pages project connected to this repository and configure:

| Setting | Value |
|---|---|
| Production branch | `v6-cloudflare-frontend` initially; change to `v6-development` after the frontend is accepted |
| Root directory | `frontend` |
| Framework preset | Vite |
| Build command | `npm run build` |
| Build output directory | `dist` |
| Environment variable | `VITE_API_BASE_URL=https://eurusd-v6-staging-keiu.onrender.com` |

The `frontend/public/_redirects` file routes client-side paths to the SPA entry point.

## Required Render CORS step

The V6 API currently builds its allowed-origin list from the Render environment variable `CORS_ORIGINS`. The default is an empty list. After Cloudflare Pages creates the project URL, add that exact origin (scheme + hostname, no trailing path) to the existing `CORS_ORIGINS` value on the V6 staging Render service. Preserve any already-approved origins; do not replace them blindly. For a custom domain, add that exact HTTPS origin too. Keep credentials disabled unless the browser actually needs cookie-based authentication.

The frontend only issues GET requests in this initial dashboard. It reads `/health`, `/v6/status`, and `/v6/market-quality`; the market-quality endpoint is a provider-data check and may take longer than the lightweight health check.

## Deployment and validation

1. In Cloudflare Dashboard, open **Workers & Pages → Create application → Pages → Connect to Git**.
2. Authorize the Cloudflare GitHub app for `Antoniodecaprio/eurusd-backend` only.
3. Set the project settings above and deploy the `v6-cloudflare-frontend` branch as a staging preview.
4. Add the generated Pages origin to Render `CORS_ORIGINS` and redeploy the V6 staging API.
5. Verify the Pages build, browser console, `/health`, `/v6/status`, and all four market-quality rows. Confirm that a failed market-data request is shown as degraded/offline, never as a successful live forecast.
6. Only after the preview passes should the Pages production branch be changed to the accepted V6 branch and a custom domain attached.

## Security and operational boundaries

- Never put Twelve Data, Supabase service-role, or other backend secrets in `VITE_*` variables; Vite embeds those values in public browser assets.
- Do not expose a Render cron secret or any backend write credential to the browser.
- Cloudflare Pages static hosting does not consume the Workers 128 MB runtime memory limit. The frontend JavaScript runs in the user's browser; Render remains responsible for model compute and memory.
- Keep expensive forecast and research calls behind existing V6 admission controls. Do not poll heavy endpoints on a short timer.
- This repository remains backend + frontend in one repo. Render's service root and start command must remain configured for the backend, not the `frontend` directory.

## Current scope

This first Cloudflare-ready frontend is an operational dashboard for API state, market-data quality, provider provenance and research safeguards. Forecast, chart, intelligence and research workspaces are placeholders until their API contracts are wired and validated; the interface deliberately does not fabricate forecasts or trade signals.
