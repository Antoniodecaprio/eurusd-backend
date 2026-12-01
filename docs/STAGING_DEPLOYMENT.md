# EUR/USD Forecast Arena — staging deployment runbook

## Deployment target
Create or select a **separate Render Web Service for staging**. Do not repoint the production service.

- Repository: `Antoniodecaprio/eurusd-backend`
- Staging branch: `feature/forecast-arena-aire-foundation`
- Runtime: Python 3.11
- Build command: `pip install -r requirements.txt && pip install -r requirements-v6.txt`
- Start command: `uvicorn v6_app:app --host 0.0.0.0 --port $PORT`
- Health check path: `/health`

## Required environment configuration

Set these in the staging service only:

- `SUPABASE_URL`: staging Supabase project URL.
- `SUPABASE_SERVICE_ROLE_KEY`: staging service-role key; keep secret and never put it in FlutterFlow or client code.
- `V6_ARENA_CRON_SECRET`: long random secret used by protected Arena and AIRE job endpoints.
- `TWELVE_DATA_KEY`: optional provider key, if staging market-data tests should use Twelve Data.
- `CORS_ORIGINS`: explicitly allowed staging frontend origins, comma-separated.

Do not copy production database credentials into staging. Keep `V6_ARENA_SCHEDULE_ENABLED` unset/false initially.

## Database setup

In the staging Supabase SQL editor, apply in this order:

1. `docs/sql/forecast_arena.sql`
2. `docs/sql/aire.sql`

Do not apply either migration to production as part of this staging exercise.

## First-deploy verification

After Render reports the service as live, verify:

1. `GET /` identifies `environment=staging`, `mode=research_only` and `trading_enabled=false`.
2. `GET /health` returns HTTP 200.
3. `GET /v6/status` lists the six canonical registered models and shows scheduler disabled.
4. `GET /v6/aire/architecture` lists four standalone systems and two supplementary systems; reflection is read-only.
5. `GET /v6/aire/health` returns model health. Before any Arena cycles, models may correctly show `not_observed`.
6. With the staging cron secret, manually trigger one protected Arena cycle and verify the immutable forecast vintage and corresponding `aire_model_runs` rows in staging Supabase.
7. Trigger one protected AIRE reflection and verify one daily report in `aire_reflection_reports`; repeating it on the same UTC date must not create a duplicate.
8. Verify logs, response times, provider freshness and error isolation. In particular, a slow MSM must not gate ARIMA.

## Schedule activation gate

Only after all checks pass, configure GitHub Actions secrets:

- `V6_ARENA_BASE_URL`: the staging service base URL.
- `V6_ARENA_CRON_SECRET`: same secret as the staging Render service.

Then set the repository variable `V6_ARENA_SCHEDULE_ENABLED=true` to enable the staging six-hour Arena cycle and daily AIRE reflection. Keep this variable false until explicit staging approval.

## Safety boundary

This is a research/observability staging service. No broker execution, live trading, automatic model promotion or production mutation is enabled. Staging results do not establish predictive profitability; the system needs matured forecast vintages and repeated settlement cycles before performance conclusions are justified.
