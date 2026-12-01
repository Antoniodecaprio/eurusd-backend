# V6 stacked intelligence — deployment and verification runbook

## Deployment topology

AIRE, the Unified Data Fabric, Persistent Intelligence Memory and Focus Engine are modules inside the existing V6 FastAPI application. They are served by the existing V6 Render service using:

`uvicorn v6_app:app --host 0.0.0.0 --port $PORT`

No second production Render service and no separate production Supabase project are required. The branch is the integration/staging boundary; the production deployment is not changed by this work.

For safe pre-production verification, use an existing Render preview/branch environment if available. A separate temporary Render staging service and isolated Supabase database/project are optional safety tools, not architectural requirements. The SQL migrations in this repository explicitly create objects in `public`; do not claim schema isolation by merely setting a search path.

## Existing service configuration

The integrated V6 service uses its existing environment and provider credentials. Required for persistent Arena/AIRE/intelligence operation:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY` — backend only; never expose to FlutterFlow or a client
- `V6_ARENA_CRON_SECRET` — protects scheduled Arena and reflection endpoints

Optional provider configuration includes `TWELVE_DATA_KEY`, `FRED_API_KEY` and other provider keys already used by V6. Do not create duplicate production credentials solely for AIRE.

Keep `V6_ARENA_SCHEDULE_ENABLED` unset/false until all verification gates pass. The six-hour Arena and daily reflection workflows use the same existing V6 base URL and cron secret.

## Database migration

The migrations are additive and target the existing Supabase project. Apply in this order only after review and with a recoverable database backup:

1. `docs/sql/forecast_arena.sql`
2. `docs/sql/aire.sql`
3. `docs/sql/intelligence_fabric.sql`

For staging tests, use a Supabase development branch or an isolated test project if available. Because the SQL currently targets `public`, do not run these migrations against production merely to test the feature. No migration has been applied by this code change.

## Verification sequence

1. Run the repository CI and Python tests.
2. Confirm `GET /health` returns HTTP 200.
3. Confirm `GET /v6/status` reports the six accepted systems: ARIMA, MSM, TAR/SETAR, Macro Fair Value, BMA and AFC.
4. Confirm `GET /v6/aire/architecture` reports reflection as read-only and automatic promotion/trading disabled.
5. Confirm `GET /v6/intelligence/memory` and `GET /v6/intelligence/focus` respond with an explicit unavailable status if credentials/migrations are absent, not fabricated data.
6. In an isolated database, run one protected Arena cycle. Verify its immutable forecast vintage, source snapshot and focus decision.
7. Verify AIRE model-run telemetry and daily reflection persistence.
8. Test provider outages, stale candles, duplicated/invalid observations and slow model execution. AIRE or focus failures must not block independent model forecasts.

## Scheduling gate

Only after the checks above, configure the existing GitHub Actions secrets `V6_ARENA_BASE_URL` and `V6_ARENA_CRON_SECRET` to point to the approved V6 environment. Then explicitly enable `V6_ARENA_SCHEDULE_ENABLED=true`. Do not enable production schedules as part of branch development.

## Safety and governance

- No broker execution, live trading or autonomous position management.
- Focus decisions allocate research attention only; they cannot gate standalone models or change BMA/AFC weights.
- Reflection produces evidence-backed proposals; it cannot silently mutate or promote production models.
- Forecasts and data snapshots are immutable, content-addressed evidence.
- Unknown source lineage remains unknown. BiQuote must not be treated as independent until upstream provenance is verified.
- A deployment is not evidence of predictive profitability; matured outcomes and leakage-safe validation are required.