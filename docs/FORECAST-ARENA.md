# Forecast Arena deployment notes

## Models and evidence-based combinations

The Arena freezes the incumbent selected forecast, OU candidate, MSM, TAR/SETAR,
ARIMA and macro fair-value candidates. BMA and AFC are supplementary predictive
mixtures; neither executes trades.

BMA uses equal prior model probabilities and updates posterior model weights
from cumulative prequential Bernoulli log predictive scores. AFC uses
exponentially time-decayed Brier performance with a 10-day half-life. Both use
only matured outcomes from forecasts issued before the current forecast.

The weighting routine excludes overlapping 72-hour forecast windows when
counting evidence, requires at least 8 independent matured observations per
candidate before learning from that candidate, shrinks estimates toward equal
prior weights, and applies a small weight floor. If evidence is insufficient,
weights remain equal and diagnostics identify the minimum evidence threshold.
These are adaptive research combinations, not proof of superior performance.
The leaderboard remains provisional until at least 30 effectively independent
matured outcomes are available.

## Persistence

Supabase is the only supported Arena storage. Set `SUPABASE_URL` and
`SUPABASE_SERVICE_ROLE_KEY` on the Render V6 service. Never expose the
service-role key to FlutterFlow or a public client.

There is no SQLite or filesystem fallback. Missing credentials, network errors,
or database errors fail the Arena operation; the system must never report a
forecast as recorded unless the Supabase insert succeeds.

Create the table once using `docs/sql/forecast_arena.sql`. The backend sends
the key in both the `apikey` and Bearer authorization headers. RLS remains
enabled; the backend credential is server-side only.

## Free six-hour schedule and endpoint security

Use GitHub Actions workflow `.github/workflows/forecast-arena.yml`, not a paid
Render Cron Job. Add these repository Actions secrets:

- `V6_ARENA_BASE_URL`: base URL of the Render V6 staging service, without a
  trailing slash.
- `V6_ARENA_CRON_SECRET`: a long random secret, identical to the Render
  environment variable of the same name.

Set `V6_ARENA_CRON_SECRET` on Render as well. The workflow calls settlement
first and then issues a new frozen forecast every six hours (UTC). The API
mutation endpoints reject missing or incorrect secrets. Keep this secret out
of source code, logs, FlutterFlow and client-side applications.

The workflow supports manual dispatch for controlled testing. Do not enable
the schedule until a manual cycle has been shown to write and read a record
from Supabase successfully.

## API

- `POST /v6/arena/run` — protected; issues and stores a frozen 72-hour forecast.
- `POST /v6/arena/settle` — protected; scores matured forecast vintages.
- `GET /v6/arena/history?days=28` — reads frozen vintages and outcomes.
- `GET /v6/arena/leaderboard?days=28` — reports matured model scores.

## Scoring and caveats

Each forecast vintage targets the first completed H1 close at or after 72 hours
from issuance. Six-hour vintages overlap and are not independent observations.
The weight learner therefore de-overlaps historical windows before updating
weights. Leaderboard metrics are descriptive; do not declare a winner from a
small sample. Use Brier score as the primary probability score, with MAE,
calibration and interval coverage/width as safeguards.

Macro fair value uses FRED CPIAUCSL, euro-area HICP CP0000EZ19M086NEST and
DEXUSEU. It is a PPP-style research candidate, not an executable target, and
does not yet incorporate interest-rate differentials or policy expectations.
Trading and broker execution remain disabled.
