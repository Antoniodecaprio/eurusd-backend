# Forecast Arena deployment notes

## Models
The Arena runs the incumbent OU/adaptive forecast plus standalone MSM, TAR/SETAR,
ARIMA and macro fair value. BMA and AFC are separate supplementary forecasts.
Unavailable candidates remain visible with a reason and do not block other models.

BMA currently uses an equal-prior predictive mixture moment match. AFC starts
with equal weights until matured historical records are available. Neither is
performance-adaptive yet; do not label them adaptive until matured outcomes
are used to estimate weights without leakage.

## Persistence
For hosted durable history, create the table using docs/sql/forecast_arena.sql,
then set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in Render. Never expose the
service-role key to FlutterFlow or a public client.

Without Supabase, the Arena uses SQLite at /tmp/eurusd_forecast_arena.sqlite3.
That is a development fallback and is ephemeral on Render unless a persistent
disk is mounted and ARENA_SQLITE_PATH points to it.

## Six-hour schedule
Create a Render Cron Job using this repository/branch and requirements-v6.txt,
with command python -m v6.arena_job and a six-hour UTC schedule. The job settles
matured 72-hour records and issues a new frozen forecast only when six hours
have elapsed since the previous cycle.

Manual API endpoints:
- POST /v6/arena/run
- POST /v6/arena/settle
- GET /v6/arena/history?days=28
- GET /v6/arena/leaderboard?days=28

## Scoring and caveats
Each vintage is frozen at issue time and targets the first completed H1 close
at or after 72 hours. Overlapping six-hour vintages are retained but are not
independent observations. Leaderboard metrics are descriptive, not formal
significance tests. Require adequate matured sample size before declaring a
champion.

The first leaderboard sorts by Brier score with MAE secondary. A production
champion rule still needs block-bootstrap uncertainty, probability calibration,
interval coverage/width and a predeclared minimum effective sample size.

Macro fair value currently uses FRED CPIAUCSL, euro-area HICP
CP0000EZ19M086NEST and DEXUSEU. It is a PPP-style candidate, not an executable
target, and does not yet incorporate interest-rate differentials or policy
expectations. Trading remains disabled.
