# Forecast Arena deployment notes

## Models and evidence-based combinations

The Arena freezes the selected baseline, OU candidate, MSM, TAR/SETAR, ARIMA
and macro fair-value candidates. BMA and AFC are supplementary predictive
mixtures; neither executes trades.

BMA uses equal prior model probabilities and updates posterior model weights
from cumulative prequential continuous log predictive density scores. AFC uses
exponentially time-decayed Brier performance with a 10-day half-life. Both
learn only from matured outcomes issued before the current forecast.

Because six-hour vintages share a 72-hour outcome window, the weight learner
keeps at most one observation per non-overlapping 72-hour interval. It also
compares candidates on identical forecast origins so a model cannot gain an
advantage merely because fewer of its forecasts were scored. At least eight
independent matured common-origin observations are required before weights
move away from equal priors. Learned weights are shrunk toward equal priors
and retain a small weight floor. Insufficient evidence means equal weights,
not a claimed winner. These combinations remain research methods; they are
not proof of superior performance.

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

Use GitHub Actions workflow `.github/workflows/forecast-arena.yml`, not a
Render Cron Job. Add these repository Actions secrets:

- `V6_ARENA_BASE_URL`: Render V6 staging service base URL, without trailing slash.
- `V6_ARENA_CRON_SECRET`: a long random secret, identical to the Render
  environment variable of the same name.

Set `V6_ARENA_CRON_SECRET` on Render too. The workflow settles matured
forecasts first, then issues a new frozen forecast every six hours (UTC).
Mutation endpoints reject missing or incorrect secrets. Keep this secret out
of source code, logs, FlutterFlow and client-side applications.

The workflow supports manual dispatch. Scheduled runs are gated by the repository
Actions variable `V6_ARENA_SCHEDULE_ENABLED`; leave it unset or false until a
manual cycle has written and read a record from Supabase successfully. After
validation, set it to the string `true` to activate the six-hour schedule.

## API

- `POST /v6/arena/run` — protected; issues and stores a frozen 72-hour forecast.
- `POST /v6/arena/settle` — protected; scores matured forecast vintages.
- `GET /v6/arena/history?days=28` — reads frozen vintages and outcomes.
- `GET /v6/arena/leaderboard?days=28` — reports matured model scores.

## Scoring and limitations

Each vintage targets the first completed H1 close at or after 72 hours from
issuance. Six-hour vintages overlap and are not independent observations.
Leaderboard metrics are descriptive, not formal significance tests. Require
at least 30 effectively independent matured outcomes before declaring a
champion. Use Brier score as the primary probability score, with MAE,
calibration and interval coverage/width as safeguards.

Macro fair value uses FRED CPIAUCSL, euro-area HICP CP0000EZ19M086NEST and
DEXUSEU. It is a PPP-style research candidate, not an executable target, and
does not yet incorporate interest-rate differentials or policy expectations.
Trading and broker execution remain disabled.
