-- Run once in the Supabase SQL editor before enabling hosted Arena history.
create table if not exists public.arena_forecasts (
  id uuid primary key,
  issued_at timestamptz not null,
  target_at timestamptz not null,
  timeframe text not null check (timeframe = 'H1'),
  spot double precision not null,
  source text,
  payload jsonb not null,
  outcome jsonb,
  scored_at timestamptz
);
create index if not exists arena_forecasts_issued_at_idx
  on public.arena_forecasts (issued_at desc);
create index if not exists arena_forecasts_target_pending_idx
  on public.arena_forecasts (target_at) where outcome is null;
alter table public.arena_forecasts enable row level security;
-- Backend uses SUPABASE_SERVICE_ROLE_KEY. Never expose it to FlutterFlow.


-- Add exact statistical horizons and immutable origin keys for separate 24/72 H1 vintages.
alter table public.arena_forecasts
  add column if not exists horizon_bars integer not null default 72,
  add column if not exists origin_candle_open_utc timestamptz;

-- Preserve pre-existing source labels and make the source key non-null so
-- PostgREST can target the non-partial unique index via on_conflict.
update public.arena_forecasts set source = 'unknown' where source is null;
alter table public.arena_forecasts alter column source set default 'unknown';
alter table public.arena_forecasts alter column source set not null;

create index if not exists arena_forecasts_horizon_issued_idx
  on public.arena_forecasts (horizon_bars, issued_at desc);

drop index if exists public.arena_forecasts_origin_horizon_source_uidx;
create unique index arena_forecasts_origin_horizon_source_uidx
  on public.arena_forecasts (timeframe, horizon_bars, origin_candle_open_utc, source);

-- Durable attempt ledger. A row is committed before acquiring a lease or
-- starting model work; stale running rows are converted to explicit failures
-- on the next invocation after the recovery window has elapsed.
create table if not exists public.arena_cycle_attempts (
  id uuid primary key,
  request_id text not null unique,
  runner text not null,
  status text not null check (status in ('running','succeeded','failed','skipped_existing_lease','deferred')),
  timeframe text not null default 'H1' check (timeframe = 'H1'),
  horizon_bars integer not null check (horizon_bars in (24,72)),
  lease_key text not null,
  started_at timestamptz not null,
  completed_at timestamptz,
  origin_candle_open_utc timestamptz,
  cycle_id uuid,
  error_type text,
  error_message text,
  failure_reason text,
  details jsonb not null default '{}'::jsonb
);
create index if not exists arena_cycle_attempts_started_idx
  on public.arena_cycle_attempts (started_at desc);
create index if not exists arena_cycle_attempts_status_idx
  on public.arena_cycle_attempts (status, started_at desc);

alter table public.arena_cycle_attempts enable row level security;
revoke all on table public.arena_cycle_attempts from anon, authenticated;
grant all on table public.arena_cycle_attempts to service_role;

-- One immutable likely-range forecast per data source, route, history
-- construction, timeframe and completed origin candle.
create table if not exists public.chart_range_forecasts (
  id uuid primary key default gen_random_uuid(),
  provider text not null,
  route text not null,
  history_mode text not null,
  timeframe text not null check (timeframe in ('M15','H1','H4','D1')),
  origin_candle_open_utc timestamptz not null,
  issued_at timestamptz not null,
  target_candle_open_utc timestamptz not null,
  horizon_bars integer not null,
  origin_price double precision not null,
  median double precision not null,
  lower50 double precision not null,
  upper50 double precision not null,
  lower90 double precision not null,
  upper90 double precision not null,
  range_points jsonb not null,
  volatility_metric_pips double precision,
  volatility_bucket text not null default 'unknown',
  volatility_thresholds_pips jsonb not null default '{}'::jsonb,
  session_bucket text not null default 'unknown',
  session_bucket_timezone text not null default 'UTC_fixed_windows',
  news_day_status text not null default 'unknown',
  news_event_count integer,
  news_context jsonb not null default '{}'::jsonb,
  algorithm text not null,
  outcome jsonb,
  scored_at timestamptz,
  created_at timestamptz not null default now(),
  unique (provider, route, history_mode, timeframe, origin_candle_open_utc)
);
create index if not exists chart_range_forecasts_pending_idx
  on public.chart_range_forecasts (provider, route, history_mode, timeframe, target_candle_open_utc)
  where outcome is null;
create index if not exists chart_range_forecasts_issued_idx
  on public.chart_range_forecasts (provider, route, history_mode, timeframe, issued_at desc);

alter table public.chart_range_forecasts enable row level security;
revoke all on table public.chart_range_forecasts from anon, authenticated;
grant all on table public.chart_range_forecasts to service_role;
