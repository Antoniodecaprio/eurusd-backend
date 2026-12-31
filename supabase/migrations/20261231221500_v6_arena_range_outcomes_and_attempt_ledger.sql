-- V6 Forecast Arena attempt ledger and append-only chart-range outcomes.
-- Additive and re-runnable. This file is intentionally NOT applied by this PR.
begin;

-- 1) Extend the established Arena forecast journal without replacing it.
alter table public.arena_forecasts
  add column if not exists horizon_bars integer not null default 72,
  add column if not exists origin_candle_open_utc timestamptz;

update public.arena_forecasts
set source = 'unknown'
where source is null;

alter table public.arena_forecasts
  alter column source set default 'unknown',
  alter column source set not null;

create index if not exists arena_forecasts_horizon_issued_idx
  on public.arena_forecasts (horizon_bars, issued_at desc);

create unique index if not exists arena_forecasts_origin_horizon_source_uidx
  on public.arena_forecasts (timeframe, horizon_bars, origin_candle_open_utc, source);

-- 2) Durable run-attempt journal. The attempt is inserted before lease/model work.
create table if not exists public.arena_cycle_attempts (
  id uuid primary key,
  request_id text not null unique,
  runner text not null,
  status text not null,
  timeframe text not null default 'H1',
  horizon_bars integer not null,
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

do $$
begin
  if not exists (
    select 1 from pg_constraint
    where conname = 'arena_cycle_attempts_status_check'
      and conrelid = 'public.arena_cycle_attempts'::regclass
  ) then
    alter table public.arena_cycle_attempts
      add constraint arena_cycle_attempts_status_check
      check (status in ('running','succeeded','failed','skipped_existing_lease','deferred'));
  end if;
  if not exists (
    select 1 from pg_constraint
    where conname = 'arena_cycle_attempts_timeframe_check'
      and conrelid = 'public.arena_cycle_attempts'::regclass
  ) then
    alter table public.arena_cycle_attempts
      add constraint arena_cycle_attempts_timeframe_check check (timeframe = 'H1');
  end if;
  if not exists (
    select 1 from pg_constraint
    where conname = 'arena_cycle_attempts_horizon_check'
      and conrelid = 'public.arena_cycle_attempts'::regclass
  ) then
    alter table public.arena_cycle_attempts
      add constraint arena_cycle_attempts_horizon_check check (horizon_bars in (24,72));
  end if;
end $$;

create index if not exists arena_cycle_attempts_started_idx
  on public.arena_cycle_attempts (started_at desc);
create index if not exists arena_cycle_attempts_status_idx
  on public.arena_cycle_attempts (status, started_at desc);

alter table public.arena_cycle_attempts enable row level security;
revoke all on table public.arena_cycle_attempts from anon, authenticated;
grant select, insert, update on table public.arena_cycle_attempts to service_role;

-- 3) Immutable H1 no-drift range forecasts. One origin per source identity.
create table if not exists public.chart_range_forecasts (
  id uuid primary key default gen_random_uuid(),
  provider text not null,
  route text not null,
  history_mode text not null,
  timeframe text not null,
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
  created_at timestamptz not null default now()
);

alter table public.chart_range_forecasts
  add column if not exists provider text,
  add column if not exists route text,
  add column if not exists history_mode text,
  add column if not exists timeframe text,
  add column if not exists origin_candle_open_utc timestamptz,
  add column if not exists issued_at timestamptz,
  add column if not exists target_candle_open_utc timestamptz,
  add column if not exists horizon_bars integer,
  add column if not exists origin_price double precision,
  add column if not exists median double precision,
  add column if not exists lower50 double precision,
  add column if not exists upper50 double precision,
  add column if not exists lower90 double precision,
  add column if not exists upper90 double precision,
  add column if not exists range_points jsonb,
  add column if not exists volatility_metric_pips double precision,
  add column if not exists volatility_bucket text not null default 'unknown',
  add column if not exists volatility_thresholds_pips jsonb not null default '{}'::jsonb,
  add column if not exists session_bucket text not null default 'unknown',
  add column if not exists session_bucket_timezone text not null default 'UTC_fixed_windows',
  add column if not exists news_day_status text not null default 'unknown',
  add column if not exists news_event_count integer,
  add column if not exists news_context jsonb not null default '{}'::jsonb,
  add column if not exists algorithm text,
  add column if not exists created_at timestamptz not null default now();

do $$
begin
  if not exists (
    select 1 from pg_constraint
    where conname = 'chart_range_forecasts_timeframe_check'
      and conrelid = 'public.chart_range_forecasts'::regclass
  ) then
    alter table public.chart_range_forecasts
      add constraint chart_range_forecasts_timeframe_check
      check (timeframe in ('M15','H1','H4','D1'));
  end if;
  if not exists (
    select 1 from pg_constraint
    where conname = 'chart_range_forecasts_horizon_check'
      and conrelid = 'public.chart_range_forecasts'::regclass
  ) then
    alter table public.chart_range_forecasts
      add constraint chart_range_forecasts_horizon_check
      check (horizon_bars in (10,18,24,32));
  end if;
end $$;

create unique index if not exists chart_range_forecasts_origin_uidx
  on public.chart_range_forecasts (provider, route, history_mode, timeframe, origin_candle_open_utc);
create index if not exists chart_range_forecasts_issued_idx
  on public.chart_range_forecasts (provider, route, history_mode, timeframe, issued_at desc);

alter table public.chart_range_forecasts enable row level security;
revoke all on table public.chart_range_forecasts from anon, authenticated;
grant select, insert on table public.chart_range_forecasts to service_role;
revoke update, delete, truncate on table public.chart_range_forecasts from service_role;

-- 4) Append-only outcomes. Forecast rows are never updated after issuance.
create table if not exists public.chart_range_outcomes (
  forecast_id uuid primary key
    references public.chart_range_forecasts(id) on delete restrict,
  scored_at timestamptz not null default now(),
  outcome jsonb not null,
  interval_score_50_pips double precision,
  interval_score_90_pips double precision
);

create index if not exists chart_range_outcomes_scored_at_idx
  on public.chart_range_outcomes (scored_at desc);

alter table public.chart_range_outcomes enable row level security;
revoke all on table public.chart_range_outcomes from anon, authenticated;
revoke update, delete, truncate on table public.chart_range_outcomes from service_role;
grant select, insert on table public.chart_range_outcomes to service_role;

comment on table public.arena_cycle_attempts is
  'Appendable operational attempt journal for Forecast Arena runs.';
comment on table public.chart_range_forecasts is
  'Immutable scheduled H1 no-drift range forecast vintages.';
comment on table public.chart_range_outcomes is
  'Append-only realised outcomes for immutable chart_range_forecasts vintages.';

commit;
