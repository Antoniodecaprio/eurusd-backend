-- Shadow-only H1 realised-variance range research tables.
-- Additive only. This migration is intentionally NOT executed by the PR.
begin;

create table if not exists public.shadow_range_forecasts (
  id uuid primary key default gen_random_uuid(),
  source text not null,
  timeframe text not null default 'H1',
  horizon_bars integer not null,
  origin_candle_open_utc timestamptz not null,
  computed_at timestamptz not null,
  algorithm text not null,
  forecast jsonb not null,
  created_at timestamptz not null default now(),
  constraint shadow_range_forecasts_source_check
    check (source in ('gbp_derived','twelve_data')),
  constraint shadow_range_forecasts_timeframe_check
    check (timeframe = 'H1'),
  constraint shadow_range_forecasts_horizon_check
    check (horizon_bars in (10,24)),
  constraint shadow_range_forecasts_origin_unique
    unique (source,timeframe,horizon_bars,origin_candle_open_utc)
);

create index if not exists shadow_range_forecasts_issued_idx
  on public.shadow_range_forecasts (source,horizon_bars,computed_at desc);

create table if not exists public.shadow_range_outcomes (
  source text not null,
  timeframe text not null default 'H1',
  horizon_bars integer not null,
  origin_candle_open_utc timestamptz not null,
  scored_at timestamptz not null,
  actual_log_variance double precision not null,
  model_interval_score_50 double precision,
  model_interval_score_90 double precision,
  model_covered_50 boolean,
  model_covered_90 boolean,
  baseline_interval_score_50 double precision,
  baseline_interval_score_90 double precision,
  baseline_covered_50 boolean,
  baseline_covered_90 boolean,
  created_at timestamptz not null default now(),
  primary key (source,timeframe,horizon_bars,origin_candle_open_utc),
  constraint shadow_range_outcomes_source_check
    check (source in ('gbp_derived','twelve_data')),
  constraint shadow_range_outcomes_timeframe_check
    check (timeframe = 'H1'),
  constraint shadow_range_outcomes_horizon_check
    check (horizon_bars in (10,24)),
  constraint shadow_range_outcomes_forecast_fk
    foreign key (source,timeframe,horizon_bars,origin_candle_open_utc)
    references public.shadow_range_forecasts
      (source,timeframe,horizon_bars,origin_candle_open_utc)
    on delete restrict
);

create index if not exists shadow_range_outcomes_scored_idx
  on public.shadow_range_outcomes (source,horizon_bars,scored_at desc);

alter table public.shadow_range_forecasts enable row level security;
alter table public.shadow_range_outcomes enable row level security;
revoke all on table public.shadow_range_forecasts from anon, authenticated;
revoke all on table public.shadow_range_outcomes from anon, authenticated;
grant select, insert on table public.shadow_range_forecasts to service_role;
grant select, insert on table public.shadow_range_outcomes to service_role;
revoke update, delete, truncate on table public.shadow_range_forecasts from service_role;
revoke update, delete, truncate on table public.shadow_range_outcomes from service_role;

comment on table public.shadow_range_forecasts is
  'Immutable H1 shadow ridge forecasts of next-10/24-bar log realised variance; never consumed by chart/API output.';
comment on table public.shadow_range_outcomes is
  'Append-only matured outcomes and interval scores for shadow forecasts versus the existing chart-range variance baseline.';

commit;
