-- Shadow-only H1 range research tables.
-- Additive only. This migration is intentionally NOT executed by the PR.
begin;

-- One row per live forecast, written before its outcome exists.
create table if not exists public.shadow_range_forecasts (
  id uuid primary key default gen_random_uuid(),
  source text not null check (source in ('gbp_derived','twelve_data')),
  horizon_bars integer not null check (horizon_bars in (10,24)),
  origin_candle_open_utc timestamptz not null,
  target_candle_open_utc timestamptz not null,
  issued_at timestamptz not null,
  origin_price double precision not null,
  algorithm text not null,
  bands jsonb not null,
  unique (source, horizon_bars, origin_candle_open_utc)
);

create table if not exists public.shadow_range_outcomes (
  forecast_id uuid primary key
    references public.shadow_range_forecasts(id) on delete restrict,
  scored_at timestamptz not null,
  outcome jsonb not null
);

alter table public.shadow_range_forecasts enable row level security;
alter table public.shadow_range_outcomes enable row level security;
revoke all on table public.shadow_range_forecasts from anon, authenticated, service_role;
revoke all on table public.shadow_range_outcomes from anon, authenticated, service_role;
grant select, insert on table public.shadow_range_forecasts to service_role;
grant select, insert on table public.shadow_range_outcomes to service_role;

commit;
