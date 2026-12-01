-- Run once in the Supabase SQL editor for the EUR/USD V6 project.
-- Keep this table separate from immutable forecast vintages.
create table if not exists public.currency_observations (
    id bigint generated always as identity primary key,
    pair text not null check (pair in (
        'EURGBP','EURJPY','EURCHF','EURAUD',
        'USDJPY','USDCHF','USDCAD','GBPUSD','AUDUSD'
    )),
    timeframe text not null check (timeframe in ('M15','H1','H4','D1')),
    observed_at timestamptz not null,
    close double precision not null check (close > 0),
    provider text not null,
    provider_source text not null,
    provider_family text not null,
    captured_at timestamptz not null default now(),
    constraint currency_observations_natural_key
        unique (pair, timeframe, observed_at, provider_family)
);

create index if not exists currency_observations_pair_tf_time_idx
    on public.currency_observations (pair, timeframe, observed_at);

alter table public.currency_observations enable row level security;

-- Do not create anon/authenticated policies. Backend accesses this table
-- exclusively using SUPABASE_SERVICE_ROLE_KEY, which bypasses RLS.
revoke all on public.currency_observations from anon, authenticated;
grant select, insert, update on public.currency_observations to service_role;
grant usage, select on sequence public.currency_observations_id_seq to service_role;

comment on table public.currency_observations is
    'Observed FX cross-pair closes with provider provenance; research archive, not executable quotes.';
