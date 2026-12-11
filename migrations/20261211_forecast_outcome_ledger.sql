-- V4.4 forecast outcome ledger. Resolution is based on completed H1 bar count,
-- not elapsed clock hours, so weekends and market closures do not consume horizon bars.
-- Review and apply manually only after confirming the Supabase project and backup.
create table if not exists public.forecast_outcome_ledger (
    forecast_id uuid primary key default gen_random_uuid(),
    created_at timestamptz not null default now(),
    forecast_origin_utc timestamptz not null,
    target_time_utc timestamptz not null,
    realized_time_utc timestamptz,
    origin_price double precision not null check (origin_price > 0),
    target_price double precision check (target_price is null or target_price > 0),
    probability_up double precision not null check (probability_up >= 0 and probability_up <= 1),
    horizon_hours double precision not null check (horizon_hours > 0),
    horizon_candles integer not null check (horizon_candles > 0),
    origin_source text not null,
    outcome_source text,
    outcome_status text not null default 'pending'
        check (outcome_status in ('pending', 'resolved', 'unscorable')),
    resolution_method text not null,
    resolution_note text,
    resolved_at timestamptz,
    constraint forecast_outcome_time_order check (target_time_utc > forecast_origin_utc),
    constraint forecast_outcome_resolution_consistency check (
        (outcome_status = 'resolved' and target_price is not null and realized_time_utc is not null)
        or outcome_status <> 'resolved'
    )
);

create unique index if not exists forecast_outcome_dedup_idx
    on public.forecast_outcome_ledger (forecast_origin_utc, horizon_hours, origin_source);

create index if not exists forecast_outcome_pending_target_idx
    on public.forecast_outcome_ledger (target_time_utc)
    where outcome_status = 'pending';

create index if not exists forecast_outcome_resolved_origin_idx
    on public.forecast_outcome_ledger (forecast_origin_utc)
    where outcome_status = 'resolved';

alter table public.forecast_outcome_ledger enable row level security;
-- No anon/authenticated policies are created. Access is server-side only
-- through the existing backend service credential.
