-- V6 Stacked Intelligence: persistent source snapshots and focus decisions.
-- Apply after forecast_arena.sql and aire.sql in the EXISTING Supabase project.
-- These tables are additive; they do not replace Arena or AIRE records.
create table if not exists public.v6_data_snapshots (
  snapshot_id text primary key,
  symbol text not null,
  timeframe text not null,
  provider text not null,
  provider_family text not null,
  upstream_sources jsonb not null default '[]'::jsonb,
  independence_status text not null check (independence_status in ('provider_declared','derived','unknown')),
  retrieved_at timestamptz not null,
  observation_count integer not null check (observation_count > 0),
  first_observation_at timestamptz,
  last_observation_at timestamptz,
  quality jsonb not null default '{}'::jsonb,
  observations jsonb not null default '[]'::jsonb,
  chunk_count integer not null default 0 check (chunk_count >= 0),
  schema_version text not null default '1.0',
  created_at timestamptz not null default now()
);
create index if not exists v6_data_snapshots_recent_idx
  on public.v6_data_snapshots (symbol, timeframe, retrieved_at desc);
create index if not exists v6_data_snapshots_provider_idx
  on public.v6_data_snapshots (provider_family, retrieved_at desc);

-- Content-addressed observation chunks are shared by snapshots when unchanged.
create table if not exists public.v6_data_observation_chunks (
  chunk_id text primary key,
  provider_family text not null,
  timeframe text not null,
  observation_count integer not null check (observation_count > 0),
  observations jsonb not null,
  created_at timestamptz not null default now()
);
create table if not exists public.v6_snapshot_chunk_links (
  snapshot_id text not null references public.v6_data_snapshots(snapshot_id) on delete cascade,
  chunk_id text not null references public.v6_data_observation_chunks(chunk_id),
  chunk_index integer not null check (chunk_index >= 0),
  primary key (snapshot_id, chunk_index),
  unique (snapshot_id, chunk_id)
);
create index if not exists v6_snapshot_chunk_links_chunk_idx
  on public.v6_snapshot_chunk_links (chunk_id);

create table if not exists public.v6_source_series_snapshots (
  snapshot_id text primary key,
  series_id text not null,
  provider text not null,
  retrieved_at timestamptz not null,
  observation_count integer not null check (observation_count > 0),
  first_observation_at timestamptz,
  last_observation_at timestamptz,
  observations jsonb not null,
  schema_version text not null default '1.0',
  created_at timestamptz not null default now()
);
create index if not exists v6_source_series_recent_idx
  on public.v6_source_series_snapshots (series_id, retrieved_at desc);

create table if not exists public.v6_focus_decisions (
  decision_id text primary key,
  snapshot_id text not null references public.v6_data_snapshots(snapshot_id),
  generated_at timestamptz not null,
  focus_score double precision not null check (focus_score >= 0 and focus_score <= 1),
  priority text not null check (priority in ('normal','high','critical')),
  compute_profile text not null default 'standard' check (compute_profile in ('standard','expanded_diagnostics')),
  attention_areas jsonb not null default '[]'::jsonb,
  metrics jsonb not null default '{}'::jsonb,
  governance jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);
create index if not exists v6_focus_decisions_recent_idx
  on public.v6_focus_decisions (generated_at desc);

alter table public.v6_data_snapshots enable row level security;
alter table public.v6_data_observation_chunks enable row level security;
alter table public.v6_snapshot_chunk_links enable row level security;
alter table public.v6_focus_decisions enable row level security;
alter table public.v6_source_series_snapshots enable row level security;
revoke all on public.v6_data_snapshots, public.v6_data_observation_chunks, public.v6_snapshot_chunk_links, public.v6_focus_decisions, public.v6_source_series_snapshots from anon, authenticated;
grant all on public.v6_data_snapshots, public.v6_data_observation_chunks, public.v6_snapshot_chunk_links, public.v6_focus_decisions, public.v6_source_series_snapshots to service_role;
