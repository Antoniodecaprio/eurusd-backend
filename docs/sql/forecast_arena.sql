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
