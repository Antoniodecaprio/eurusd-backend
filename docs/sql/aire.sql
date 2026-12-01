-- AIRE persistence and atomic lease protection.
-- Apply after docs/sql/forecast_arena.sql in the Supabase SQL editor.
create table if not exists public.aire_model_runs (
  id uuid primary key,
  cycle_id uuid not null,
  model_id text not null,
  status text not null check (status in ('succeeded','failed','skipped','not_implemented')),
  started_at timestamptz not null,
  completed_at timestamptz not null,
  duration_ms double precision not null check (duration_ms >= 0),
  forecast jsonb,
  error_type text,
  error_message text,
  created_at timestamptz not null default now(),
  unique (cycle_id, model_id)
);
create index if not exists aire_model_runs_latest_idx
  on public.aire_model_runs (model_id, completed_at desc);

create table if not exists public.aire_reflection_reports (
  report_id uuid primary key,
  generated_at timestamptz not null,
  window_start timestamptz not null,
  window_end timestamptz not null,
  evidence_count integer not null check (evidence_count >= 0),
  findings jsonb not null default '[]'::jsonb,
  proposals jsonb not null default '[]'::jsonb,
  limitations jsonb not null default '[]'::jsonb,
  promotion_authorized boolean not null default false check (promotion_authorized = false),
  created_at timestamptz not null default now()
);
create index if not exists aire_reflection_latest_idx
  on public.aire_reflection_reports (generated_at desc);

create table if not exists public.aire_job_leases (
  job_key text primary key,
  owner_token uuid not null,
  lease_expires_at timestamptz not null,
  updated_at timestamptz not null default now()
);

alter table public.aire_model_runs enable row level security;
alter table public.aire_reflection_reports enable row level security;
alter table public.aire_job_leases enable row level security;
revoke all on public.aire_model_runs, public.aire_reflection_reports, public.aire_job_leases
  from anon, authenticated;
grant all on public.aire_model_runs, public.aire_reflection_reports, public.aire_job_leases
  to service_role;

create or replace function public.aire_acquire_job_lease(
  p_job_key text, p_owner_token uuid, p_lease_seconds integer
) returns boolean
language plpgsql
security definer
set search_path = public
as $$
declare affected integer;
begin
  insert into public.aire_job_leases(job_key, owner_token, lease_expires_at, updated_at)
  values (p_job_key, p_owner_token,
          now() + make_interval(secs => greatest(60, least(p_lease_seconds, 86400))), now())
  on conflict (job_key) do update
    set owner_token = excluded.owner_token,
        lease_expires_at = excluded.lease_expires_at,
        updated_at = now()
    where public.aire_job_leases.lease_expires_at <= now()
       or public.aire_job_leases.owner_token = excluded.owner_token;
  get diagnostics affected = row_count;
  return affected = 1;
end;
$$;

create or replace function public.aire_release_job_lease(
  p_job_key text, p_owner_token uuid
) returns boolean
language plpgsql
security definer
set search_path = public
as $$
declare affected integer;
begin
  delete from public.aire_job_leases
   where job_key = p_job_key and owner_token = p_owner_token;
  get diagnostics affected = row_count;
  return affected = 1;
end;
$$;

revoke all on function public.aire_acquire_job_lease(text, uuid, integer) from public, anon, authenticated;
revoke all on function public.aire_release_job_lease(text, uuid) from public, anon, authenticated;
grant execute on function public.aire_acquire_job_lease(text, uuid, integer) to service_role;
grant execute on function public.aire_release_job_lease(text, uuid) to service_role;
-- Backend only: SUPABASE_SERVICE_ROLE_KEY must never be exposed to FlutterFlow.
