# V6 Arena and chart-range database migration

This change is prepared but has **not** been executed against Supabase.

## Required order — do not reorder

1. **Back up the production/staging Supabase project.** Create a named database backup or snapshot and confirm it is available before proceeding. Record the backup timestamp and project reference in the deployment change record.
2. **Run the SQL migration.** Apply `supabase/migrations/20261231221500_v6_arena_range_outcomes_and_attempt_ledger.sql` once in the intended V6 Supabase project. The migration is additive and re-runnable; it does not delete or rewrite existing Arena forecast payloads.
3. **Verify the columns and constraints.** Confirm:
   - `arena_forecasts.horizon_bars` and `arena_forecasts.origin_candle_open_utc`;
   - `arena_cycle_attempts` and its unique `request_id`;
   - `chart_range_forecasts` and its unique source/route/history/timeframe/origin key;
   - `chart_range_outcomes.forecast_id` primary key and foreign key to `chart_range_forecasts.id`;
   - RLS is enabled on all three new tables, and only `service_role` has the required backend privileges;
   - `service_role` has SELECT/INSERT but no UPDATE/DELETE/TRUNCATE on both `chart_range_forecasts` and `chart_range_outcomes`.
4. **Only after verification, merge and deploy the backend PR.** Do not deploy the new backend code before the migration is applied and its schema checks pass. The pre-migration fallback applies **only to the new `arena_cycle_attempts` operational attempt ledger**: until that table exists, attempt metadata is held in-process and is explicitly non-durable. It does not make the Arena forecast journal migration-compatible. The Arena forecast writer now relies on the added `horizon_bars` and `origin_candle_open_utc` columns and the corresponding source/horizon/origin uniqueness key in `arena_forecasts`; forecast recording under the new code requires this migration. Keep the currently deployed backend running until steps 1–3 are complete.

## Read-only verification SQL

Run this after the migration (it is not part of the migration execution):

```sql
select table_name, column_name, data_type, is_nullable
from information_schema.columns
where table_schema = 'public'
  and table_name in (
    'arena_forecasts',
    'arena_cycle_attempts',
    'chart_range_forecasts',
    'chart_range_outcomes'
  )
order by table_name, ordinal_position;

select c.relname as table_name, c.relrowsecurity as rls_enabled
from pg_class c
join pg_namespace n on n.oid = c.relnamespace
where n.nspname = 'public'
  and c.relname in (
    'arena_cycle_attempts',
    'chart_range_forecasts',
    'chart_range_outcomes'
  )
order by c.relname;

select
  has_table_privilege('service_role', 'public.chart_range_forecasts', 'SELECT') as forecasts_select,
  has_table_privilege('service_role', 'public.chart_range_forecasts', 'INSERT') as forecasts_insert,
  has_table_privilege('service_role', 'public.chart_range_forecasts', 'UPDATE') as forecasts_update,
  has_table_privilege('service_role', 'public.chart_range_forecasts', 'DELETE') as forecasts_delete,
  has_table_privilege('service_role', 'public.chart_range_outcomes', 'SELECT') as outcomes_select,
  has_table_privilege('service_role', 'public.chart_range_outcomes', 'INSERT') as outcomes_insert,
  has_table_privilege('service_role', 'public.chart_range_outcomes', 'UPDATE') as outcomes_update,
  has_table_privilege('service_role', 'public.chart_range_outcomes', 'DELETE') as outcomes_delete;

select indexname, indexdef
from pg_indexes
where schemaname = 'public'
  and tablename in (
    'arena_forecasts',
    'arena_cycle_attempts',
    'chart_range_forecasts',
    'chart_range_outcomes'
  )
order by tablename, indexname;
```

The current task explicitly prohibits running this SQL or the migration against Supabase.
