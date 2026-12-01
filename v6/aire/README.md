# AIRE — Autonomous Intelligence and Reflection Engine

**Status:** architecture foundation (0.1.0-architecture), not yet a production autonomous service.

## System boundary
The Forecast Arena owns forecasts, immutable vintages, settlement and comparative scoring. AIRE owns operational coordination, run-health observability, evidence reflection and improvement proposals. AIRE is not a seventh forecasting model and is never a prerequisite for any model to execute.

## Model topology
### Independent standalone models
- ARIMA
- MSM
- TAR/SETAR
- Macro Fair Value

Each receives a validated, versioned data snapshot and produces its own forecast. Failures are isolated. No standalone model validates, unlocks or blocks another.

### Supplementary combination systems
- BMA
- AFC

They consume eligible independent forecasts and matured, leakage-safe performance evidence. Neither controls standalone execution.

## AIRE responsibilities
1. Coordinate six-hour cycles.
2. Track each model run independently, including failures and duration.
3. Link immutable run/forecast identities to data and model versions.
4. Coordinate 72-hour settlement and 28-day reviews through the Arena lifecycle.
5. Reflect only on matured, timestamped evidence.
6. Produce findings and testable improvement proposals.
7. Expose system and model health to operational reporting.

## Governance
- Reflection is read-only regarding production model configuration.
- Recommendations are not automatic model changes.
- Promotion requires reproducible experiments, rolling-origin validation, baseline comparison, calibration review, regression tests and explicit approval.
- No live broker execution or trading action is introduced.
- AIRE failure must not prevent standalone model runs or API availability.
- Missing/stale evidence is reported as unknown or insufficient, never as proof of model quality.

## Cadence targets
- Forecast refresh: every 6 hours.
- Maturity/settlement: 72 hours after issuance, using the Arena's defined completed-candle rule.
- Operational summary and reflection: daily.
- Model review: every 28 days.
- Experiments: isolated research runs; never mutate production forecasts.

## Current implementation
contracts.py defines context, forecast, run, health and reflection records. registry.py declares model roles without claiming readiness. orchestrator.py runs explicitly supplied standalone runners and isolates exceptions. reflection.py creates a conservative evidence inventory report.

The existing v6.forecast_arena remains the owner of forecast persistence, settlement, BMA/AFC calculation and leaderboard. The foundation is now integrated with the Arena API: per-model run telemetry is recorded on a best-effort basis after forecast persistence; `/v6/aire/health` exposes registry-wide model health and the latest reflection; and protected `/v6/aire/reflect` generates a daily evidence report. The separate GitHub Actions reflection workflow and six-hour Arena workflow remain gated by `V6_ARENA_SCHEDULE_ENABLED`. Keep unattended schedules disabled until the Supabase migrations, staging deployment, credentials, persistence, and operational monitoring have all been verified.
