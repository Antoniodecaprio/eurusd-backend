# EUR/USD Forecast Arena and AIRE — Architecture Charter

## Purpose
Establish the architecture before further model development. The product is a continuously evaluated EUR/USD forecasting platform, not a chain of models whose outputs gate one another.

## Components
1. **Data and provenance** — timestamped market/macro snapshots, quality flags, source lineage and dependency notes. BiQuote must not count as independent confirmation when its observed history is backfilled from Yahoo Finance or broker/MT5 feeds.
2. **Independent Forecast Arena** — ARIMA, MSM, TAR/SETAR and Macro Fair Value.
3. **Supplementary combination layer** — BMA and AFC, separately evaluated.
4. **Forecast lifecycle** — immutable issuance, six-hour refresh, 72-hour maturity/settlement, leakage-safe scoring and 28-day review.
5. **AIRE** — orchestration, operational health, reflection and controlled research proposals.
6. **Observability/API/UI** — status, run history, data freshness, model availability, performance, reflection reports and audit history.

## Non-negotiable dependency rules
- ARIMA, MSM, TAR/SETAR and Macro Fair Value execute independently.
- MSM is never a prerequisite, validator, parent or lock for ARIMA.
- A failed or slow model cannot cancel another model's execution.
- BMA and AFC are supplementary; neither controls standalone execution.
- AIRE coordinates and observes. AIRE failure must not disable forecasting.
- Reflection can recommend and test changes in isolated research; it cannot silently mutate production models or promote a candidate.

## Lifecycle
1. Validate and version input data.
2. Run each available standalone model independently.
3. Persist each forecast vintage with model version, input snapshot ID, issuance time, target time, horizon and uncertainty.
4. Build BMA/AFC forecasts from eligible components and matured prior evidence.
5. Settle matured vintages against the predefined completed-candle rule.
6. Update per-model calibration and comparative performance.
7. AIRE reflects on daily and rolling windows; model review occurs every 28 days.
8. Research proposals enter controlled experiments and require validation before promotion.

## Cadence
| Activity | Target |
|---|---|
| Data refresh and independent forecasts | Every 6 hours |
| Settlement | Each scheduled cycle; matured forecasts only |
| Operational summary | Daily |
| Reflection | Daily and after material settlement batches |
| Champion/challenger review | Every 28 days |
| Research experiments | Evidence-triggered, isolated |

## Deployment and release gates
- Staging and production are separate.
- Supabase remains Arena authoritative persistence.
- Scheduled execution remains disabled until credentials, idempotency, locking, persistence read/write and monitoring are validated.
- CI tests independent failure isolation, immutability, leakage prevention, reflection and API compatibility.
- Deployment does not enable trading or broker execution.


## AIRE foundation implementation status

The repository now includes Supabase tables and atomic lease RPCs for model-run telemetry and reflection reports (docs/sql/aire.sql), best-effort per-model telemetry after Arena forecast persistence, read-only health reporting at /v6/aire/health, and a protected daily reflection endpoint at /v6/aire/reflect. A separate daily workflow is gated by V6_ARENA_SCHEDULE_ENABLED=true. Apply the Arena and AIRE SQL migrations in order, configure the existing Arena base URL and cron secret in GitHub Actions, and deploy the branch to a staging service before enabling the schedule. Reflection does not mutate production models or authorize promotion. No model execution or broker trading is controlled by AIRE.


## Independent execution guarantee

The four standalone runners are launched concurrently, not serially. Each has a configurable execution deadline (AIRE_MODEL_TIMEOUT_SECONDS, default 180 seconds). A model that exceeds the deadline is marked unavailable for that frozen cycle; its late result is ignored. The remaining models and supplementary combinations proceed with the forecasts that are ready. In particular, MSM is not a prerequisite for ARIMA and cannot hold the cycle indefinitely.
