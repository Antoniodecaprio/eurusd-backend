# V6 Stacked Intelligence Architecture

## Design intent

V6 is a single integrated forecasting intelligence system inspired by vertically stacked compute architectures: specialised layers share a governed evidence substrate while retaining clear boundaries and independent failure domains. This is a logical software architecture, not a requirement for separate servers or processes.

## Seven logical layers

1. **Data acquisition and provenance** — retrieve market and macro observations; retain provider identity, upstream lineage, retrieval time, timeframe, quality and raw observation content.
2. **Persistent intelligence memory** — immutable, content-addressed snapshots and forecast vintages, model runs, settled outcomes, focus decisions and reflection reports in the existing Supabase project.
3. **Market context and feature intelligence** — derive volatility, trend, regime, event and quality context from versioned observations.
4. **Independent forecast compute** — ARIMA, MSM, TAR/SETAR and Macro Fair Value run independently and concurrently.
5. **Forecast fusion** — BMA and AFC are distinct supplementary systems using only eligible component forecasts and matured prequential evidence.
6. **AIRE meta-intelligence** — operational monitoring, matured-outcome reflection, diagnostics, research proposals and controlled experiment tracking.
7. **Intelligence Focus Engine** — transparent allocation of additional analytical attention based on data integrity and measured market conditions.

## Accepted model registry

| System | Role |
|---|---|
| ARIMA | Standalone statistical forecaster |
| MSM | Standalone regime-switching forecaster |
| TAR/SETAR | Standalone threshold autoregressive forecaster |
| Macro Fair Value | Standalone macro valuation benchmark |
| BMA | Supplementary Bayesian combination |
| AFC | Supplementary adaptive combination |

The legacy adaptive/OU forecast may remain available as a separately labelled UI comparison where useful, but it is not a seventh Arena participant and must not contribute to BMA/AFC or the six-system leaderboard.

## Data fabric and memory

Each market snapshot is content-addressed and preserves observations, provider, provider family, timeframe, retrieval timestamp, quality report and source-lineage status. Raw observations are stored in immutable 500-row content-addressed chunks, shared across snapshots when unchanged; a manifest and ordered chunk links allow the exact snapshot to be reconstructed without repeatedly duplicating the entire candle history. Source lineage has three explicit states: provider-declared, derived, or unknown. Unknown is not equivalent to independent.

BiQuote lineage must be checked before its data can be counted as independent evidence. If it backfills from Yahoo Finance or a broker/MT5 feed, those observations share an upstream family and must not be counted twice.

The integrated capture path records the H1 candle vintage used by each six-hour Arena cycle, the full completed-candle observations from Twelve Data and Yahoo Finance as separate provider snapshots, its corresponding focus decision, and the raw FRED observations for the three macro series consumed by Macro Fair Value (US CPI, euro-area HICP and EUR/USD). These are stored as separate immutable snapshots with provider lineage; the provider comparison does not manufacture a consensus price. Other auxiliary providers must be added through the same provenance-aware contract before the system claims complete source capture.

## Focus Engine

The first focus policy is deterministic and inspectable. It flags stale/invalid/incomplete data and material changes in realised volatility. Its output is an attention recommendation, not a trading signal, model weight, forecast gate or automatic model-selection instruction. When data is ready and fresh but realised volatility is materially elevated, the current bounded policy requests expanded ARIMA order-stability diagnostics. Poor data quality never triggers heavier forecasting compute; it raises a data-integrity warning instead. Later policies may be learned from evidence, but must remain versioned, testable and reversible.

## AIRE reflection and controlled enhancement

AIRE evaluates matured evidence, model reliability, calibration, directional accuracy, MAE, RMSE, signed error, source quality and system execution health. It can propose experiments and compare candidates in isolated research. It cannot silently alter production model parameters, weights or forecasts. Promotion requires rolling-origin/out-of-sample validation, calibration review, regression tests, audit trail and explicit approval.

## Independence and failure isolation

- ARIMA, MSM, TAR/SETAR and Macro Fair Value start independently.
- MSM is never a prerequisite, validator, parent or lock for ARIMA.
- One failed or slow model cannot cancel another model's execution.
- BMA and AFC are supplementary and never gate standalone runs.
- Data-memory and focus persistence failures are surfaced but do not silently corrupt or block a valid Arena forecast.
- AIRE failure cannot disable forecasting.
- No broker execution or live trading is enabled.

## Lifecycle and cadence

| Activity | Target |
|---|---|
| Data acquisition and forecast refresh | Every 6 hours |
| Forecast maturity and settlement | 72 hours after issuance |
| AIRE operational reflection | Daily |
| Model and focus-policy review | Every 28 days |
| Controlled research experiments | Evidence-triggered |

Each forecast vintage and snapshot remains immutable. Outcomes are scored only after maturity, and overlapping 72-hour horizons are de-duplicated when estimating effective evidence.

## Deployment topology

All layers are modules inside the existing V6 FastAPI application and use the existing Render production service and Supabase project. No separate production Render deployment or Supabase project is required. Optional isolated staging resources may be used for validation. SQL migrations currently target Supabase `public`; do not apply them to production as a staging shortcut.

## Implementation status

The branch contains the AIRE registry/orchestration/reflection foundation, persistent AIRE telemetry, the additive intelligence snapshot/focus schema, content-addressed market-data snapshots, deterministic focus decisions, read-only memory/focus APIs and integration of snapshot/focus capture into each Arena cycle. The full raw acquisition pipeline for every auxiliary macro/provider series remains a subsequent implementation milestone. The daily AIRE trigger is configured on the repository default branch at `.github/workflows/v6-aire-reflection-trigger.yml`, because GitHub scheduled workflows run from the default branch. The V6 branch retains `.github/workflows/aire-reflection.yml` for manual dispatch. This wiring is configuration, not proof of successful operation: repository secrets, endpoint authentication, a completed workflow run and a persisted reflection must still be verified. Do not describe AIRE as operationally scheduled until those checks pass.