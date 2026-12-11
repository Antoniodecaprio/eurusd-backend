# AIRE — Autonomous Intelligence and Reflection Engine

**Status:** integrated research foundation; a default-branch daily trigger is configured, but successful scheduled operation remains unverified.

## System boundary

The Forecast Arena owns forecasts, immutable vintages, settlement, BMA/AFC and comparative scoring. AIRE owns operational telemetry, evidence reflection, system-health monitoring, improvement proposals and controlled research evaluation. The Unified Data Fabric and Focus Engine are sibling V6 layers, not separate services or additional forecasting models.

## Model topology

### Independent standalone models
- ARIMA
- MSM
- TAR/SETAR
- Macro Fair Value

### Supplementary combination systems
- BMA
- AFC

The legacy adaptive/OU forecast can remain a UI comparison but is not a member of the six-system Arena or combination inputs.

## Stacked intelligence integration

V6 now includes a provenance-aware market snapshot builder, persistent snapshot/focus storage, a deterministic focus policy and read-only APIs for recent memory and focus decisions. When the market data is valid and fresh but volatility is materially elevated, the focus policy requests bounded expanded ARIMA stability diagnostics; data-integrity failures do not trigger additional model compute. Each six-hour Arena cycle attempts to store its exact H1 input snapshot and corresponding focus decision before issuing the frozen forecast. If this auxiliary persistence fails, the failure is surfaced in the cycle response and the independent Arena continues.

## AIRE responsibilities

1. Observe each model run and its runtime/failure state.
2. Link model runs and forecast vintages to data and model versions.
3. Reflect only on matured, timestamped outcomes.
4. Produce findings and testable research proposals.
5. Track operational health and the system's progress over time.

## Governance

- Reflection is read-only regarding production model configuration.
- Focus decisions cannot change forecast weights or block standalone models.
- Recommendations are not automatic model changes.
- Promotion requires reproducible rolling-origin validation, calibration review, baseline comparison, regression tests and explicit approval.
- Missing or stale evidence is reported as unknown/insufficient, never proof of quality.
- No live broker execution or trading action is introduced.

## Cadence

- Forecast refresh: every 6 hours.
- Maturity/settlement: 72 hours after issuance.
- Reflection: daily.
- Model/focus-policy review: every 28 days.
- Experiments: isolated research runs only.

The daily trigger lives on the repository default branch at `.github/workflows/v6-aire-reflection-trigger.yml`; the V6 branch workflow `.github/workflows/aire-reflection.yml` is manual-only. GitHub repository secrets, endpoint authentication, a successful workflow run and persisted reflection must be verified before claiming unattended operation is healthy. Keep model promotion and live execution disabled.