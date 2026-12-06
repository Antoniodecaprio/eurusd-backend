# EUR/USD Backend — Integration Master Plan

**Status:** Active integration specification  
**Integration branch:** `integration-platform`  
**Production baseline:** `main` at `fa93ddb1c6044a2583f6e9ba301f4c0947ad0c5e`  
**Reference development line:** `v6-development`  
**Scope:** Consolidate the EUR/USD forecasting project into one coherent backend while preserving the current production service until the replacement passes release gates.

> This document is the working source of truth for integration decisions. It distinguishes verified repository observations from proposed architecture. Branch and PR inventories must be refreshed before merging any contribution; branch names alone are not evidence that code is complete or safe.

---

## 1. Mission and non-negotiable principles

Build one maintainable forecasting platform with independently testable macro and short-term forecasting engines, auditable data, honest evaluation, governed model selection, timestamped forecast paths, and stable API contracts.

Rules:

1. Do not merge experimental branches directly into production `main`.
2. Do not merge every branch or PR wholesale. Integrate capabilities after inspecting diffs, ancestry, tests, dependencies and overlap.
3. Preserve the long-horizon macro engine and short-term trading engine as separate analytical products.
4. Macro forecasts must not be presented as executable entry, stop-loss or take-profit instructions.
5. No model is promoted because it produces an attractive backtest or a high in-sample score.
6. No future observations, revised future data or matured outcomes may leak into historical model fitting, calibration, feature selection or model weighting.
7. Missing, stale, invalid or unverified data must remain explicitly missing/invalid. Never silently replace it with zero or another provider's value without recording provenance.
8. Provider names do not prove provider independence. Record upstream lineage where known; treat BiQuote as indicative/non-independent of Yahoo or Twelve Data unless lineage is verified.
9. Every forecast and score must identify its issue time, target horizon, data vintage, source, model version and evaluation sample.
10. Brier score and other metrics must be reported with sample count, evaluation period, benchmark and methodology. Small or overlapping samples must not be represented as conclusive evidence.
11. Do not change an established endpoint's response contract without tests and a documented compatibility plan.
12. No database migration, secret change, scheduled job activation or production deployment without explicit review and verification.
13. The phone app and web app are distinct clients. Do not assume the phone app currently makes API calls.
14. Keep automated live order execution out of scope. Forecast and trade-plan generation are analytical outputs, not broker order submission.

## 2. Repository baseline and architecture status

### 2.1 Verified baseline observations

- Production branch: `main`.
- Production baseline commit recorded for this audit: `fa93ddb1c6044a2583f6e9ba301f4c0947ad0c5e`.
- Latest quality-check workflow run inspected for that commit completed successfully.
- `main` contains the v4.4 FastAPI application and the existing `/forecast`, `/short_term_forecast` and `/backtest` workflow.
- Corrected macro PPP convention is already present in `main`'s `macro_math.py`. FRED DEXUSEU is USD per EUR; the real-exchange-rate construction must consistently respect that quote convention.
- `main` has a separate `probability_engine.py` and existing data/runtime safeguards.
- `v6-development` has a separate V6 application entry point and `requirements-v6.txt`, plus research modules for data quality, probabilistic forecasts, forecast paths, adaptive accuracy, Forecast Arena and AIRE.
- Git comparison showed the two lines diverged: V6 was 69 commits ahead and 25 commits behind main at the inspected point, with a common merge base. This is not a safe fast-forward merge.
- The V6 branch includes SQL migration material for Arena, AIRE and the intelligence fabric. These migrations have not been applied or production-validated as part of this audit.

### 2.2 Target architecture

The target is a single deployable backend with clearly separated modules:

```text
app/
  api/                 # stable public API and response adapters
  data/
    providers/         # Twelve Data, Yahoo, FRED, ECB, calendar, broker
    integrity/         # validation, freshness, gaps, provenance
    fabric/            # canonical observations and immutable vintages
  engines/
    macro/             # long-horizon macro/PPP forecast
    short_term/        # short-horizon market forecast
    arena/             # independent research models
  intelligence/
    aire/              # orchestration, reflection and governance
    memory/            # matured evidence and immutable forecast vintages
  evaluation/          # walk-forward, calibration, benchmarks and drift
  decision/            # signal eligibility and trade-plan derivation
  schemas/             # typed request/response contracts
  services/            # scheduling, persistence and shared services
tests/
docs/
migrations/
main.py
requirements.txt
```

This is a target layout, not a claim that these directories already exist. Refactor incrementally; do not move files merely to make the tree look complete.

### 2.3 Engine boundaries

**Macro engine**
- Long-horizon forecast using macroeconomic observations and PPP/real-exchange-rate dynamics.
- Timestamped monthly path, median/expected values, uncertainty bands and directional probabilities.
- Explicit reference observation date and age.
- Clearly distinguish monthly reference rates from live executable prices.
- No entry, SL or TP.

**Short-term engine**
- Market-timeframe forecasts, direction probabilities and calibrated uncertainty.
- Technical/volatility/event context and source freshness.
- Trade-plan eligibility, side-aware entry reference, stop and target only when a valid broker-side quote and required risk inputs exist.
- Explicit HOLD/no-signal state when evidence is insufficient, quote is stale, market is closed or spread is unacceptable.

**Research engines / Arena**
- Independent candidates run separately and are scored only after their target outcomes mature.
- Supplementary combinations (BMA/AFC) are not independent models and must be labelled accordingly.
- Candidate outputs cannot silently change production decisions.

## 3. Capability integration register

Disposition is provisional until the exact branch/PR diff and tests are inspected.

| Capability / source | Current understanding | Decision |
|---|---|---|
| v4.4 production application | Active in `main` | Preserve as compatibility baseline |
| PPP sign/convention correction | Already in `main` | Retain; do not reapply duplicate patch |
| Long-horizon macro evaluation, PR #25 / `long-horizon-ppp-audit` | Expanding-origin comparison against random-walk and relative-PPP baselines | Extract validation capability; test leakage and sample handling |
| Probability diagnostics, PR #22 | Calibration, discrimination and confusion metrics | Reconcile with PR #23 into one implementation |
| Audit/shadow challengers, PR #23 | Shadow model, shrinkage and feature-ablation diagnostics | Keep research-only until held-out evidence supports promotion |
| Accuracy-first 72h challenger, PR #24 | Causal H1 features, purged walk-forward, probabilistic return distributions and calibration | Retain as shadow challenger; no automatic promotion |
| ARIMA efficiency / independent execution, PRs #9, #12 and related branches | Optimisation and independent statistical model work | Compare implementations; retain tested improvements only |
| DXY caching/runtime work, PRs #11 and #23 | Cache/cooldown and latency safeguards | Reuse where not already in production; benchmark |
| Data integrity/freshness work | Existing safeguards plus audit branches | Consolidate into common data-integrity layer |
| Calendar/entry hardening, merged PR #15 | Event gates, DST handling, side-aware eligibility and related safeguards | Preserve; document incomplete calendar coverage and test |
| Forecast Arena, PR #8 / V6 | Independent research models, matured outcomes, BMA/AFC | Retain as research subsystem; verify persistence and scoring |
| AIRE, PR #10 / V6 | Independent model orchestration and governance | Retain; verify failure isolation, timeout behavior and audit trail |
| V6 data fabric | Provider snapshots, provenance and historical evidence | Make the canonical data foundation after schema review |
| V6 adaptive accuracy | Nested chronological tuning/calibration research | Retain research-only; verify nested split and calibration evidence |
| V6 timestamped forecast path | Probabilistic path and simulated excursions | Retain; correct step-change vs simulated-increment metrics |
| PR #34 | Clarifies median path step metrics | Integrate with path contract and tests |
| PR #31 | Next-day edge validation and volatility-aware outcomes | Integrate after independent-touch and ambiguity tests |
| Currency-derived research forecast | Separate V6 research endpoint/model | Keep outside the accepted Arena set until independence and evidence are demonstrated |
| BiQuote | Indicative quote source with potential upstream overlap | Never count as independent market confirmation without lineage proof |

### 3.1 PR inventory status

The audit identified PR work through #34. The following are specifically relevant to the first integration passes:

- Open: #8, #10, #11, #12, #22, #23, #24, #25, #31, #34.
- Closed/merged work with relevant capabilities includes #1, #2, #9, #13, #15 and #26.
- Other PRs and branches must be re-queried from GitHub at the time they are evaluated. This list is a snapshot, not a substitute for checking current state.

Before taking any PR:
1. Refresh PR state, base/head refs and latest commit.
2. Inspect all changed files and the actual patch.
3. Compare its head with the current integration branch.
4. Identify overlap with already merged work and other PRs.
5. Run the relevant tests on the proposed combined implementation.
6. Record the disposition and reason here.

### 3.2 Branch families observed

The audit encountered these development lines and branch families (not all are necessarily still active):

- Production and primary integration: `main`, `integration-platform`.
- V6: `v6-development`, `feature/forecast-arena-aire-foundation`, `feature/forecast-arena-six-models`, `feature/v6-adaptive-accuracy-engine`, `feature/v6-next-day-edge-validation`, `feature/v6-outcome-yields-edge`.
- Accuracy/calibration: `accuracy-first-v4.4`, `brier-ensemble-calibration-upgrade`, `feature/currency-forecast-performance-calibration`, `feature/walkforward-calibration-regime`, `v4.4-live-execution-calibration`, `v4.4-phase1-diagnostics`.
- Data/audit/runtime: `audit-hardening-dec-2026`, `audit-incorporation-phase-1`, `audit-short-term-runtime-and-cache`, `data-quality-freshness-gate`, `fix-fx-session-gap-audit`, `fix-refetch-workflow-validation`, `fix-short-term-forecast-runtime`, `historical-h1-refetch-diagnostic`, `incremental-market-data-journal`, `perf/dxy-cache-and-stage-timing-pr22`.
- Macro: `long-horizon-ppp-audit`, `macro-and-calibration-data-integrity`, `macro-forecast-rebuild`, `macro-v2-forecast-fix`.
- Provider acquisition/integration: `h1-acquisition-dispatch-bootstrap`, `phase-1a-mobile-response-cap-200`, `phase-1a-provider-evidence`, `phase-1b-three-provider-consensus`, `phase-1c-biquote-live-feed`, `phase-2-integration-biQuote`, `phase-2-probabilistic-engine`.
- Other fixes: `fix/adaptive-forecast-models`, `fix/arima-independent-upgrade`, `fix/ou-candidate-reporting`, `fix/v6-path-step-metrics`, `fix/validation-fold-purge-pr21`, `fix-feed-consistency-undefined`, `integrate-gap-register-api`, `v4.4-forecast-entry-monitor`.

The live branch list must be refreshed; branches may have been added, deleted or renamed.

## 4. Canonical data contract

Every market/macro observation should carry, where applicable:

- `instrument`, `provider`, `provider_instrument`, `timeframe`
- `observed_at`, `received_at`, `bar_open_at`, `bar_close_at`
- `is_completed`, `is_valid`, `quality_status`
- `bid`, `ask`, `mid`, `open`, `high`, `low`, `close`, `volume`
- `source_lineage`, `upstream_provider`, `fallback_reason`
- `raw_snapshot_id` or content hash / immutable vintage identifier

Requirements:
- Normalize timestamps to timezone-aware UTC internally.
- Preserve source timestamps and original payloads for audit where feasible.
- Distinguish candle-open timestamps from completed candle-close timestamps.
- Reject duplicate, out-of-order, malformed and impossible observations.
- Track gaps, stale data, weekend/holiday closures and provider throttling.
- A fallback must change the source label and provenance; it must not masquerade as provider consensus.
- Do not average disagreeing providers into an unlabelled synthetic spot price.
- Macro CPI/HICP/FX reference observations must retain publication/observation dates and vintage availability.
- Broker quotes are required for executable entry/SL/TP calculations. Research-feed candles are not broker fills.

## 5. Forecast and evaluation contracts

### 5.1 Forecast record

Each forecast vintage should record:
- Unique forecast ID and model/version.
- Instrument and quote convention.
- Issued-at timestamp and data-vintage cutoff.
- Reference price and source, with quote age.
- Timeframe and explicit target timestamps/horizon.
- Forecast median/mean and quantiles or intervals.
- Probability definitions (for example, probability target price exceeds origin price).
- Model diagnostics and limitations.
- Data-quality status and provenance.
- Whether the output is research-only, eligible for a signal, or ineligible.

### 5.2 Evaluation

- Use chronological expanding or rolling-origin evaluation.
- Purge/embargo overlapping target horizons where required.
- Calibrators and model weights may use only outcomes matured before the forecast issue time.
- Compare with simple baselines, including random walk / zero-return or climatology as appropriate.
- Report Brier score, log loss, directional accuracy, MAE/RMSE, interval coverage and calibration diagnostics only where mathematically appropriate.
- Include sample size, dates, target definition and benchmark.
- Preserve null/not-evaluable results; do not convert them to zero.
- Keep synthetic tests separate from real-market historical evidence.
- Never call a model accurate based solely on training performance or a small overlapping sample.

## 6. API strategy

Do not add parallel endpoints simply to avoid reconciling the existing contract.

Keep the macro and short-term engines distinct behind stable API routes. Reuse existing endpoints where compatible; if a schema change is necessary, document it, version it deliberately and provide a compatibility adapter.

Expected output responsibilities:

**Macro response**
- Reference rate and observation date/age.
- Quote convention.
- Forecast summary and timestamped monthly path.
- Median, expected value, 50% and 90% intervals.
- Directional probability and macro bias.
- Availability flags for all optional values.
- Explicit statement that the reference observation is not a live executable quote.

**Short-term response**
- Current validated market reference and quote source/age.
- Forecast path indexed by actual future timestamps.
- Direction probability and calibrated probability where eligible.
- Volatility/range and event context.
- Signal: BUY, SELL or HOLD.
- Entry, stop and target only if all quote/risk/market-state gates pass.
- Reasons for HOLD or signal unavailability.
- Explicit data-quality and model limitations.

No endpoint should imply an order has been placed.

## 7. Persistence and migrations

V6 currently includes SQL migration material for:
- Forecast Arena history.
- AIRE model runs, reflection reports and job leases.
- Intelligence/data-fabric storage.

Before applying any migration:
1. Read the complete SQL and referenced functions/triggers.
2. Check idempotency and compatibility with existing Supabase objects.
3. Verify primary keys, indexes, RLS, grants and service-role-only access.
4. Test against an isolated Supabase project or disposable schema.
5. Test inserts, reads, updates, maturity scoring and concurrent job leases.
6. Document rollback/restore procedure.
7. Never expose the service-role key to a client app.

Do not enable recurring Arena/AIRE jobs until persistence, idempotency and lease tests pass.

## 8. Environment and deployment controls

Inventory and document all required environment variables by service. Known variable families include:

- FRED and Twelve Data provider credentials.
- Supabase URL and service-role key for backend-only persistence.
- Telegram notification credentials, if notifications remain enabled.
- V6 scheduler/cron authentication secret.
- Any broker quote credentials introduced for executable quote validation.

Rules:
- Never commit secrets or place service-role credentials in FlutterFlow/mobile/web clients.
- Provide a safe `.env.example` with names and descriptions only.
- Validate configuration at startup or when a feature is invoked.
- A missing optional provider must produce an explicit degraded status, not an invented value.
- Deploy V6/integration to staging separately from production.
- Verify health, forecast, data freshness, latency, persistence and logs after deployment.
- Do not change Render production service settings until the staging gate passes.

## 9. Phased execution plan

### Phase 0 — Inventory and baseline (current)
- [x] Create `integration-platform` from production `main`.
- [ ] Commit this master plan.
- [ ] Refresh the complete branch and PR inventories.
- [ ] Record exact branch SHAs, PR heads/bases, changed files and CI status.
- [ ] Capture baseline endpoint payloads and test results.
- [ ] Identify existing tests, dependencies, secrets and migrations.

**Exit gate:** repeatable inventory and a reproducible production baseline.

### Phase 1 — Data foundation
- [ ] Compare main and V6 provider implementations.
- [ ] Define canonical schemas and provenance fields.
- [ ] Unify freshness, completed-candle, gap and source-lineage checks.
- [ ] Keep Twelve Data and Yahoo evidence distinct.
- [ ] Define BiQuote's restricted role.
- [ ] Add provider contract and failure/fallback tests.

**Exit gate:** all engines consume validated, timestamped, provenance-bearing observations.

### Phase 2 — Forecast engine consolidation
- [ ] Preserve macro mathematics and integrate leakage-aware macro backtesting.
- [ ] Reconcile short-term probability diagnostics and calibration.
- [ ] Integrate the 72h challenger as shadow-only.
- [ ] Keep macro and short-term engine contracts separate.
- [ ] Add common typed forecast interfaces without forcing model internals into one algorithm.

**Exit gate:** both production engines operate independently with tested contracts and baselines.

### Phase 3 — Research models and Forecast Arena
- [ ] Audit V6 model registry against implemented runners.
- [ ] Keep standalone and supplementary models distinct.
- [ ] Resolve currency-derived model eligibility.
- [ ] Integrate ARIMA/MSM/TAR-SETAR/macro fair-value candidates only after code and test review.
- [ ] Validate immutable forecast vintages and maturity scoring.
- [ ] Fix forecast path median-step metrics.

**Exit gate:** independent candidate execution and leakage-safe scoring are reproducible.

### Phase 4 — AIRE and model governance
- [ ] Integrate time-boxed, failure-isolated orchestration.
- [ ] Verify model identity/horizon/timestamp contracts.
- [ ] Ensure AIRE proposals cannot promote a model automatically.
- [ ] Store evidence and reflection outputs with immutable provenance.
- [ ] Add tests for timeouts, duplicate jobs and partial failures.

**Exit gate:** AIRE can observe and report but cannot silently alter production behavior.

### Phase 5 — Forecast products and decision layer
- [ ] Build timestamped paths for each relevant timeframe.
- [ ] Define median path vs simulated path increment semantics.
- [ ] Add BUY/SELL/HOLD eligibility rules to short-term forecasts only.
- [ ] Require valid side-aware broker quote for entry/SL/TP.
- [ ] Add explicit no-signal reasons and risk constraints.
- [ ] Verify all frontend fields and availability flags.

**Exit gate:** output is understandable, time-aligned, honest about uncertainty and safe from false execution claims.

### Phase 6 — Persistence and API
- [ ] Reconcile migrations and test in isolated Supabase.
- [ ] Implement durable forecast vintages, outcome scoring and audit records.
- [ ] Verify RLS, grants, leases, idempotency and recovery.
- [ ] Consolidate route registration and stable response schemas.
- [ ] Generate API contract examples for web frontend integration.

**Exit gate:** stable APIs and verified persistence with no client-side secrets.

### Phase 7 — Staging, release and frontend handoff
- [ ] Run full unit, integration, regression and leakage tests.
- [ ] Run real historical backtests with documented data lineage.
- [ ] Benchmark latency and provider request volume.
- [ ] Deploy to isolated staging.
- [ ] Verify Render health and endpoint behavior.
- [ ] Verify Supabase and scheduler behavior.
- [ ] Freeze API contract and prepare frontend integration guide.
- [ ] Obtain explicit approval before production release.

**Exit gate:** all tests and staging checks pass; no unresolved critical data, calibration, security or migration issues.

## 10. Immediate implementation queue

Work in this order on `integration-platform`:

1. Refresh GitHub branch/PR inventory and record exact SHAs.
2. Fetch and compare the complete V6 tree against main; identify shared modules, duplicated code and dependency conflicts.
3. Capture main endpoint contracts and tests as regression fixtures.
4. Compare the data-fabric provider schemas and the main data adapters.
5. Reconcile the probability diagnostics PRs (#22/#23) against current main.
6. Integrate macro historical validation from PR #25 without reapplying the PPP sign fix.
7. Reconcile the timestamped path and metric corrections (#31/#34).
8. Only then begin broader V6 module integration.

No merge to `main` is authorized by this plan. The integration branch is the work area; production remains untouched until a separately reviewed release decision.

## 11. Decision log and unresolved questions

| ID | Question / risk | Current decision | Status |
|---|---|---|---|
| D-01 | Should V6 replace v4.4 wholesale? | No; capability integration with compatibility preservation | Decided |
| D-02 | Should macro and short-term forecasting become one model? | No; separate engines with common data and API conventions | Decided |
| D-03 | Is BiQuote an independent provider? | Not until upstream lineage is verified | Decided |
| D-04 | Is currency-derived eligible for Arena? | Not yet; research-only pending independence/evidence review | Provisional |
| D-05 | Can AIRE promote models automatically? | No | Decided |
| D-06 | Are V6 SQL migrations production-ready? | Not established; isolated validation required | Open |
| D-07 | Are historical forecast scores real-market and leakage-safe? | Must be established per evaluation, not inferred from CI | Open |
| D-08 | Does every production short-term signal use broker-valid quotes? | Must be verified end-to-end | Open |
| D-09 | Is the complete live branch/PR inventory represented here? | Needs refresh and exact SHA capture | Open |
| D-10 | Is V6's API ready to replace existing endpoints? | No; contract and staging gates required | Open |

## 12. Change log

- Initial plan created on `integration-platform` from the recorded production baseline.
- Initial audit findings and provisional dispositions recorded.
- Update this section whenever an integration decision, test gate or migration status changes.


## 13. Phase 0 — refreshed GitHub inventory (2026-12-05)

### 13.1 Branch inventory

The refreshed branch search returned 46 branches, including `main` and the newly created `integration-platform`. The following names were returned by GitHub:

```text
accuracy-first-v4.4
audit-hardening-dec-2026
audit-incorporation-phase-1
audit-short-term-runtime-and-cache
brier-ensemble-calibration-upgrade
data-quality-freshness-gate
feature/arima-accuracy-efficiency
feature/arima-independent-engine
feature/currency-forecast-performance-calibration
feature/forecast-arena-aire-foundation
feature/forecast-arena-six-models
feature/v6-adaptive-accuracy-engine
feature/v6-next-day-edge-validation
feature/v6-outcome-yields-edge
feature/walkforward-calibration-regime
fix/adaptive-forecast-models
fix/arima-independent-upgrade
fix/ou-candidate-reporting
fix/v6-path-step-metrics
fix/validation-fold-purge-pr21
fix-feed-consistency-undefined
fix-fx-session-gap-audit
fix-refetch-workflow-validation
fix-short-term-forecast-runtime
h1-acquisition-dispatch-bootstrap
historical-h1-refetch-diagnostic
incremental-market-data-journal
integrate-gap-register-api
integration-platform
long-horizon-ppp-audit
macro-and-calibration-data-integrity
macro-forecast-rebuild
macro-v2-forecast-fix
main
perf/dxy-cache-and-stage-timing-pr22
phase-1a-mobile-response-cap-200
phase-1a-provider-evidence
phase-1b-three-provider-consensus
phase-1c-biquote-live-feed
phase-2-integration-biQuote
phase-2-probabilistic-engine
v4.4-forecast-entry-monitor
v4.4-live-execution-calibration
v4.4-phase1-diagnostics
v6-development
```

A second page request returned no additional branches. Branch SHAs should be captured from the current GitHub refs before any future cherry-pick or merge; the comparison endpoint used in this audit did not consistently expose the head SHA in its normalized result.

### 13.2 Branch comparison findings against `main`

The comparison API was run against the following branch set. Ahead/behind values are relative to the inspected `main` baseline and can change as branches advance.

| Branch | Ahead | Behind | Initial disposition |
|---|---:|---:|---|
| `integration-platform` | 1 | 0 | Current integration workspace |
| `v6-development` | 69 | 25 | Reference tree; do not merge wholesale |
| `feature/arima-accuracy-efficiency` | 309 | 25 | Broad V6 snapshot; source for capability extraction |
| `feature/currency-forecast-performance-calibration` | 309 | 25 | Same broad V6 snapshot family; compare exact tree before use |
| `feature/forecast-arena-aire-foundation` | 306 | 25 | Earlier broad V6 snapshot |
| `feature/forecast-arena-six-models` | 138 | 25 | Earlier Arena snapshot |
| `feature/v6-adaptive-accuracy-engine` | 74 | 25 | V6 snapshot containing adaptive accuracy |
| `feature/v6-next-day-edge-validation` | 308 | 25 | V6 snapshot containing next-day edge validation |
| `feature/v6-outcome-yields-edge` | 397 | 25 | Later V6 snapshot; inspect incremental additions |
| `feature/walkforward-calibration-regime` | 67 | 25 | Earlier V6 snapshot |
| `fix/adaptive-forecast-models` | 68 | 25 | Earlier V6 snapshot |
| `fix/arima-independent-upgrade` | 136 | 25 | V6 snapshot with ARIMA/Arena work |
| `fix/ou-candidate-reporting` | 72 | 25 | Earlier V6 snapshot |
| `fix/v6-path-step-metrics` | 72 | 25 | V6 snapshot with timestamped path work |
| `accuracy-first-v4.4` | 214 | 12 | Separate accuracy/data-audit development line |
| `fix-fx-session-gap-audit` | 224 | 12 | Same audit family; compare with merged gap-audit PRs |
| `integrate-gap-register-api` | 218 | 12 | Same audit family; avoid duplicate incorporation |
| `macro-forecast-rebuild` | 277 | 12 | Broad macro/audit snapshot; extract only reviewed capabilities |
| `audit-hardening-dec-2026` | 16 | 19 | Diverged, inspect selectively |
| `audit-incorporation-phase-1` | 18 | 12 | Overlaps probability engine and main.py |
| `audit-short-term-runtime-and-cache` | 6 | 14 | Diverged; compare with merged runtime fixes |
| `brier-ensemble-calibration-upgrade` | 13 | 17 | Diverged; compare with merged probability work |
| `data-quality-freshness-gate` | 7 | 18 | Diverged; much of the concern is already addressed in main |
| `feature/arima-independent-engine` | 4 | 21 | Small isolated ARIMA candidate |
| `fix/validation-fold-purge-pr21` | 2 | 13 | Historical fix; PR #21 is closed |
| `fix-feed-consistency-undefined` | 1 | 15 | Historical fix; PR #19 is closed |
| `fix-refetch-workflow-validation` | 1 | 10 | Historical fix; PR #29 is closed |
| `fix-short-term-forecast-runtime` | 2 | 16 | Historical fix; PR #18/#20 are closed |
| `h1-acquisition-dispatch-bootstrap` | 4 | 12 | Workflow-only acquisition tooling |
| `historical-h1-refetch-diagnostic` | 2 | 11 | Workflow-only diagnostic |
| `incremental-market-data-journal` | 4 | 12 | Separate persistence proposal; migration review required |
| `long-horizon-ppp-audit` | 18 | 12 | Macro validation source; do not merge wholesale |
| `macro-and-calibration-data-integrity` | 0 | 17 | Behind main; no unique changes to merge |
| `macro-v2-forecast-fix` | 2 | 6 | Diverged; inspect against current macro implementation |
| `perf/dxy-cache-and-stage-timing-pr22` | 0 | 12 | Behind main; no unique changes to merge |
| `phase-1a-mobile-response-cap-200` | 66 | 25 | V6 provider evidence snapshot |
| `phase-1a-provider-evidence` | 70 | 25 | V6 provider evidence snapshot |
| `phase-1b-three-provider-consensus` | 66 | 25 | V6 snapshot; do not infer source independence |
| `phase-1c-biquote-live-feed` | 94 | 25 | V6 snapshot; BiQuote lineage restrictions apply |
| `phase-2-integration-biQuote` | 100 | 25 | V6 snapshot; inspect provider integration |
| `phase-2-probabilistic-engine` | 83 | 25 | V6 probabilistic engine snapshot |
| `v4.4-forecast-entry-monitor` | 6 | 20 | Diverged production-line work |
| `v4.4-live-execution-calibration` | 4 | 21 | Diverged production-line work |
| `v4.4-phase1-diagnostics` | 4 | 12 | Probability diagnostics source; overlaps PR #22/#23 |

**Interpretation:** many V6 branches are snapshots along one development history, not independent feature branches. Their ahead counts are cumulative and must not be added together. Several similarly named accuracy/audit branches contain large numbers of common files. Use the latest coherent V6 tree as a read-only reference and extract tested modules, not a sequence of whole-branch merges.

### 13.3 PR inventory refreshed

GitHub returned PRs #1–#34. Current state at the time of this query:

- Open: #8, #9, #10, #11, #12, #22, #23, #24, #25, #31, #34.
- Closed: #1–#7, #13–#21, #26–#30, #32–#33.

PRs #1–#7 and #13–#21/#26–#30/#32–#33 are closed; verify whether each was merged before treating it as production code. The title and state alone do not prove the merge commit is in `main`.

High-priority overlapping PR groups:
- #22 and #23: diagnostics and probability-engine overlap.
- #24: independent 72-hour challenger; keep shadow-only.
- #25: macro historical evaluation; PPP correction itself is already in main.
- #8–#12: V6 Arena/AIRE/ARIMA foundation; these form a development sequence with overlapping files.
- #31 and #34: V6 outcome/path semantics; integrate only after checking against the latest V6 tree and closed #32/#33.

### 13.4 Phase 0 decisions

1. Do not merge any of the broad V6 branches into `integration-platform` as a single merge.
2. Do not merge branches that are behind `main` and contain no unique commits.
3. Use `long-horizon-ppp-audit` only as a source for macro validation after a direct file/test review.
4. Reconcile PR #22/#23 as one diagnostics implementation rather than stacking both blindly.
5. Treat `feature/arima-accuracy-efficiency` and `v6-development` as broad snapshots. Prefer the latest complete V6 tree for reference, then extract the required modules and tests.
6. The integration branch currently contains only the master-plan documentation commit beyond `main`; no application code has been merged yet.

**Phase 0 status:** branch and PR name/state inventory refreshed; broad ancestry comparisons completed. Exact per-branch head SHAs and complete PR patch/CI audit remain to be captured at the point each capability is selected. Endpoint fixtures and dependency-lock audit are also outstanding.


## 14. Phase 0 baseline and first Phase 1 inspection

### 14.1 Production dependencies and quality workflow

Inspected `main` files:
- `main.py` imports `probability_engine.py` and `macro_math.py`; FastAPI application version is `4.4.0`.
- `requirements.txt` currently uses bounded major-version ranges for FastAPI, Uvicorn, pandas, NumPy, SciPy, fredapi, scikit-learn, XGBoost, yfinance, requests, statsmodels and Pydantic. It is not a fully pinned lockfile.
- `.github/workflows/quality-checks.yml` runs Python 3.11, installs the requirements plus pytest/httpx/ruff, compiles `main.py`, runs Ruff F821/F823 checks on `main.py`, `probability_engine.py` and tests, then runs `pytest -q`.
- The workflow's explicit compile command does not separately compile every module; pytest/import coverage is therefore important for modules imported by the application.

### 14.2 Existing production API compatibility surface

Confirmed in `main.py`:
- Application title: `EUR/USD Quant Forecaster`; application version: `4.4.0`.
- Request models: `ShortTermRequest.forecast_days` defaults to 3 and is bounded 1–7; `ForecastRequest.horizon_years` defaults to 3.0 and is bounded above zero through 10 years, with annual US/EZ inflation assumptions defaulting to 2% and bounded from -5% to 25%.
- Short-term response adapter `short_term_api_response` preserves a `{status, schema_version, data}` envelope and flat aliases for compatibility.
- `adapt_for_flutter` may encode missing numeric fields as 0.0 only with an explicit `<field>_available: false`; clients must respect availability flags.
- Macro path/reference fields are separate from the short-term execution fields. The macro engine uses a monthly FRED reference observation, not a live broker quote.
- The main application currently imports the macro maths and probability engine as modules; this is a useful seam for future extraction without changing route contracts.

**Still required:** capture exact route paths, representative success/error payloads, OpenAPI output and regression fixtures from the complete `main.py` and live/staging responses. This has not yet been completed, so no route schema migration is authorized.

### 14.3 Macro mathematics inspected

`macro_math.py` explicitly defines FRED DEXUSEU as USD per EUR and implements:

`q = log(USD_per_EUR) + log(EUR_CPI) - log(US_CPI)`

The PPP inversion is:

`USD_per_EUR = exp(q_equilibrium) * US_CPI / EUR_CPI`

The inflation drift uses compounded annual rates through `log1p(pi_us) - log1p(pi_euro)`, multiplied by horizon years. The real-rate fit requires both ADF and KPSS stationarity evidence plus a stable AR coefficient before using AR(1) mean reversion; otherwise it uses a random-walk fallback and retains drift only when its estimated t-statistic exceeds 1.96.

The forecast's uncertainty interval is explicitly described as conditional real-rate-process uncertainty; it excludes parameter, future-inflation and structural-break uncertainty. This limitation must remain visible in frontend and documentation.

### 14.4 V6 data foundation inspected

Files inspected on `v6-development`:
- `v6/market_data.py`: Twelve Data is preferred when configured; Yahoo Finance is the fallback. Provider source labels are retained. The module explicitly warns that these are research candles, not broker quotes or executable fills. H4 is derived from H1.
- `v6/data_quality.py`: validates OHLC, removes incomplete bars, checks staleness, duplicates and invalid rows. Its own serialized quality metadata explicitly says its missing-interval count is raw elapsed-time gaps and is not session-aware; normal FX closures may be counted as gaps. This is a known limitation and must be resolved or clearly scoped before treating the gap count as a feed-integrity failure.
- `v6/intelligence/data_fabric.py`: creates content-addressed snapshots with provider family, upstream sources and an independence status. BiQuote with unknown lineage is explicitly marked unknown rather than independent. This is a sound design to retain.
- `v6/aire/registry.py`: registers four standalone models (ARIMA, MSM, TAR_SETAR, MACRO_FAIR_VALUE) and two supplementary combinations (BMA, AFC).
- `v6/forecast_arena.py`: its `MODEL_IDS` additionally includes `CURRENCY_DERIVED`, which is not present in the AIRE registry. This is a real model-catalogue contract inconsistency to resolve before Arena activation.
- `v6/forecast_path_api.py`: timestamped path endpoint is explicitly research-only and its code labels probabilities as empirical model-conditional frequencies, not calibrated real-world probabilities. It calculates candidate trade plans from research-feed reference prices; this must not be confused with broker-validated executable entries.
- `docs/sql/forecast_arena.sql`: creates the Arena table and enables RLS; it does not itself define client policies. Backend access and service-role handling require isolated validation.
- `docs/sql/aire.sql`: creates model-run, reflection and lease tables, explicitly prevents `promotion_authorized` from becoming true, restricts table grants to `service_role`, and defines lease functions. Validate function ownership, execution privileges and concurrency on an isolated database before applying.
- `requirements-v6.txt` is a separate, smaller dependency set for the research/staging API. Do not merge it blindly into production requirements.

### 14.5 First integration decisions

1. Reuse the V6 data-quality and data-fabric concepts, but fix the session-aware gap interpretation before using gap counts as a hard quality gate.
2. Preserve the provider source distinction: Twelve Data primary, Yahoo fallback, no synthetic consensus price.
3. Preserve explicit broker quote separation. V6 forecast paths may be useful for research and path analysis, but a trade plan must only be promoted to a client-facing execution candidate after a separately verified broker quote, spread and market-state gate.
4. Resolve `CURRENCY_DERIVED` registry/arena mismatch before enabling the Arena.
5. Validate the complete Supabase SQL set and REST behavior in isolation before any migration.
6. Keep production requirements and V6 research requirements separate until dependency compatibility is tested.

### 14.6 Current execution status

- Phase 0 branch and PR inventory: completed as a refreshed snapshot, with exact head SHAs and complete patch review still pending per selected feature.
- Production baseline code/dependency inspection: partially complete.
- Exact endpoint/OpenAPI fixtures: pending.
- Full baseline test execution: not run from this connector session; the inspected GitHub Actions run for the baseline commit was successful.
- Phase 1 provider/data-fabric inspection: started; BiQuote provenance safeguards are implemented on the integration branch and remain unapproved for production.
- No production database migrations or deployments have been performed.


## 15. Branch recovery and evidence-completion policy (2026-12-05)

### 15.1 Governing rule

A branch being behind `main` is not a rejection criterion. Every branch with potentially useful work must receive a disposition based on its unique changes, current relevance, correctness, tests and evidence. We will not abandon work solely because it is stale, nor merge it solely because it exists.

No new branches are to be created. All recovery, adaptation, tests and integration work will take place on `integration-platform`. `main` remains protected; `v6-development` remains a separate research application and source of optional, independently validated capabilities.

### 15.2 Recovery lifecycle

Every candidate follows this sequence:

1. **Identify:** capture exact branch head SHA, base/merge-base, ahead/behind counts, PR relationship and current status.
2. **Diff:** inspect all unique commits and changed files against current `main`, not just the branch name or PR title.
3. **Classify:** identify whether the work is a bug fix, production capability, research-only model, test/evaluation, provider integration, migration, workflow/tooling or obsolete duplicate.
4. **Recover:** port only the necessary changes onto `integration-platform`; update imports, schemas, dependencies and tests to the current production baseline.
5. **Prove:** run unit, regression, static, leakage, reproducibility and relevant historical/live-data tests. Record sample sizes, evaluation periods, baselines and limitations.
6. **Integrate:** mark merge-ready only when its acceptance criteria pass and it does not regress existing API contracts or production behavior.
7. **Disposition:** merge-ready, needs-fix, research-only, superseded-by-specific-commit, duplicate, rejected-with-reason, or blocked-on-evidence. A branch is not considered resolved while its useful work is unaccounted for.

### 15.3 Minimum evidence by candidate type

| Candidate type | Evidence required before production integration |
|---|---|
| Bug fix | Reproduction test that fails before the fix and passes after; regression coverage |
| Forecast/model | Leakage-safe chronological evaluation; realistic baseline; sample size; Brier/log loss and calibration where probabilistic; directional and horizon-specific metrics; stability by regime |
| Data/provider | Timestamp, timezone, source lineage, freshness, missingness, duplicate and outlier tests; fallback behavior; no false independence |
| Execution/signal | Side-aware Bid/Ask, quote freshness, spread/session gates, valid SL/TP geometry, explicit HOLD on unsafe/missing data; no implication that research price is executable |
| Runtime/performance | Before/after latency and provider-call measurements; timeout, cache and failure-path tests |
| Database/persistence | Reviewed migration, RLS/grants, service-role isolation, idempotency, concurrency and rollback/restore plan |
| API/frontend contract | Schema snapshots, backward-compatibility tests, null/availability semantics, representative success and failure fixtures |
| Workflow/tooling | Reproducible run, permissions/secrets review, bounded scope, no accidental production side effects |

Passing CI is necessary but not sufficient evidence of forecast accuracy. Synthetic tests do not establish live-market performance.

### 15.4 First recovery queue

The following stale or divergent production-line branches remain candidates and must be explicitly resolved:

| Candidate | Recorded relation to main | Recovery focus | Initial state |
|---|---:|---|---|
| `audit-hardening-dec-2026` | 16 ahead / 19 behind | audit fixes, data integrity and tests | Needs unique-diff review |
| `audit-incorporation-phase-1` | 18 / 12 | probability/data audit changes | Needs overlap review |
| `audit-short-term-runtime-and-cache` | 6 / 14 | runtime, caching and provider behavior | Needs benchmark/repro tests |
| `brier-ensemble-calibration-upgrade` | 13 / 17 | probability calibration and ensemble scoring | Needs chronological validation |
| `data-quality-freshness-gate` | 7 / 18 | data quality/freshness controls | Needs gap/freshness tests |
| `feature/arima-independent-engine` | 4 / 21 | isolated ARIMA engine | Needs independent evaluation |
| `long-horizon-ppp-audit` | 18 / 12 | macro historical evaluation | Recover validation only; PPP sign fix already in main |
| `macro-v2-forecast-fix` | 2 / 6 | macro forecast correction | Compare to current macro maths/tests |
| `v4.4-forecast-entry-monitor` | 6 / 20 | entry monitoring and signal safety | Needs current API and broker-quote tests |
| `v4.4-live-execution-calibration` | 4 / 21 | execution-side calibration | Needs provenance and out-of-sample proof |
| `v4.4-phase1-diagnostics` | 4 / 12 | probability diagnostics | Reconcile with PR #22/#23, avoid duplication |

Branches with 0 ahead commits in the earlier comparison (`macro-and-calibration-data-integrity` and `perf/dxy-cache-and-stage-timing-pr22`) still require a final tree/commit check. If they contain no unique commits, record them as already represented or superseded rather than silently dropping them.

The V6 snapshot family is handled as a separate research-source queue. It is not required to become production code to be useful. Recover individual mature capabilities (for example timestamped paths, adaptive accuracy, data fabric, Arena scoring) only after their contracts and evaluation evidence are satisfied.

### 15.5 Integration status correction

The integration branch is no longer documentation-only. It contains a BiQuote provenance safeguard and tests:
- BiQuote is labelled `source_independence="unverified"` and `independent_confirmation_eligible=false`.
- It is restricted to an indicative quote snapshot / sanity-check role, not independent provider consensus or a verified Headway execution quote.
- BUY/SELL is changed to HOLD if the indicative quote is unavailable or fails the existing feed-consistency check.
- Tests cover successful quote parsing and provider failure provenance.
- CI now includes `integration-platform` push events and compiles/lints the macro and probability modules.

The BiQuote changes are followed by recovery of the current point-in-time macro evaluator's missing data dependency. The workflow run for the latest test commit is in progress; no passing result is claimed yet. This code is not yet approved for production.

### 15.6 Immediate next work

1. Inspect the BiQuote CI result and fix any failures before considering that safeguard complete.
2. Recover `long-horizon-ppp-audit` selectively. The old branch is 18 commits ahead and 21 behind `integration-platform`; its older evaluator is superseded. The current `macro_validation.py` is already present in `main` and `integration-platform`, but imports a missing `macro_data.py`. Added `macro_data.py` to reconstruct ALFRED point-in-time vintages and `tests/test_macro_data.py` to cover revision timing, one-month CPI lag, quote convention and invalid/missing inputs. These additions are synthetic-test scaffolding, not proof of historical forecast skill.
3. Add evaluator-level tests and verify the ALFRED data contract, including release availability and observation-date alignment, before exposing a macro backtest endpoint.
4. Reconcile `v4.4-phase1-diagnostics`, PR #22 and PR #23 into one evidence-backed implementation.
5. Recover unique runtime/cache and data-quality fixes from stale branches, with FX-session-aware gaps and reproducible benchmarks.
6. Review entry-monitor/live-calibration candidates after quote-safety tests are complete.
7. Keep ARIMA and V6 research modules shadow-only until chronological evidence supports them.

**No candidate will be silently discarded because it is behind. No candidate will be promoted because it has a large commit count.**


## 16. Selective macro validation recovery (2026-12-05)

### 16.1 Branch disposition
The current comparison against `integration-platform` reports `long-horizon-ppp-audit` as 18 commits ahead and 21 behind. It is divergent and must not be merged wholesale. Its earlier `macro_math.py` contains the older un-compounded inflation-differential approximation and an older real-rate fitting implementation. Current production `macro_math.py` already has the corrected USD-per-EUR convention, compounded relative-PPP drift, and conservative ADF/KPSS model selection. Therefore the old branch's model implementation is superseded; its expanding-origin evaluation concept and validation tests are the recoverable value.

### 16.2 Current evaluator dependency repair
Current `macro_validation.py` is already present on `main` and `integration-platform`, and uses the current production macro functions. It imports `macro_data.build_macro_vintage_frame`, but `macro_data.py` was missing from both inspected trees. This was a concrete integration defect.

Added on `integration-platform`:
- `macro_data.py`: reconstructs aligned monthly spot/CPI observations from ALFRED-style release rows, selecting only revisions with `realtime_start <= as_of_date`; shifts CPI observation months forward by one month to match the production loader's conservative lag; computes `q = log(USD_per_EUR) + log(EUR_CPI) - log(US_CPI)`.
- `tests/test_macro_data.py`: tests future-revision exclusion, revision inclusion after publication, CPI lag/sign convention, and fail-closed handling for missing series/invalid values.

These are newly committed changes on `integration-platform`, not a branch merge. Latest test commit: `94e2ca91574164d1707ca6bc340991a24d1952c8`. GitHub Actions run 501 (`47527013126`) was still in progress at last check. Do not mark tests passed until the run concludes successfully.

### 16.3 Remaining verification before use
- Confirm ALFRED release files use the supported columns and date semantics; if retrieval includes `realtime_end`, handle vintage intervals explicitly and deterministically.
- Add evaluator-level tests with synthetic release histories and enough origins to exercise scored and insufficient-origin states.
- Compare current-vintage and point-in-time results to demonstrate that historical revisions do not leak into earlier forecast origins.
- Verify actual sample counts and effective independent blocks at each horizon. Overlapping monthly origins are not independent.
- Keep this evaluator offline/research-only; no API route or production forecast behavior is changed by this recovery.


## 17. Probability diagnostics and runtime/data-quality recovery (2026-12-05)

### 17.1 Probability diagnostics branch disposition
The `v4.4-phase1-diagnostics` candidate is 4 commits ahead and 26 behind `integration-platform`; `audit-incorporation-phase-1` is 18 ahead and 26 behind. Neither is suitable for wholesale merge. Their useful diagnostics include explicit unevaluable states, null Brier/log-loss when no held-out observations exist, proper-score baselines, confusion matrix, ROC-AUC only when both classes exist, calibration bins, and sample/exclusion counts. These can be ported independently. More invasive candidate changes—new challenger models, feature ablations, shrinkage and probability engine refactoring—remain separate experiments and must not alter live probabilities without paired chronological evidence.

### 17.2 Current production gap: missing DXY was zero-filled
Inspection of current `integration-platform/main.py` showed that absent or unusable DXY was represented by zero-valued `dxy_ret_1h` and `dxy_corr`. This could make missing context appear like observed neutral DXY behaviour. The production feature selector already excludes DXY when `dxy_available` is false, so zero-filling was unnecessary.
- Replaced those zero values with NaN.
- Extracted `short_term_feature_columns(dxy_available)` to make optional DXY feature inclusion explicit.
- Added a regression test confirming DXY columns are absent from EUR/USD-only mode and present only when the DXY feed is eligible.
- No model weights, probability outputs, thresholds or live execution rules were changed by this port.

### 17.3 Runtime/cache and data-quality candidate review
`audit-short-term-runtime-and-cache` is 6 commits ahead and 29 behind; `data-quality-freshness-gate` is 7 ahead and 33 behind. Their useful concepts include deterministic exact-input probability caching, completed-candle validation, explicit stale-feed rejection, and avoiding missing-DXY zero imputation. The integration branch already contains exact-input caching and hourly candle validation from earlier integration work; the missing-DXY correction above was extracted. DXY provider cache/cooldown remains a possible follow-up, but it must not hold a network call while a global lock is held or silently serve stale DXY as fresh. FX-session-aware missing-interval accounting still requires separate tests before porting.

### 17.4 Macro evaluator regression status
- Run #504 passed after correcting the CPI expected value and invalid-series fixture. This covers the macro data module and existing suite at commit `e57ab2f444128dca3a1d81a7aa47ea89830b145a`.
- The newly added evaluator-level tests initially exposed a test-fixture key mismatch: the evaluator normalizes integer horizons to keys `"1"` and `"3"`, not `"1.0"` and `"3.0"`. The test was corrected. Run #508 is queued/in progress; no pass is claimed until it completes.
- A successful synthetic evaluator test is only a code/leakage regression check. Actual ALFRED retrieval, data lineage, real historical skill and effective independent sample sizes remain unverified.


### 17.5 Selective probability diagnostics implementation
The unique diagnostic portion of `v4.4-phase1-diagnostics` has now been ported into the existing `probability_engine.py` on `integration-platform`, without importing its challenger models, feature ablation, shrinkage, or calibration/model-selection changes.
- `_metric_bundle` now validates equal input lengths and binary labels, excludes non-finite aligned rows pairwise, and reports excluded/sample counts.
- Empty or wholly invalid evaluation returns `status=not_evaluable` and null scores rather than a misleading Brier/log-loss/accuracy of zero.
- Scored results add precision, recall, ROC-AUC (only when both classes exist), predicted/actual up rates, probability dispersion, calibration gap, confusion matrix and calibration bins.
- Added `tests/test_probability_diagnostics.py` for empty data, standard metrics, single-class ROC-AUC, non-finite exclusions, mismatched arrays and invalid labels.
- This helper is used by the existing probability engine for proper scores; no live model architecture or probability calibration rule was changed. CI is being rerun after the import and tests were committed. No result is assumed until GitHub reports completion.


## 18. Mandatory integration and merge directive

**The purpose of `integration-platform` is to integrate the repository's useful, validated work and prepare a coherent release for `main`. Branch recovery is not a substitute for eventual integration.**

Every relevant feature branch, pull request, and research branch must receive an explicit final disposition. When an identified problem has been corrected and the recovered changes satisfy the evidence and compatibility gates below, the work must be integrated into `integration-platform`. Do not leave completed, approved work permanently stranded on a source branch.

### 18.1 Required path to integration

1. **Inspect:** Record the source branch/PR head SHA, merge base, ahead/behind counts, changed files, unique commits, dependencies, and overlap with current integration code.
2. **Diagnose:** Identify concrete defects, stale assumptions, security/data-quality risks, duplicated work, and incompatibilities. Record each issue and the proposed correction.
3. **Correct:** Fix the identified issues on the source branch when that is safe and maintainable, or selectively port/rebuild the valuable capability on `integration-platform` when the source branch is too divergent, obsolete, or architecturally incompatible.
4. **Verify:** Add reproducible regression tests for corrected defects and run the relevant full CI suite. Forecast/model changes additionally require leakage-safe chronological evaluation against appropriate baselines; data/provider changes require provenance, freshness and failure-path tests; execution changes require quote-side, spread, timestamp and valid-risk-geometry tests. A green CI run alone does not prove forecast skill.
5. **Integrate:** Once the applicable gates pass, merge the corrected source branch if it is cleanly compatible, or merge/commit the selectively recovered implementation on `integration-platform`. Resolve overlap deliberately and preserve the current production API contract unless a versioned change is explicitly approved.
6. **Close the loop:** Record the integrated commit/PR, tests and evidence, and mark the source branch as merged, superseded, or retained for research with a specific reason. Do not leave the recovery queue indefinitely marked as pending after the work has been integrated.

### 18.2 When a branch is far behind or divergent

A high behind-count is a risk indicator, not an automatic rejection. First determine whether the branch's unique work can be reconciled safely. If it can, correct conflicts and merge it after tests. If a wholesale merge would reintroduce obsolete code, regress corrected production logic, duplicate current functionality, or create excessive integration risk, do not force that merge. Instead, port or rebuild the useful capability against the current integration architecture, test it, and commit the recovered implementation to `integration-platform`. This counts as integration of the capability, but must be documented as a selective recovery rather than falsely described as a merge of the original branch.

### 18.3 No permanent parking of resolved work

- Do not reject or abandon useful work solely because its branch is old, behind, or inconvenient to merge.
- Do not merge unresolved defects merely to reduce the branch list.
- Do not keep a corrected, validated capability isolated once its integration gates pass.
- Do not merge research-only model changes into live forecasting or execution paths without the required out-of-sample evidence.
- Do not merge directly into protected `main` during this integration phase. Complete and validate the work on `integration-platform`; production promotion remains a separately reviewed release step.

**Completion standard:** every candidate must end in one of these explicit states: integrated by merge; integrated by selective port/rebuild; retained as research with a documented promotion gate; superseded by a named implementation; or rejected with a concrete reason. “Too divergent” by itself is not a sufficient final disposition.



## 19. Entry-monitor branch disposition (2026-12-05)

Source: `v4.4-forecast-entry-monitor`, source `main.py` blob SHA `43f21613098344c3ff4e15dbbe03a8c0bde67739`. At inspection it was 6 commits ahead and 44 behind `integration-platform`; its unique diff was concentrated in `main.py` (+311/-32) and did not provide a dedicated test file. Wholesale merge is not appropriate because it would reintroduce stale application code over subsequent integration fixes.

The source branch contains useful persistent Telegram entry monitoring, expiry checks, candle freshness checks, entry-zone/crossing alerts and one-alert-per-setup state. The current integration branch already had an entry monitor, atomic state persistence, startup/shutdown task lifecycle, and quote availability safeguards. The selective recovery therefore focuses on the missing stale/future timestamp gate rather than replacing the current monitor with the older implementation.

- Added `is_entry_setup_fresh` to `main.py`. It fails closed unless the setup has BUY/SELL direction, a timezone-aware creation timestamp, a forecast horizon from 1–7 days, and a valid completed-candle timestamp no more than 135 minutes old and not in the future. It also expires setups at the requested horizon.
- Replaced the inline monitor timestamp checks with this single testable helper.
- Added `tests/test_entry_monitor.py` covering valid, expired, missing/stale candle, future candle, naive timestamp, invalid signal and invalid horizon cases.
- Selective recovery commit: `57e705ab237b8ea1ff46a9bc33cd6fae86ef4caa` (helper and monitor wiring); test commit: `224510059cd0c73f4d5db6325559e7663791a241`.
- CI run 47553548352 was in progress at documentation time; no passing result is claimed until completion.

**Disposition:** integrated by selective port/rebuild on `integration-platform`; original branch not merged because its 44-commit lag makes wholesale replacement unsafe and current integration already contains the monitor foundation. The source branch's alert-crossing behavior is not claimed as integrated. BiQuote remains indicative only and must never be represented as a Headway fill or independent provider confirmation.


## 20. Additional execution, audit, runtime and macro branch dispositions (2026-12-05)

### 20.1 `v4.4-live-execution-calibration`
Source head `08cf67a53a4d7e093a45084065e26f187a83f405`; 4 commits ahead / 49 behind the integration branch at review. Its distinct calibration routine fits Platt scaling to an older two-model XGBoost/RandomForest OOF stream, with a 70/30 chronological split and conditional adoption when holdout Brier improves. The current integration branch has replaced that pipeline with the nested, purged multi-level probability engine, fold-level baseline checks, and gated residual calibration diagnostics. Porting the older calibrator would downgrade the model architecture and duplicate calibration logic. Its entry/SL/TP geometry is also already present in the current API, with additional feed-consistency and spread-cost gates.
**Disposition:** superseded by the current `probability_engine.py` and current execution gates. No branch merge or calibration port. Its claimed holdout improvement is not independent evidence of live-market profitability.

### 20.2 `audit-hardening-dec-2026`
Source head `b8391fdaa59aadcba56417d489a2d30f4b6233ed`; 16 commits ahead / 47 behind. Its tests cover request validation, numeric adapters, RSI/ATR/ADX, entry-level geometry, static calendar fields and response compatibility. These behaviors are represented in current code/tests; the source branch's main implementation is an older snapshot and its test suite does not add a distinct security fix or a new independently useful audit gate. The source branch's direct BiQuote/candle checks are superseded by current explicit feed-consistency and BiQuote provenance restrictions.
**Disposition:** superseded by current integration implementation and existing regression coverage; wholesale merge rejected to avoid restoring old application code. No unique unported capability identified in this review.

### 20.3 `audit-short-term-runtime-and-cache`
Source head `f4ecdd58a4cdc4c3bb897161b60522ebdcef4d71`; 6 commits ahead / 42 behind. Its exact-input probability cache is already present in `integration-platform/main.py`: key includes forecast horizon, features, training rows/targets/timestamps and live features; model execution occurs outside the cache lock; cached results are deep-copied and bounded to six entries. Its completed-candle validator and provider fallback checks are also present in the current branch.
**Disposition:** superseded by existing integration code. No duplicate cache or stale-feed implementation ported.

### 20.4 `data-quality-freshness-gate`
Source head `a78b9cb911337e300f19c850f1fd93c97b02b0f1`; 7 commits ahead / 46 behind. Its completed-candle validator and source fallback logic are present in current `main.py`. The source branch still zero-fills missing DXY features, whereas current integration deliberately preserves missing values and excludes DXY from the feature set when unavailable.
**Disposition:** freshness capability already integrated; missing-DXY behavior on source branch is explicitly not reintroduced. Branch superseded by current freshness gate plus missing-data regression fix.

### 20.5 `macro-v2-forecast-fix`
Source head `77c5f931b23ac69f1b08fd85548dcfdad024de9c`; 2 commits ahead / 34 behind. It adds `POST /forecast/v2`, a monthly path endpoint using the corrected real-rate convention and explicitly labels the latest completed monthly FRED observation as a reference rate, not a live quote. Current `/forecast` already uses the dedicated `macro_math.py` implementation and returns the monthly forecast path, reference observation date/age, USD-per-EUR convention, and explicit non-executable macro limitations. A second route would duplicate the same product surface and create unnecessary contract ambiguity. Its focused tests exercise the duplicate endpoint rather than a missing capability.
**Disposition:** superseded by the current `/forecast` + `macro_math.py` contract. No extra endpoint added; preserve the existing API contract.

These are explicit source-branch dispositions, not claims that every original commit was merged. Each capability was compared against the current integration implementation before being classified.


## 21. Macro and probability-engine branch dispositions (2026-12-05)

### 21.1 `long-horizon-ppp-audit`
At comparison: 18 commits ahead / 41 behind. The source branch introduces the correct USD-per-EUR PPP identity and a historical evaluator. The current integration branch already contains a more complete `macro_math.py` with input validation, AR(1)/random-walk selection and conditional path distributions; it also contains `macro_validation.py` using the macro vintage reconstruction module and expanding-origin evaluation. The source branch's simpler `macro_math.py` and evaluator would be a regression if copied over.
**Disposition:** superseded by `macro_math.py`, `macro_data.py` and `macro_validation.py` already integrated and tested. No duplicate code port.

### 21.2 `brier-ensemble-calibration-upgrade`
At comparison: 13 commits ahead / 46 behind. Its probability engine uses the same broad multi-layer stack, but older fold configuration and a less developed diagnostic contract. Current `probability_engine.py` has the nested purged engine, gated calibration, drift attenuation, shadow comparison hooks and explicit metric semantics. Its added test file duplicates current purged-fold, drift and calibration identity tests. No evidence from the branch demonstrates better chronological live-market performance than the current engine.
**Disposition:** superseded by current `probability_engine.py`; no wholesale merge or replacement.

### 21.3 `audit-incorporation-phase-1`
At comparison: 18 commits ahead / 41 behind. Its unique additions include a simple shadow challenger, feature-ablation evaluation and shrinkage candidate comparisons. Those are research diagnostics, not automatically eligible to alter live probabilities. Current engine already has a shadow comparison framework and drift-aware gated calibration; current integration also has probability diagnostics and paired-block comparison utilities. The branch's research additions were not shown to improve an independent, sufficiently large chronological holdout in this review.
**Disposition:** retain source branch as research material only; do not promote challenger, ablation-selected features or shrinkage into live signals without predeclared walk-forward evaluation, sample sufficiency, uncertainty bounds and a reproducible improvement over the current engine.

### 21.4 `v4.4-phase1-diagnostics`
At comparison: 4 commits ahead / 41 behind. Its distinct diagnostic metrics were selectively ported earlier into current `probability_engine.py` and covered by `tests/test_probability_diagnostics.py` (unevaluable samples, null scores, exclusion counts, proper-score baselines, confusion matrix, ROC-AUC eligibility and calibration bins).
**Disposition:** integrated by selective port; original branch not merged because the implementation now exists in the current engine and wholesale merge would restore stale surrounding code.

### 21.5 Research boundary
These dispositions distinguish capability integration from source-branch merges. A model candidate is not promoted merely because it is present on a branch or has a passing synthetic test suite. Forecast-skill promotion requires chronological, leakage-safe evaluation on actual market observations, with a suitable past-only baseline and sufficient non-overlapping evidence.


## 20. Live execution calibration branch disposition (2026-12-05)

Source: `v4.4-live-execution-calibration`, source `main.py` blob SHA `08cf67a53a4d7e093a45084065e26f187a83f405`. Compared with `integration-platform` at the review point: 4 commits ahead, 55 behind, common merge base `022bb17009a4de49309e2c5405527cf1dd91d731`; its only changed file was `main.py` (+194/-14).

The branch's principal proposed addition is chronological Platt scaling over pooled walk-forward predictions. It splits those OOF predictions into an earlier calibration segment and later holdout, then only fits/applies a live calibrator if holdout Brier improves. This is a sounder gate than in-sample calibration, but the implementation belongs to an older, two-model XGBoost/Random Forest pipeline and cannot be transplanted into the current nested multi-layer probability engine as-is.

The current `probability_engine.py` already implements a more conservative purged three-way calibration process: cross-fitted meta-level predictions, a later untouched holdout, a calibration improvement gate, and attenuation under covariate drift. It also reports calibration status, sample counts, holdout Brier/log loss and gate strength. This is a stronger architectural successor to the candidate's calibration idea. The candidate's old entry-price construction and macro/data path are also superseded by the current integration implementation and its BiQuote provenance restrictions.

**Disposition:** superseded by the named implementation `probability_engine.py` on `integration-platform`; no source code port or wholesale merge. Preserve the source branch for historical reference. Its calibration concept is retained in a more leakage-resistant implementation; do not claim its old Platt calibrator was merged.

## 21. Audit-hardening branch disposition (2026-12-05)

Source: `audit-hardening-dec-2026`. Compared with `integration-platform` at the review point: 16 commits ahead, 53 behind, common merge base `fa1082df6174d621e234b49bbe203d821db5bd09`; changed files were the workflow, `main.py`, and `tests/test_main.py`.

The source workflow compiles only `main.py`, runs pytest, and omits the integration branch's explicit Ruff undefined-name/use-before-assignment checks and compilation of the macro/probability modules. Its `main.py` is based on an older application architecture and does not include the current nested probability engine and later safety changes. Its test file is a shorter subset of tests already present in `integration-platform/tests/test_main.py`; those checks are retained in the current, expanded suite. Therefore neither the old application file nor its workflow should replace the integration versions.

The branch's test coverage for entry geometry, spread rejection, candle freshness, purged folds, cache identity and endpoint runtime is already represented in the current suite, with additional integration-specific tests for BiQuote provenance, macro path/convention, missing DXY and probability diagnostics.

**Disposition:** superseded by the current `integration-platform/main.py`, `tests/test_main.py`, and stricter `.github/workflows/quality-checks.yml`. No source code port or wholesale merge is warranted. This is not a rejection of the hardening work: the applicable safeguards and tests are already integrated in the newer implementation.


## 22. Runtime/cache and data-quality branch dispositions (2026-12-05)

### 22.1 `audit-short-term-runtime-and-cache`
Compared with integration at review: 6 commits ahead, 49 behind; common merge base `f383d5542652fc66c2194b60c966e35cd539f9f8`. Changes touched the workflow, `main.py`, and `tests/test_main.py`.

The candidate's exact-input probability cache and deep-copy behavior are already present in the current integration branch, including a regression test proving identical-input hits and changed-candle misses. Its H1 completed-candle freshness checks, feed validation, runtime undefined-local regression test, and entry-monitor expiry/candle-age protections are also present in the current implementation and test suite. The candidate's additional DXY caching/cooldown concept was not a safe independent improvement to port from this snapshot: the branch's provider-fetch block still performs provider requests directly and does not provide a distinct, fully tested cache implementation that can be lifted without coupling it to its older endpoint code.

**Disposition:** superseded by the current `main.py` exact-input model cache, `validate_hourly_ohlc`, `is_entry_setup_fresh`, and corresponding tests. No source code port or wholesale merge.

### 22.2 `data-quality-freshness-gate`
Compared with integration at review: 7 commits ahead, 53 behind; common merge base `0e86c4040b3737dccb1c7a4f19f6075784203965`. Changes were limited to `main.py` and `tests/test_main.py`.

Its core contribution—completed H1 candle validation, rejection of stale/invalid OHLC, and protection against future/overlapping target leakage—is already represented in current integration code and tests. Its older DXY missing-data fallback sets `dxy_ret_1h` and `dxy_corr` to zero, which is specifically incompatible with the current correction that preserves missing values as NaN and excludes unavailable DXY features. It must not be merged.

**Disposition:** superseded by the current freshness validator and missing-DXY-safe feature selection; no source code port or wholesale merge. The zero-imputation behavior is explicitly rejected.

## 23. Brier ensemble calibration branch disposition (2026-12-05)

Source: `brier-ensemble-calibration-upgrade`, 13 commits ahead and 52 behind integration at review; merge base `f88b55e623c55c2c5f6768508bf6c5ecaa39c789`. The branch added a replacement `probability_engine.py` (+521 lines) and changed `main.py`; it is not a clean incremental patch.

The branch's main concepts—purged expanding folds, multiple candidate learners, cross-fitted stacking, a gated calibration layer and covariate-drift attenuation—are already represented in the current integration `probability_engine.py`. The current implementation has deliberately lower model iteration counts and fold settings to reduce request latency while retaining the purged nested validation structure. The branch's replacement module is not merged because it would overwrite the current resource-tuned implementation. Its small direct tests cover purged folds, drift-gate bounds, single-class probability handling and identity calibration; current tests cover the broader probability diagnostics and runtime integration. No claim is made that either branch demonstrates live-market forecast skill; that still requires a real, chronological, independently reproducible evaluation.

**Disposition:** superseded by the named current `probability_engine.py` implementation. No source module merge or live model promotion.

## 24. Macro-v2 route recovery (2026-12-05)

Source: `macro-v2-forecast-fix`, 2 commits ahead and 41 behind integration at review; merge base `3ae702c98bcb5d932afb58a15cdf909c79360849`. The source adds a distinct `POST /forecast/v2` route and route tests. The useful capability is a versioned URL for the current monthly macro path, with explicit metadata that the reference rate is the latest completed monthly FRED observation and is not a live quote.

Rather than copying the old branch's macro implementation and its separate schema/engine, the route was added as an alias to the current `get_forecast` implementation, preserving the existing `macro_math.py` calculations, response adapter and backward-compatible `POST /forecast` contract. The versioned route's test checks the monthly path, confidence-interval ordering, quote convention, non-executable macro status, invalid horizon rejection, and equivalence with the legacy route.

- Route recovery commit: `ee41505eb6cd91d25531a1285d53fa2bfdabdf22`.
- Test commit: `c185f26fd8a7e1683b6f427a9fc638344536c620`.
- CI run 47555171356 was still running at documentation time; do not claim a pass until it completes.

**Disposition:** integrated by selective port/rebuild as a versioned route alias; original branch not merged because its old macro engine and response schema are superseded by current macro_math implementation. The existing legacy route remains available.


## 25. Independent ARIMA branch disposition (2026-12-05)

Source: `feature/arima-independent-engine`, 4 commits ahead and 60 behind integration at review; merge base `022bb17009a4de49309e2c5405527cf1dd91d731`. The source adds `arima_engine.py`, edits a legacy `main_v5_3.py`, and adds focused tests. The independent engine and its test suite are already present on `integration-platform); the `arima_engine.py` blob SHA is identical to the source branch (`0042f65ae2614dbeae72fc67c1f6441329ee8739)). The workflow compiles the module. The legacy `main_v5_3.py` wiring is not copied into the current v4.4 macro route: the engine remains a standalone independent research/diagnostic engine and is not promoted into live macro probabilities without comparative chronological evidence.

**Disposition:** integrated by selective port/rebuild (already present; identical engine blob); legacy application wiring superseded/not ported. Keep ARIMA independent and non-blocking.

## 26. DXY provider runtime-cache recovery (2026-12-05)

The useful DXY caching/cooldown work from `audit-incorporation-phase-1` has now been selectively rebuilt on the current integration branch. `fetch_dxy_hourly_cached` caches successful hourly DXY history for 20 minutes, uses a five-minute cooldown after provider failures, returns a copy of cached data, and performs the provider request outside the global cache lock. During cooldown/failure, the existing pipeline continues in EUR/USD-only mode; DXY is never fabricated as a zero observation.

- Implementation commit: `49cae88cb5fd6612c8dbbb79e8b291798aee878d`.
- Added `tests/test_dxy_cache.py` for success-cache reuse/copy isolation, failure cooldown and proving the lock is not held during the provider call.
- The test commit is `e9faf0cf3ce2efc6c492c0d549d0c90ac66cc3e1`; CI run 47559058486 was in progress when recorded.

**Disposition:** integrated by selective port/rebuild from the useful DXY runtime/cache contribution; the old source `main.py` is not merged.


## 27. Forecast entry-monitor branch disposition (2026-12-06)

Source: `v4.4-forecast-entry-monitor` (source head reviewed: `43f21613098344c3ff4e15dbbe03a8c0bde67739`). The branch is substantially behind the current integration architecture. Its main additions are a persistent local-file Telegram monitor, entry-zone touch alerts, and crossing detection. The source implementation is not suitable for wholesale merge: its monitor treats a local JSON file as durable state, its alert is based on an indicative BiQuote quote rather than a verified Headway execution price, and its original version does not include the current integration's stricter source-candle freshness gate and newer provider provenance controls.

The current integration implementation already contains the relevant safer capability: structure-derived H1 entry levels; atomic local setup persistence; setup expiry and source-candle age validation (including rejection of missing/future timestamps); preparation and entry-zone alerts; and crossing-without-touch alerts. BiQuote remains explicitly indicative only, not an independent confirmation source or execution venue. The entry monitor must never be represented as a trade fill or automatic execution.

- Added regression coverage for valid recent setups and rejection of stale, future-dated, missing-timestamp and expired setups in `tests/test_main.py`.
- Test commit: `80aac6f09f0eaa1c0c6841502dff7bfbb707f90f`.
- The GitHub contents API returned the commit successfully. Integration branch quality workflow run #536 completed successfully on branch tip `558c23311c06f3470f912977084700c6ec5ea776`, including these tests.
- The monitor implementation and freshness helper were verified on `integration-platform` at `b66ced68ff005b55d7aa74ddf713b527152bb3fe`.

**Disposition:** superseded by the current integration monitor implementation, with additional freshness regression tests integrated by selective test port. Do not merge the stale source `main.py`. Require a passing integration CI run before promoting this branch's disposition as fully validated.


## 28. Live execution calibration branch disposition (2026-12-06)

Source: `v4.4-live-execution-calibration`, source head `08cf67a53a4d7e093a45084065e26f187a83f405`. The branch adds a chronological Platt-scaling attempt over the older two-model OOF probability pipeline and exposes calibration diagnostics. Its source `main.py` is based on an older pipeline and cannot be merged as a replacement.

The calibration concept is already superseded by the current `probability_engine.py`: its nested/purged cross-fit architecture separates meta-model fitting, residual calibration and an untouched chronological holdout; it applies a gated calibrator only when holdout Brier improves, with a conservative sample-size gate. The current engine reports calibration status, holdout Brier/log loss and sample count. This is more leakage-aware than the source branch's simpler 70/30 split. The source branch's entry/stop/target geometry is also already represented in current integration code with completed-candle structure levels, ATR-based risk geometry and feed/calendar/provenance gates.

**Disposition:** superseded by `probability_engine.py`'s purged three-way gated calibration and the current short-term execution safety pipeline. No source code merge or replacement is warranted. Do not interpret historical holdout improvement as proof of future live trading profitability; continue monitoring out-of-sample calibration and realised outcomes.


## 29. Audit hardening branch disposition (2026-12-06)

Source: `audit-hardening-dec-2026`, head `b8391fdaa59aadcba56417d489a2d30f4b6233ed`. This is an older application snapshot, not a clean additive patch. Its review confirms useful historical hardening around entry geometry, spread checks, event blocking and endpoint tests, but the current integration implementation has advanced beyond it.

Specific unsafe/stale behavior in the source includes zero-imputing unavailable DXY returns and correlations, and constructing a signal pipeline without the current explicit BiQuote provenance metadata, source-candle freshness gate, exact-input probability-engine cache, DXY provider cache/cooldown, and current probability-engine diagnostics. Its workflow is also less comprehensive than the integration workflow. Replacing current files with this branch would regress data-quality and provenance safeguards.

The current integration code retains the useful entry geometry, spread/ATR gating, calendar blocking and API safety tests while adding the missing-data and provider-failure protections. The source tests are a smaller subset of the expanded integration tests.

**Disposition:** superseded by the current `integration-platform/main.py`, `probability_engine.py`, and `tests/` suite. No wholesale merge and no independent code port required; its applicable protections are already retained in the newer implementation. The source's DXY zero-imputation is explicitly rejected.


## 30. Audit incorporation branch disposition (2026-12-06)

Source: `audit-incorporation-phase-1`, head `10b918fbab70a936107de19ac7ff2a775ead1a0f`. The branch contains the current-style probability engine, DXY cache/cooldown, exact-input probability cache, and extensive research diagnostics. Its useful runtime DXY cache/cooldown contribution was already selectively rebuilt and recorded in section 26. The current integration probability engine already contains the purged three-way gated calibration, drift attenuation, OOF diagnostics and paired moving-block comparison; the current `main.py` already exposes these outputs and includes exact-input cache behavior.

The branch additionally contains `run_feature_ablation` and related tests. These are offline diagnostic utilities, not part of the request-time forecast path. They may be useful for a dedicated research/evaluation workflow, but adding a second, relatively large diagnostic surface to the production module without a current consumer would increase maintenance and test burden. They are therefore not promoted into the live API at this stage. The branch's BiQuote behavior remains subject to the current integration's unverified-source restrictions.

**Disposition:** runtime cache work integrated by selective rebuild (section 26); core probability/calibration work superseded by the current `probability_engine.py`; feature-ablation utilities retained as a research candidate, not promoted into the live request path. No wholesale merge.

## 31. Long-horizon PPP audit branch disposition (2026-12-06)

Source: `long-horizon-ppp-audit`, previously reviewed at 18 commits ahead/12 behind its then integration base; current branch comparison confirms substantial divergence from the latest integration head. Its unit-safe USD-per-EUR PPP identities are already present in the current `macro_math.py`. The current `macro_validation.py` is a more developed ALFRED point-in-time expanding-origin evaluator, with vintage-aware historical inputs, multiple horizons, interval/probability diagnostics and block-bootstrap uncertainty summaries. It explicitly warns that overlapping monthly forecast origins are not independent and that the results are descriptive, not proof of a tradable edge.

The branch's simpler expanding-origin evaluator is therefore superseded. The existing `macro_data.py`, `macro_validation.py`, and associated tests remain research/evaluation infrastructure; their presence does not establish that real-world long-horizon forecast skill has been demonstrated or that the macro path is an executable trade signal.

**Disposition:** superseded by the current `macro_math.py`, `macro_data.py`, and `macro_validation.py` implementations. No source module merge and no live model promotion.


## 32. Remaining v4.4 branch dispositions (2026-12-06)

### 32.1 Runtime/cache audit — `audit-short-term-runtime-and-cache`

The branch's important protections are already present in the current integration code: exact-input probability-result caching, DXY success TTL/failure cooldown, finite materialization of live indicators before serialization, and endpoint/runtime regression coverage. The integration tests include cache-key identity, indicator/signal local assignment and a mocked short-term endpoint completion test. The older branch's DXY zero-fill is not accepted; unavailable DXY is excluded from the model input vector.

**Disposition:** superseded by the current runtime/cache implementation and its regression tests. No wholesale merge or additional code port.

### 32.2 Data-quality freshness — `data-quality-freshness-gate`

The branch adds useful H1 completed-candle validation and stale/invalid OHLC rejection tests. These controls are already in current `main.py` through `validate_hourly_ohlc`, provider fallback validation and explicit latest-candle age metadata. Current tests cover valid completed bars, exclusion of the still-open hour, stale data despite a large row count, and invalid OHLC rows. The branch's DXY zero-imputation is rejected and has already been replaced by optional DXY features.

**Disposition:** superseded by the current freshness gate and its regression suite. No wholesale merge.

### 32.3 Brier/ensemble calibration — `brier-ensemble-calibration-upgrade`

The branch contains a different probability-engine implementation. The current engine has evolved to purged chronological folds, nested model/stack calibration, an untouched chronological holdout, a calibration-improvement gate, drift attenuation and explicit Brier/log-loss diagnostics. Replacing the current engine with the branch version would discard newer leakage controls and the current diagnostics contract.

**Disposition:** superseded by the current `probability_engine.py`. No wholesale merge; no promotion based solely on a lower historical Brier score.

### 32.4 Undefined runtime locals — `fix-feed-consistency-undefined`

This narrow branch materializes variables used by the short-term signal path and adds safer ATR/feed-consistency handling. The current integration `main.py` already materializes RSI, directional indicators, trend, z-score and ADX slope before later use; it also validates ATR and initializes feed-consistency state explicitly. The runtime regression tests assert these variables are assigned and that a mocked short-term request completes without undefined-local failures.

**Disposition:** superseded by the current runtime hardening and tests. No additional port required.

### 32.5 Short-term runtime follow-up — `fix-short-term-forecast-runtime`

This branch has only small edits to the older main/probability modules. The current integration already includes the corresponding runtime safeguards and current probability-engine API. No unique capability was identified that is both missing and safe to port.

**Disposition:** superseded by current runtime implementation; no code port.

### 32.6 Independent ARIMA engine — `feature/arima-independent-engine`

The source branch's `arima_engine.py` is byte-identical to the existing integration file, and the integration branch already has the focused independent-engine tests. The capability is not wired into the production macro endpoint; it remains a separately callable research/diagnostic engine, not an approved replacement for the production AR(1)/random-walk macro model.

**Disposition:** already integrated identically; retain as isolated research capability. No further merge.

### 32.7 Macro v2 forecast correction — `macro-v2-forecast-fix`

The current integration branch contains the versioned `/forecast/v2` endpoint and the branch's monthly forecast path/reference metadata tests. The legacy `/forecast` API remains available. The versioned endpoint preserves the distinction between a macro reference-rate path and live executable pricing.

**Disposition:** integrated by prior selective port; current tests cover the versioned route. No branch merge required.

### 32.8 Accuracy-first challenger — `accuracy-first-v4.4`

This branch is a large, separate 72-hour research challenger with offline artifact training, volatility/distribution models, regime diagnostics, calibration and sealed-holdout promotion gates. Its own documentation correctly states that it is advisory only until trained on sufficiently long real H1 history and passes its promotion gates. The current production short-term engine remains unchanged; adding a large new inference surface or optional artifact path before real data provenance, reproducible training, artifact storage and sealed-holdout evidence are operationally verified would be premature.

**Disposition:** retain as a research candidate with promotion gate. Do not merge its model into the live API until real H1 data, artifact reproducibility, independent sealed holdout and production latency/failure behavior are demonstrated.


## 33. Historical data tooling and persistence branches (2026-12-06)

### 33.1 Incremental market-data journal — `incremental-market-data-journal`

The branch introduces a separate Supabase OHLC store and a migration with source-specific uniqueness and OHLC geometry constraints. Separation of market observations from forecast outcomes is sound. However, the proposed store has no accompanying test module in the branch diff, the read path merges provider rows by timestamp using a hard-coded priority, and the SQL migration has not been applied or verified against the target Supabase project's RLS/service-role configuration. Integrating it would also introduce a new runtime dependency and persistence path not needed for the current API release.

**Disposition:** retain as a data-infrastructure candidate; do not merge or apply its migration in this release. Before promotion, add tests for multi-provider conflict resolution, malformed/non-finite OHLC, pagination/row caps, empty/partial batch failure, idempotent upsert, and authorization/RLS. Verify the migration in a disposable Supabase project first.

### 33.2 Historical H1 acquisition dispatcher — `h1-acquisition-dispatch-bootstrap`

The workflow is manual-only and pins the downloader/auditor implementation to a fixed reviewed commit. It checks for the Twelve Data secret, uploads acquisition evidence, and fails closed if download or audit fails. It does not deploy or mutate the API. The implementation uses Twelve Data rather than BiQuote for historical lineage and creates a manifest/hash for audit.

**Disposition:** retain as a manual research/data-acquisition utility, outside the production API release. Run it with the repository secret and review the artifact before using any downloaded data for training; no acquisition artifact or training-readiness result is assumed to exist from code inspection alone.

### 33.3 Historical H1 re-fetch diagnostic — `historical-h1-refetch-diagnostic` and `fix-refetch-workflow-validation`

The diagnostic independently re-fetches a bounded historical period and classifies timestamp intervals without modifying production data. The follow-up branch replaces ambiguous pandas date parsing with explicit UTC formats and adds a clearer range validation. The diagnostic's own note correctly warns that timestamp gaps alone do not prove missing trading candles.

**Disposition:** retain the explicit-UTC validation follow-up for the manual diagnostic workflow; do not add this workflow to the production API path. Its artifact must be compared with the original acquisition and market-session calendar before any history is accepted as training-ready.

### 33.4 Gap-register integration — `integrate-gap-register-api`

This branch is a broad snapshot of the accuracy-first research engine and H1 audit tools, not a focused gap-register-only patch. Its engine has not passed a real-data sealed holdout promotion gate and its branch includes substantial unrelated model and workflow changes.

**Disposition:** superseded for production by the current H1 freshness gate; keep its historical gap audit as a research/data-quality utility. Do not merge the broad branch into the live API.

### 33.5 V6 provider/consensus branches

The provider-evidence, three-provider-consensus, BiQuote-live-feed and V6 probabilistic-engine branches are separate V6 research/application workstreams. They are not compatible drop-in updates to the v4.4 release branch. In particular, provider count must not be treated as independent consensus when upstream lineage is unverified; BiQuote remains indicative-only under the v4.4 policy.

**Disposition:** out of scope for this v4.4 release; do not merge these V6 branches into `main`. Their research can be reviewed in a separate V6 integration cycle when explicitly requested.


### 33.6 Macro forecast rebuild — `macro-forecast-rebuild`

This branch contains a materially distinct research extension: first-published Eurostat euro-area HICP, ALFRED-vintaged DEXUSEU/US CPI, common CPI reference-month alignment, a four-month maximum CPI age, and an expanded 1/3/5-year historical evaluation endpoint. The use of a first-published euro-area HICP series and explicit common-reference-month policy is worth retaining as a research/data-quality candidate. Its own specification states that it is not a production release and does not claim forecast accuracy or profitability.

The current integration branch already has the production macro forecast, ALFRED point-in-time reconstruction, and an expanding-origin evaluation module with interval/probability diagnostics. The rebuild branch's broader data stack and endpoint are not a safe drop-in replacement: it adds a second macro data path and route contract, relies on a Eurostat release-date proxy, and needs independent verification of source availability, CPI rebasing, vintage alignment, real-data sample size and historical scoring before production adoption.

**Disposition:** retain the Eurostat first-publication/common-reference-month approach as a research candidate; do not merge its broad macro rebuild or add `/macro_backtest` to the release contract yet. Promotion requires reproducible real-data vintage retrieval, verified source release semantics, a comparison against the current ALFRED pipeline and naive/relative-PPP benchmarks, and sufficient non-overlapping out-of-sample origins.


## 34. Essential H1 data-quality tooling — selective integration (2026-12-06)

Source: `fix-fx-session-gap-audit`, reviewed against the v4.4 `main` release. The source branch is a broad research snapshot and is not merged wholesale. Its standalone `audit_eurusd_h1.py` and focused audit tests were selectively ported to `integration-platform`; no HTTP route, forecast calculation, runtime provider, database, or deployment behavior is changed.

The utility audits historical EUR/USD H1 CSV data before model training/evaluation. It checks timestamp validity and duplicates, OHLC numeric/finite/positive values and high/low geometry, separates long closures from likely intraday session gaps, flags large hourly returns for source verification, and verifies a sidecar acquisition manifest against the CSV SHA-256 and expected symbol/timeframe/completed-candle metadata. A matching hash verifies file-to-manifest consistency; it does not independently authenticate the provider or establish source independence.

The auditor is deliberately recovery-oriented. Unsorted observations are sorted chronologically for analysis and reported as a warning; non-hour-aligned candle labels are recorded rather than rejected because providers can use different bar-boundary conventions. Intraday gaps and large returns are surfaced as evidence for downstream handling, not automatic reasons to discard an otherwise useful history. The utility never fabricates missing candles or overwrites the source CSV. Only failed acquisition/integrity checks or an absence of usable rows prevent the report from marking the history ready. Downstream evaluation should retain gap/outlier flags and use available observations/features rather than treating every imperfection as fatal.

**Disposition:** integrated by selective port/rebuild into the integration line as offline, recoverable data-quality tooling. Not a live forecast dependency and not yet merged to production `main`. The purpose is to make more historical evidence usable while clearly exposing uncertainty—not to make the application fail whenever a feed is imperfect.
