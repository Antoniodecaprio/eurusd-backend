# V6 Single-Mishap Lock

WIP limit: 1
Active task: T02
Status: IN_PROGRESS — Provider Audit bounded retrieval and visible terminal state
Started: 2026-12-26

## T01 — BOUNDED_PARTIAL_FIX (closed with follow-up)
- Historical 497.5 MB forecast-path event remains unexplained; no causal memory fix was applied.
- Two post-deploy H1/48/5000 forecast-path requests completed in 0.894s and 0.775s. Peak RSS was 196.9 MB and 188.3 MB respectively; request RSS increments were +17.8 MB and +17.7 MB.
- These runs did not reproduce the historical peak. Non-reproduction on the later/fresh instance is not proof of a fix and does not satisfy the 80% memory-accounting gate.
- The 497.5 MB event was recorded on instance `srv-dcj9crrncjis73frkjg0-w4pqz`, an older instance with workload history dating back several days. Later runs were on newer/fresh instance capacity. This is temporal/instance context, not a proven causal contributor.
- No fix is claimed. Follow-up T01b is P1 and investigates sustained-load RSS accumulation with up to 20 sequential requests.



## T02 — Fix Provider Audit infinite CONNECTING state

### Scope
Bound the independent Twelve Data and Yahoo Finance provider fetches, return an explicit terminal provider status, preserve fresh successful partial results, and make stale retained results visibly distinct. Existing commit `b3683eff` is partial pre-work only; it is not a verified fix.

### Guardrails
- Keep one active task only. T01b and T03–T08 remain BLOCKED.
- Do not run parallel heavy simulations or multiple validation requests.
- Do not reduce origin count, training history, simulation count, candidate grid, calibration, or output fields silently.
- Do not disable or weaken the 64 MB safety margin.
- Preserve chronological out-of-sample evaluation, no-leakage rules, random-walk baseline and research-only mode.
- No Render plan upgrade, paid resource, environment-secret change, broker action, or production promotion.
- A code push to the V6 branch may auto-deploy to the V6 staging service; verify the exact diff and tests before pushing.

### Evidence so far
- User-reported Validation rejection: `rss=497.5MB estimate=52.6MB available_budget=0.0MB safety_margin=64.0MB limit=512.0MB`.
- Render metrics on 2026-12-26: approximately 482–484 MB RSS against 512 MiB limit.
- `v6/runtime_guard.py` performs single-slot admission control and uses a 64 MB safety reserve.
- `v6/forecast_api.py` imports NumPy and pandas at module import time; candidate only, not established as root cause.

### Definition of done
1. Backend provider calls run within a documented bounded latency budget that fits inside the client request timeout.
2. Behavioral tests prove timeout handling, HTTP failure handling, and preservation of successful Twelve Data observations when Yahoo fails; tests are discoverable and pass in CI.
3. Client retry semantics are bounded and cannot retry a backend timeout or extend total wait unpredictably.
4. Fresh successful provider data is displayed as fresh; retained prior data is prominently labelled stale/degraded.
5. One post-deploy Provider Audit screenshot shows a terminal state, never CONNECTING.
6. Live provider endpoint returns a terminal payload within the client timeout, with HTTP status, response time, per-provider status and partial data checked.
7. Forecast, Model Arena, AIRE, Macro, Validation and forecast-path regression checks pass without changing model/validation/safety settings.
8. Journal, diagnostics, UI registry, backlog and this lock updated with exact test evidence and commit SHA.

### Current state — updated 2027-01-02
The backend portion of T02 is now verified in live V6 staging. Merged backend commits: PR #68 `caff315e69b5052a24dd7fcf3d047641e7c2b6a3`, PR #69 `037482ae4faac3f549ca3f434ecdb37159d73838`, PR #70 `9adf20769332adfa6a49073b8b61162473372dbf`, and PR #72 `c82f496d0c8e1f9a60b6236402719d7812bbb927`. The live H1 endpoint returned HTTP 200 in 23.071s (<30s), with 168 matched candles, explicit partial provider state, fetch 15,882ms, comparison 5,808ms, persistence 6,799ms, and zero pending provider writes. Supabase read-only queries verified the Twelve Data manifest (3,548 observations / 8 chunks / 8 links) and BiQuote manifest (168 observations / 1 chunk / 1 link); all 3,716 observations are linked, with zero missing or invalid chunks. No schema change was made.

Backend CI on PR #72 passed: 784 pytest cases passed, 1 skipped, 12 warnings and 12 subtests passed; the V6 forecast suite passed. The live request remains a truthful partial result: Twelve Data and BiQuote are usable, Yahoo returned HTTP 429, and Dukascopy reached the 10-second provider deadline. No quote/consensus is inferred from unavailable providers.

The frontend stale-retained UI is implemented separately in draft PR #71 `e5abd8ef136d4f1aef0d40ab057fc4cd45914d92`: 30-second total request deadline, one retry only for an immediate network TypeError within 2s with 500ms backoff inside the same deadline, no retry for HTTP errors/abort/slow transport; distinct fresh-complete, fresh-partial, unavailable, provider-stale-cache and stale-retained states. Its GitHub frontend test/build/forecast/backend checks pass and Wrangler dry-run passes. The external `Workers Builds: eurusd-v6` check failed for PR #71; its Cloudflare dashboard build details are not accessible from the connected tools. No Worker deployment or live stale-retained screenshot has been verified. The user-supplied terminal partial-state screenshot continues to satisfy the non-CONNECTING screenshot item, but not the stale-retained visual item.

T02 remains IN_PROGRESS and WIP=1 stays locked. Do not start T03 until the Worker build issue is resolved, PR #71 is safely deployed, and a controlled failed refresh visibly displays the retained prior response as stale.
 
## Evidence Log — 2026-12-26 profiling-only session

### Measured Render process/workload evidence
Render service: `EURUSD-V6-staging` (`srv-dcj9crrncjis73frkjg0`), 512 MiB memory limit, one service instance. Service start command is `uvicorn v6_app:app --host 0.0.0.0 --port $PORT`; no `--workers` argument is configured, so Uvicorn's default single worker applies.

| Measurement | RSS start | RSS peak/end | Delta | Duration | Interpretation |
|---|---:|---:|---:|---:|---|
| Process startup, 2026-12-22 | — | 164.2 MB | — | — | Baseline startup RSS |
| Currency refresh, 2026-12-22 | 193.8 MB | 279.0 MB | +85.1 MB | 103.7 s | Largest measured currency-refresh increment on old instance |
| Currency refresh, 2026-12-26 | 160.1 MB | 251.7 MB | +91.5 MB | 91.4 s | Largest measured currency-refresh increment in current evidence |
| Forecast-path, 2026-12-25 | 414.2 MB | 497.5 MB | +83.3 MB | 191.9 s | Reached exact RSS reported in Validation rejection |
| Forecast-path, 2026-12-25 | 357.3 MB | 384.6 MB | +27.3 MB | 21.0 s | Additional observed forecast-path increment |
| Forecast-path, 2026-12-25 | 328.4 MB | 350.3 MB | +21.9 MB | 17.7 s | Additional observed forecast-path increment |

A separate process-start measurement on 2026-12-26 showed 167.4 MB; a second new instance showed 170.6 MB. The older instance started at 164.2 MB on 2026-12-22 and later reached 497.5 MB. This shows workload-associated RSS growth, not a 497 MB static import baseline. Workload deltas are observations at different points in the process lifetime and are not independent heap allocations; do not sum them as an allocation ledger.

### Static import-cost proxy (local isolated Python 3.13.5, not Render)
The clean `python -S` import sequence in the profiling container measured these incremental RSS deltas: FastAPI +26.5 MiB; Uvicorn +4.3 MiB; NumPy +8.5 MiB; pandas +29.0 MiB; SciPy +1.0 MiB; statsmodels +14.4 MiB; scikit-learn +38.6 MiB; Numba +38.9 MiB; requests +4.6 MiB. `arch` and `yfinance` were not installed in that container. These are host-specific sequential import deltas, not Render measurements and not all necessarily additive in the deployed import graph.

V6 source review shows:
- `v6_app.py` loads the V6 routers; `v6.forecast_api`, `v6.forecast_path_api` and `v6.adaptive_accuracy` import NumPy/pandas at module load.
- `v6.research_models` imports NumPy/pandas/requests at module load, but explicitly defers Numba; statsmodels and `arch` imports are inside ARIMA/GARCH functions. Numba only loads when `V6_ENABLE_MSM_NUMBA=1`.
- V6 requirements include FastAPI, Uvicorn, pandas, yfinance, requests, statsmodels, arch, scikit-learn and numba. Actual Render per-import deltas remain unmeasured.
- Provider candle caches retain DataFrames. User-reported counts (M15 4,999; H1 4,999; H4 1,249; D1 4,999) would represent approximately 0.62 MiB for four float64 OHLC columns plus datetime indexes before extra columns, object overhead and copies. Candle row count alone does not explain the observed multi-hundred-MB growth.
- `v6.market_cache._CACHE` stores deep copies and keys include `minimum_candles`; expired entries are ignored on lookup but no general expiry sweep is evident.
- `v6.job_runner.ResearchJobRegistry._jobs` retains completed research results without a TTL or max completed-result count. This is an identified retention risk, but retained bytes have not yet been measured.
- `v6.arima_jobs._JOBS` has an explicit one-hour TTL and max retained count of 32.
- No evidence of a precomputed 5,000-path matrix retained at module scope was found. The 5,000 x 72 float64 path matrix itself is about 2.75 MiB; peak Python/native allocations and serialized/copy buffers still need runtime measurement.

### Current top observed memory drivers (workload deltas, not proven retained allocations)
1. Currency refresh: +91.5 MB (current instance, 2026-12-26).
2. Currency refresh: +85.1 MB (older instance, 2026-12-22).
3. Forecast-path: +83.3 MB (older instance, reached 497.5 MB).
4. Forecast-path: +27.3 MB (older instance).
5. Forecast-path: +21.9 MB (older instance).

These are the largest observed event deltas. They do not establish whether memory is retained by Python objects, allocator arenas, NumPy/native libraries, caches, or OS page residency.

### Coverage against RSS and conclusion
- Older process startup-to-peak RSS change: 164.2 MB to 497.5 MB = +333.3 MB.
- The measured workload deltas show large increments, but cannot be allocated into unique, non-overlapping contributors. Static import deltas are from a different container and cannot be used to close that gap.
- **Measured unique allocation total that can be defensibly reconciled to the 497.5 MB RSS: not yet available. Coverage is below the required 80%; root cause is not conclusive.**
- Top-level import profiling on the deployed Render runtime is incomplete. Per-cache resident bytes, per-DataFrame shape/dtypes/bytes, and native allocator attribution are still missing.

### Temporary diagnostic instrumentation
- Commit: `7411c8c07617db44b0cae2214fa2e174eee21e21` (`v6_app.py` only).
- `V6_MEM_PROFILE=1` was set on Render without triggering a deploy. Code is gated by that variable and logs only; no debug endpoint was added.
- It records RSS, loaded heavy-module counts, bounded byte estimates/counts for selected caches/jobs, and recent heavy-run records at module import completion, startup completion, and once after the first `/v6/forecast-path` and `/v6/adaptive-accuracy` request.
- At the time of this journal update, the diagnostic commit's Render deployment was still `update_in_progress`; no `v6_mem_profile` log rows had appeared. GitHub CI had completed compile and application-import checks and was running unittest safety regressions; pytest was pending. Do not infer deployment success or test success yet.

### Candidate fix (NOT APPROVED / NOT APPLIED)
Bound and expire the market DataFrame cache and completed MSM research-result registry after measuring their live retained bytes. Expected MB saved: currently unquantifiable; do not claim a saving before the diagnostic log reports those byte totals. Regression risk: more provider fetches/rate-limit exposure and more research recomputation/cache misses; expiry must preserve in-flight coalescing, freshness rules and result semantics.

### Credits / limits
Exact platform credit consumption is not exposed by the available GitHub/Render connectors, so numeric credits used cannot be verified. No Floot AI code-generation call was used in this profiling session. No local validation, live validation request, forecast request, fix, or model change was executed by this diagnostic session.

### Exact next measurement
1. Confirm Render deploy for commit `7411c8c` is LIVE; read `v6_mem_profile` logs for `module_import_done` and `startup_done`.
2. Record actual Render module counts and retained cache/job bytes.
3. After confirming the heavy slot is idle, trigger exactly one normal forecast-path request and inspect `after_first_forecast`.
4. Trigger exactly one H1 adaptive-accuracy request with `max_origins=12` and `minimum_training_candles=400`; inspect `after_one_validation` and the corresponding `v6_resource_run` peak. No parallel run.
5. Reconcile cache/job bytes plus import/allocator attribution to measured RSS. Proceed to a fix only if contributors are unambiguously identified and account for at least 80% of RSS.

### Session status
T01 remains IN_PROGRESS. T02–T08 remain BLOCKED. No fix has been applied. No model accuracy settings, sample counts, simulations, 64 MB safety margin, `trading_enabled`, promotion gates, or V4.4 files were changed.

 
## Evidence Log — 2026-12-26 follow-up: currency refresh retention lead

### Render check (one check used; deployment and profiler confirmed)
- Render deployment for instrumentation commit `7411c8c07617db44b0cae2214fa2e174eee21e21` completed LIVE. The subsequent journal-only deployment for `1dd658a` also completed LIVE; the instrumentation remains in the deployed code.
- Render log records from instance `srv-dcj9crrncjis73frkjg0-fr4qw`:
  - `module_import_done`: RSS 169.3867 MB.
  - `startup_done`: RSS 169.4219 MB.
  - Loaded module counts: NumPy 147, pandas 295, SciPy 323, yfinance 31; statsmodels 0, sklearn 0, numba 0, arch 0.
  - All instrumented caches/jobs empty at startup (estimated object overhead 64 bytes each).
- A second instance logged module import 170.4648 MB and startup 170.5000 MB with the same loaded-module counts. These confirm `V6_MEM_PROFILE=1` is active at runtime. No after-forecast or after-validation profile record was present in the first Render log check. No further deployment polling was performed.

### Primary lead tested locally — actual cache semantics
Source review of `v6/forecast_api.py` confirms the currency refresh route:
- Accepts only `M15`, `H1`, `H4`, `D1`.
- Calls `fetch_timeframe(tf, minimum_candles=900, fresh=True)` on every refresh.
- The underlying `v6.market_data` adapter is fixed to `SYMBOL = "EURUSD=X"`; `market_cache.fetch_timeframe` has no symbol argument.
- `fresh=True` removes the exact timeframe/minimum-candles key before the producer runs. This route therefore does not generate varying `minimum_candles` values or multiple currency-pair cache keys.

A local deterministic synthetic harness executed the fetched `v6/market_cache.py` cache implementation with a stub provider returning 4,999-row, five-numeric-column DataFrames:
| Scenario | Calls | Unique keys | Retained DataFrame bytes | RSS delta |
|---|---:|---:|---:|---:|
| Endpoint-shaped currency refresh: four allowed timeframes, fixed min=900, fresh=True | 20 | 4 | 0.915 MiB | +0.004 MiB |
| Deliberate cache-key stress: four timeframes × five min values (400/500/1000/2000/4999) | 20 | 20 | 4.577 MiB | +0.805 MiB |

These are local synthetic measurements, not Render measurements. They show that the proposed multi-pair/unbounded-minimum-key explanation does not fit the actual currency-refresh route. Do not patch `market_cache` based on the +85–91 MB workload signal.

### ResearchJobRegistry relevance
- `RESEARCH_JOBS` is called by `/v6/research/msm-rolling-backtest`, not by `/v6/research/currency-forecast/refresh`.
- The currency-refresh-shaped harness leaves `RESEARCH_JOBS._jobs` at 0 entries and 0 retained result bytes. Its retained-result risk is separate from the repeatable currency-refresh RSS increase.

### Revised leading hypothesis — not yet proven
`v6.currency_intelligence.fetch_currency_inputs` fetches nine cross pairs (EURGBP/EURJPY/EURCHF/EURAUD and USDJPY/USDCHF/USDCAD/GBPUSD/AUDUSD) with up to five concurrent workers, merges archived histories, and constructs pandas/NumPy feature matrices. `fit_currency_derived_forecast` then performs feature/model fitting. This is a much closer match to the currency-refresh execution path than `market_cache`, but no per-stage resident-byte or RSS measurements yet prove it is the source of +85–91 MB.

### Updated accounting
- Render startup RSS: 169.39–170.50 MB.
- Observed older-instance startup-to-peak increase: +333.3 MB.
- Local endpoint-shaped `market_cache` retained DataFrames: 0.915 MiB; this cannot explain the Render +85–91 MB increment.
- Local cache stress retained DataFrames: 4.577 MiB; still far below the observed increment and not representative of the actual refresh route.
- `RESEARCH_JOBS._jobs` retained bytes during currency refresh: 0 MiB because the route does not call the registry.
- Currency-intelligence feature/model temporary allocations: not measured.
- Accounted unique share of the +333.3 MB growth: still below 80%; root cause remains unproven.

### Exact next measurement
Instrument or run a local deterministic harness around `fetch_currency_inputs` and `fit_currency_derived_forecast` separately, recording RSS and retained object bytes after: pair fetch, archive load/merge, reference-context fetch, feature construction, rolling features, and model fit. Capture DataFrame rows × columns × dtypes × `memory_usage(deep=True)`, NumPy array `nbytes`, and RSS after garbage collection. Use the same nine-pair / 1,000-bar workload as the real endpoint. Do not alter cache policy, model inputs, concurrency, training history, or forecast behavior until these measurements account for the repeated +85–91 MB.

### Status
T01 remains IN_PROGRESS. T02–T08 remain BLOCKED. No application fix was applied. No live forecast, validation, or heavy simulation was triggered in this follow-up.


## 2026-12-26 — forecast-path call-graph confirmation and stage profiler
- Confirmed route implementation: `v6/forecast_path_api.py::timestamped_forecast_path`.
- Direct call sequence: `fetch_timeframe` → candle sort/quality/timestamp gates and close extraction → `fit_adaptive` → `simulate_adaptive_paths` → `future_bar_close_times` / `summarise_simulated_paths` → `build_technical_context` → `build_factor_scenarios` → per-bar path dynamics → `simulate_ohlc_excursions` → two `derive_trade_plan` calls (BUY and SELL) → response assembly → `_json_safe` → FastAPI response serialization.
- `forecast-path` does not call `fetch_currency_inputs` or `fit_currency_derived_forecast`; currency-derived fitting is not on this handler's direct call path.
- One adaptive model is fitted and one close-path matrix is simulated. No per-model or per-factor scenario simulation matrix is generated by this route. Factor scenarios are deterministic indicator-conditioned projections from the baseline summary, not independent 5,000-path ensembles.
- Response contains one summary row per forecast bar (48 rows for the identified H1/48 request), not the 5,000 simulated paths. The close-path matrix is reduced by `summarise_simulated_paths`.
- Principal float64 arrays at 5,000 × 48: close paths ≈1.83 MiB; high paths ≈1.83 MiB; low paths ≈1.83 MiB; combined ≈5.49 MiB, excluding temporary arrays, pandas copies, native allocator overhead and serialization.
- Added opt-in `V6_MEM_PROFILE=1` stage RSS/timing records in commit `d9d7e82c2a458b665d5485c9459401af93acf375`, plus post-response +2s/pre-GC and post-`gc.collect()` samples in commit `89ad1079a10c16544fbe39bddcb5cfdabbee0219`. No public diagnostic endpoint was added.
- Existing broad response timings remain; new per-stage logs include adaptive fit, close-path simulation, distribution summary, factor scenarios, OHLC/trade-plan stage and response payload construction.
- No 497.5 MB event stage RSS records or same-run stage timings exist retrospectively. Smaller historical route deltas cannot be compared stage-by-stage because the new instrumentation was not present for those runs.
- Decision: 80% accounting gate NOT MET. Do not apply a memory optimization or close T01. Next step: allow the two instrumentation commits to deploy, run one controlled 5,000 × 48 H1 request when the heavy slot is idle, then use its stage records to identify the dominant allocation and compare any available instrumented repeat.


## 2026-12-26 — T01 cold-import hypothesis check
- CI run `51924016531` passed; Render deploy `dep-dcnnutgikf0c73fnuj40` is live. Service environment key list includes `V6_MEM_PROFILE`.
- Static source trace finds no lazy import of sklearn, statsmodels, numba, arch, or scipy reachable through `fit_adaptive` / `simulate_adaptive_paths` / factor and technical-context stages. No JIT decorator or Numba call is present in the traced simulation code.
- The cold-heavy-import hypothesis is therefore source-falsified for those candidate packages. It is not a runtime module-count proof; no before/after process module counts were captured.
- The live H1/48/5000 request was not executed because the available web retrieval client cannot access the staging API endpoint. No new stage RSS data was collected. Keep T01 IN_PROGRESS; do not create T01b or close it without the measured 80% accounting gate.
- Next action: perform one controlled request through an HTTP-capable client, then collect the instrumented stage logs. No other code change is justified yet.


## T01b — Sustained-load RSS accumulation investigation (P1; BLOCKED_BY_LOCK)
- Reproduce or falsify sustained-load accumulation associated with the historical 497.5 MB peak.
- After T02 closes, run N=10–20 sequential H1/48/5000 forecast-path requests on one fresh instance, recording RSS before and after each request and after collection; no parallel heavy jobs.
- Identify growth rate and retention source if present; implement a bounded fix only if retained accumulation is demonstrated.
- Done when accumulation is reproduced and a bounded fix verified, or no accumulation is observed through N=20 with the complete per-request RSS series logged.
