# V6 Model & Infrastructure Diagnostics

## User-supplied baseline (date requires reconciliation)
- Render memory limit: 512 MiB; safety margin 64 MB; reported failure RSS 497.5 MB plus estimated 52.6 MB.
- ARIMA: degraded, one consecutive failure; `ValueError:arima_no_converged_candidate`.
- Mean reversion: inadmissible; `fitted_phi_outside_stationary_mean_reversion_range`.
- Macro: FRED 14/14 HTTPError; BLS CPI current_api_vintage only; ShowMyTrades coverage unverified; 4/12 TIME MISMATCH.
- Provider Audit: stuck at fetch/persist.
- Champion: provisional (16 vintages, 3 settled; 30 non-overlapping 72h outcomes required).
- AIRE: 7 registered models; automatic promotion disabled; trading disabled.

## Independently checked 2026-12-26
- Render memory samples: approximately 482–484 MB; configured memory limit 536,870,900 bytes (512 MiB).
- Runtime guard: 64 MB safety margin; single heavy-work slot; memory-based admission control.
- Source file: `v6/runtime_guard.py`; validation route reservation is based on query-size estimates.
- `v6/forecast_api.py` imports NumPy and pandas at module load. This is a plausible contributor to startup RSS but has not been isolated or measured as the root cause.
- No source fix or deployment has been made in this session.

- T01 profiling follow-up (2026-12-26): Render process startup measured 169.39–170.50 MB RSS after the env-gated profiler deployed; module-import and startup records confirm `V6_MEM_PROFILE=1` is active. The process reached 497.5 MB after a long forecast-path run.
- Repeatable currency-refresh workload increments of +85.1 MB (22 Dec) and +91.5 MB (26 Dec) remain the strongest workload-level signal, but local reproduction disproves the specific `market_cache` multi-pair/unbounded-minimum-key explanation for this endpoint: `/v6/research/currency-forecast/refresh` accepts only M15/H1/H4/D1 and always calls `fetch_timeframe(tf, minimum_candles=900, fresh=True)`; the cache adapter is hard-wired to EURUSD=X and the fresh call evicts that exact timeframe key before fetching. Twenty endpoint-shaped refreshes produced four retained keys, 0.915 MiB of retained DataFrame bytes and +0.004 MiB RSS in the local synthetic harness. A separate 20-call stress with five distinct minimum-candle values across four timeframes produced 20 keys, 4.577 MiB retained DataFrames and +0.805 MiB RSS. Neither approaches +85–91 MB.
- `ResearchJobRegistry` is not called by the currency refresh endpoint; its call site is the separate `/v6/research/msm-rolling-backtest` route. Currency-refresh-shaped simulation therefore leaves `RESEARCH_JOBS._jobs` at 0 entries / 0 retained result bytes. Its retention remains a separate MSM endpoint concern, not an explanation for the currency-refresh RSS delta.
- Stronger next suspect is temporary/retained work inside `v6.currency_intelligence.fit_currency_derived_forecast` and its cross-pair feature construction: nine EUR/USD-related crosses are fetched with up to five concurrent workers, histories are merged with archived observations, and multiple pandas/NumPy feature matrices are built. This is a source-based lead only; profile the stages and resident arrays before changing anything.
- Do not apply cache eviction/key normalization based on the currency-refresh signal: the endpoint-shaped local evidence does not support it as the cause of the observed +85–91 MB.


## 2026-12-26 — forecast-path source trace (T01)
- Route: `v6/forecast_path_api.py::timestamped_forecast_path`.
- Direct pipeline: fetch and quality gates → adaptive model fit → one close-path simulation → empirical quantile summary → technical context → deterministic factor scenario projection → path dynamics → OHLC excursion simulation → BUY/SELL first-touch trade plans → JSON-safe payload.
- No call to the nine-pair currency-derived fitting pipeline is present in this route.
- No independent simulation ensemble per model or factor scenario is present. The 5,000 × 48 output matrix is a single close-path array. The response contains summary rows only (48 for H1/48), not raw simulations.
- Three main float64 matrices (close/high/low) are each approximately 1.83 MiB for 5,000 × 48, approximately 5.49 MiB combined. This is a lower-bound array accounting, not a full process memory profile.
- Instrumentation commits: `d9d7e82c2a458b665d5485c9459401af93acf375` adds gated per-stage RSS and elapsed-time records; `89ad1079a10c16544fbe39bddcb5cfdabbee0219` adds post-response +2s/pre-GC and post-`gc.collect()` RSS samples.
- Current conclusion: neither full-matrix response serialization nor multi-scenario matrix retention nor currency-derived fitting explains the observed 83.3 MB based on source. Root cause and 191.9s runtime breakdown remain unmeasured. Do not patch based on array-size arithmetic alone.


## 2026-12-26 — T01 cold-import hypothesis
- Static trace of the forecast-path call chain found no lazy imports or runtime use of sklearn, statsmodels, numba, arch, or scipy; no JIT call/decorator appears in the adaptive path simulation. The specific 40–80 MB lazy-import hypothesis is not supported by source.
- Render deploy is live and `V6_MEM_PROFILE` is configured. CI passed.
- Runtime module-count deltas and stage RSS remain unmeasured because this session could not issue a live API request. No RSS conclusion should be inferred from source inspection.
- Next decisive measurement remains one H1/48/5000 request followed by stage and post-GC log retrieval.


## 2026-12-26 — T01 BOUNDED_PARTIAL_FIX / T01b follow-up
- Historical 497.5 MB event remains unexplained. No memory fix was applied; do not describe non-reproduction as remediation.
- Historical run: instance `srv-dcj9crrncjis73frkjg0-w4pqz`, RSS 414.2 → 497.5 MB (+83.3 MB), 191.908s.
- Two later H1/48/5000 requests: 179.1 → 196.9 MB (+17.8 MB), 0.894s; and 170.7 → 188.3 MB (+17.7 MB), 0.775s. These later runs did not reproduce the peak but are not controlled before/after measurements.
- The older instance's multi-day workload history is relevant context, not a confirmed causal contributor. Sustained-load accumulation remains a hypothesis.
- T01 closure classification: BOUNDED_PARTIAL_FIX only to separate the completed bounded profiling/reproduction check from the unresolved historical cause. The 80% accounting gate was not met. T01b (P1) is the required follow-up: 10–20 sequential H1/48/5000 requests on one fresh instance with per-request RSS and post-GC measurements; identify retention or falsify growth through N=20.

## 2026-12-26 — T02 scope and known implementation defects
- Existing commit b3683eff is preserved as partial pre-work, not verified.
- Twelve Data uses requests timeout (connect=4s, read=12s); Yahoo history uses timeout=12s. Fetches are sequential, giving an approximate provider wait budget of 28s before processing overhead.
- Frontend request timeout is 30s and one client retry is enabled with 1.5s pause. The aggregate wait can approach 61.5s; this is unsafe and must be corrected. Preferred fix: run independent provider fetches concurrently, then verify measured worst-case backend duration plus processing margin remains below the 30s client timeout. Retry must apply only to true transport failures, not backend slow/timeout responses.
- The existing added Yahoo test is below `unittest.main()`, so it is not discovered in normal test execution; it also checks the timeout argument rather than elapsed-time behavior. Move it into the test class and add behavioral timeout and HTTPError partial-preservation tests.
- Frontend state uses `stale_partial` and `refresh_error`, but rendered stale labeling has not been verified. One post-deploy screenshot is required showing a terminal state and a visible stale label if stale data is retained.
- T02 remains IN_PROGRESS; no live deployment or Provider Audit UI verification is claimed.


## 2026-12-26 — T02 implementation update (not yet verified)
- Provider fetches are now concurrent: Twelve Data connect/read timeout 4s/12s, Yahoo timeout 12s; expected provider-fetch ceiling is max(16s,12s) ≈16s rather than sequential 28s.
- Provider snapshot persistence is bounded separately: IntelligenceStore request timeout set to 3s for this endpoint; up to three PostgREST writes per provider snapshot; both provider snapshots persisted concurrently. Approximate persistence ceiling 9s, nominal total ≈25s plus processing/serialization, intended to fit the 30s frontend cap. Live endpoint timing must confirm this assumption.
- Frontend 30s abort remains; one retry only for a transport failure (status 0) arriving within 2s, with 0.5s delay. No retry for aborts or backend HTTP responses. Thus the retry cannot follow a slow backend timeout; worst-case request budget after an immediate first transport failure is approximately 32.5s including pause and second full timeout.
- Tests moved above `unittest.main()`; behavioral tests simulate a delayed Yahoo timeout and HTTPError, assert Twelve Data observations survive, Yahoo has explicit timeout/unavailable state, retrieval_state is partial, and delayed parallel calls complete within a test budget. Final CI is queued, not yet passed.
- UI now preserves backend retrieval_state rather than overwriting partial as complete; stale cached evidence renders a prominent stale/not-fresh warning. Fresh single-provider data is explicitly labelled LIVE PARTIAL. Typecheck clean; screenshot and live visual verification remain outstanding.
- Commits: `13b20539`, `fb4d70e`, `3fe23db`, `dedbce69`; original `b3683eff` preserved as partial pre-work. T02 remains IN_PROGRESS pending final deployment, CI, endpoint, screenshot and regression evidence.


## T02 follow-through — 2026-12-26
- Source audit confirms concurrent independent provider retrieval. Timeout exceptions are classified separately from other provider failures; successful provider observations remain in the response. Matching requires exact completed candle-open timestamps. If Yahoo returns no observations, `INSUFFICIENT_PROVIDER_DATA` and zero matches are the correct outcome; no price gap or consensus should be fabricated.
- The user-supplied terminal screenshot verifies Twelve Data 200 observations available and Yahoo unavailable with zero observations. This verifies partial-result presentation, not Yahoo timeout cause, successful cross-provider comparison, or live endpoint duration.
- Render logs did not provide the screenshot request's elapsed time or provider-specific failure exception. New structured endpoint completion log added in `15d50b70` to expose total/fetch/persistence milliseconds and each provider's status/count/error. This is operational observability, not a public debug endpoint.
- Backend CI run 878 passed for `dedbce69`; latest observability commit CI and Render deploy remain pending. Stale-state code path exists but still needs runtime verification after a failed refresh. T02 stays IN_PROGRESS.


## 2027-01-02 — T02 Provider Audit operational measurements (not model-skill evidence)
- Backend merges PR #68 `caff315e`, #69 `037482a`, #70 `9adf207`, #72 `c82f496d`; code remains provider retrieval, diagnostics and snapshot persistence only. No model weights, forecasts, training or scoring altered.
- Live H1 response on Render staging: HTTP 200 in 23.071s; 168 matched candles; retrieval_state `partial`. Providers: Twelve Data available; BiQuote available; Yahoo HTTP 429 rate-limited; Dukascopy 10s timeout. Do not treat this as complete provider coverage.
- Stage timings: provider fetch 15,882ms; comparison 5,808ms; persistence 6,799ms; snapshot build about 102ms. Previous snapshot-build cost about 7.70s; previous comparison about 8.40s, so optimization materially reduced latency.
- Supabase V6 DB manifests and chunk links verified read-only: Twelve Data 3,548 observations / 8 chunks / 8 links; BiQuote 168 observations / 1 chunk / 1 link. Total 3,716 observations fully linked, zero missing/invalid chunks.
- Latency acceptance is currently met on one live H1 request (<30s); repeated worst-case reliability is not claimed from one sample. Persistence is verified on this request.
- PR #71 contains frontend terminal-state changes, but Worker integration check failed. No deployed stale-retained screenshot or UI runtime verification exists. Keep the model task lock on T02 until that acceptance is closed.
