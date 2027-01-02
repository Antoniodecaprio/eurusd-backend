# V6 QUANT / EURUSD — AI STATE INDEX (MASTER TRUTH)
Last updated: 2027-01-02
Daily working budget: 100 credits (user-supplied planning estimate; actual platform metering may differ)
Execution mode: Research-only (`trading_enabled=false`; no MT5 order transmission)

## HARD EXECUTION AND CREDIT RULES
1. Boot from this file, the latest `01_DAILY_LOG.md` entry, the top task in `02_BACKLOG.yaml`, and `06_ACTIVE_TASK.md`.
2. WIP=1. Only the task named in `06_ACTIVE_TASK.md` may be worked. Do not start a second task while it is active, blocked, or awaiting verification.
3. A task is VERIFIED_DONE only when its root cause is established, the fix is committed, every DoD check passes with evidence, adjacent regressions pass, and the lock is advanced.
4. If credits run out mid-task, carry the same task forward. Do not switch tasks.
5. A regression reopens the same task and blocks new work.
6. Never screenshot or open a tab unless the active task changes that tab's UI or API contract. The six-tab screenshot baseline is recorded in `03_UI_REGISTRY.md`; it is user-supplied and not independently re-captured in this session.
7. Do not parse raw book PDFs in chat. Use only verified digests under `ai_ops/knowledge/`; missing digests must be recorded, not invented.
8. Preserve V6 only. Do not modify V4.4 or the EUR/USD Edge Engine.
9. Keep `trading_enabled=false`, automatic model promotion disabled, and all consensus/maturity gates unchanged unless separately authorized.
10. Avoid parallel heavy work on the 512 MiB Render service. Use targeted code reads and bounded tests.

## V6 DEPLOYMENT IDENTITY
- GitHub repository: `Antoniodecaprio/eurusd-backend`
- Backend branch: `v6-development`
- Render service: `EURUSD-V6-staging`
- Render URL: `https://eurusd-v6-staging-keiu.onrender.com`
- Start command: `uvicorn v6_app:app --host 0.0.0.0 --port $PORT`
- Render plan reported by service: Free, one instance, 512 MiB memory.

## SIX-TAB USER-SUPPLIED BASELINE
The following is transcribed from the screenshots/baseline supplied in chat. The supplied baseline date says 2026-12-29, which is later than this file's actual update date (2026-12-26); treat those figures as user-reported snapshot data pending date reconciliation, not as independently verified live values.

- 01 Forecast: random_walk; reference 1.07044; 48H median 1.07062; 50% interval 1.06773–1.07324; 90% interval 1.06279–1.07755; P(above)=51.6%; BUY/SELL=NO TRADE; reduced output mode active.
- 02 Model arena: MSM executed (MAE 0.002555 vs RW 0.002615; reported 2.3% skill; 892.69s); ARIMA frozen vintage unavailable (`arima_no_converged_candidate`); equal-weight pool P(UP)=36.4%, median 1.06502; consensus gate not used; champion provisional (16 vintages, 3 settled; >=30 non-overlapping 72h outcomes required).
- 03 Provider audit: CONNECTING TO V6 while fetching/persisting provider observations.
- 04 Macro context: degraded; FRED 14/14 series failed with HTTPError; BLS CPI is current_api_vintage only; ShowMyTrades coverage unverified; 4/12 calendar events flagged TIME MISMATCH; factor board series unresolved and weights 0.
- 05 Validation: 503 memory-pressure rejection; reported RSS 497.5 MB, estimate 52.6 MB, available budget 0.0 MB, safety margin 64 MB, limit 512 MB.
- 06 AIRE: architecture v0.1.0; 7 models; ARIMA degraded with one consecutive failure; MSM/TAR_SETAR/MACRO_FAIR_VALUE/CURRENCY_DERIVED/BMA/AFC reported healthy; Twelve Data M15/H1/H4/D1 reported READY; auto-promotion governed but disabled.

## INDEPENDENTLY CHECKED DURING 2026-12-26 SESSION
- Render service identity and branch were confirmed: `EURUSD-V6-staging`, `v6-development`.
- Render metrics sampled on 2026-12-26 showed memory around 482–484 MB against 536,870,900 bytes (512 MiB) limit.
- Source inspection found the V6 heavy-work gate reserves a 64 MB safety margin and rejects a reservation when estimated work exceeds available budget. The gate is in `v6/runtime_guard.py`.
- No fix has yet been verified. T01 remains ACTIVE.

## TOP BLOCKERS
1. T01: Render memory pressure blocking Validation.
2. T02: Provider Audit stuck in CONNECTING.
3. T03: ARIMA convergence failure / degraded health.
4. T04: FRED 14-series HTTPError and macro archive/factor mapping.
5. T05: Calendar timestamp mismatches and coverage verification.
6. T06: Mean-reversion stationarity admissibility.
7. T07: Forecast reduced output mode.
8. T08: Behavioral, multispectral and book-digest diagnostic integration.


## 2027-01-02 — Current T02 status
- Edge Engine SETAR PR #20 is merged in its own repository; no Edge Engine code is part of V6.
- V6 T02 backend merges: #68 `caff315e`, #69 `037482a`, #70 `9adf207`, #72 `c82f496d`.
- Latest Render staging H1 request: HTTP 200 in 23.071s (<30s); 168 matched candles; partial provider result, not full four-source agreement.
- Supabase confirms 3,548 Twelve Data observations and 168 BiQuote observations stored and fully linked across 9 chunks; zero missing/invalid chunk links.
- PR #71 implements the stale-retained UI and strict frontend retry semantics; GitHub frontend test/build/forecast/backend and Wrangler dry-run passed. External Cloudflare Workers Build check fails and the build detail page is inaccessible; no Worker deployment has been confirmed.
- WIP=1: T02 remains ACTIVE due to pending Worker deployment and stale-retained UI runtime verification. T03 ARIMA convergence remains BLOCKED_BY_LOCK. Research-only / trading disabled / auto-promotion disabled.
