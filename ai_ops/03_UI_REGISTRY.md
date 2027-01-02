# UI Registry — Six-Tab User-Supplied Baseline

The user supplied screenshots and a structured transcription for all six tabs. They are not to be re-opened unless the active task changes the relevant UI or API contract. The baseline date in the supplied transcription is 2026-12-29, which is future-dated relative to this registry's 2026-12-26 commit date.

| Tab | Route/key | Supplied baseline | Screenshot only if |
|---|---|---|---|
| 01 Forecast | forecast | V6 live data; random_walk; reduced output; NO TRADE | Forecast distribution, trade-plan, factor chart or payload changes |
| 02 Model arena | model-arena | MSM executed; ARIMA unavailable; equal-weight P(UP)=36.4%; champion provisional | Arena metrics or model states change |
| 03 Provider audit | provider-audit | User-supplied screenshot proves terminal `LIVE PARTIAL PROVIDER DATA` (no CONNECTING). Latest live backend H1 request: HTTP 200 in 23.071s; 168 exact matched candles; Twelve Data + BiQuote available; Yahoo HTTP 429; Dukascopy 10s timeout. Supabase confirms 3,548 Twelve Data + 168 BiQuote observations fully linked with zero missing chunks. | Terminal-state and backend persistence checks PASS. Draft PR #71 adds separate complete/partial/unavailable/stale-cache/stale-retained labels and bounded retry/timeout behavior; frontend tests/build and Wrangler dry-run pass. External `Workers Builds: eurusd-v6` check fails; no live Worker deploy or stale-retained screenshot yet. |
| 04 Macro context | macro | DEGRADED; FRED 14 failed; BLS current vintage; 4/12 calendar mismatches | T04/T05 changes macro UI/API state |
| 05 Validation | validation | 503 memory-pressure rejection; reported RSS 497.5 MB / 512 MB | T01 changes Validation UI/API contract |
| 06 AIRE | aire | v0.1.0; 7 models; ARIMA degraded; Twelve Data M15/H1/H4/D1 READY | T03 changes AIRE health/registry contract |
