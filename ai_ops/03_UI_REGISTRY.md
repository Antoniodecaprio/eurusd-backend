# UI Registry — Six-Tab User-Supplied Baseline

The user supplied screenshots and a structured transcription for all six tabs. They are not to be re-opened unless the active task changes the relevant UI or API contract. The baseline date in the supplied transcription is 2026-12-29, which is future-dated relative to this registry's 2026-12-26 commit date.

| Tab | Route/key | Supplied baseline | Screenshot only if |
|---|---|---|---|
| 01 Forecast | forecast | V6 live data; random_walk; reduced output; NO TRADE | Forecast distribution, trade-plan, factor chart or payload changes |
| 02 Model arena | model-arena | MSM executed; ARIMA unavailable; equal-weight P(UP)=36.4%; champion provisional | Arena metrics or model states change |
| 03 Provider audit | provider-audit | Baseline was CONNECTING. T02 implementation now has concurrent bounded provider fetch/persistence, explicit partial/timeout states, and visible stale labeling; final deployment and screenshot verification pending. | One required screenshot after T02 deployment showing COMPLETE, LIVE PARTIAL, TIMEOUT/DEGRADED or visibly labelled STALE_PARTIAL; never CONNECTING |
| 04 Macro context | macro | DEGRADED; FRED 14 failed; BLS current vintage; 4/12 calendar mismatches | T04/T05 changes macro UI/API state |
| 05 Validation | validation | 503 memory-pressure rejection; reported RSS 497.5 MB / 512 MB | T01 changes Validation UI/API contract |
| 06 AIRE | aire | v0.1.0; 7 models; ARIMA degraded; Twelve Data M15/H1/H4/D1 READY | T03 changes AIRE health/registry contract |
