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
