# EUR/USD H1 historical gap register — 2022 to 2024

## Purpose and handling

This is a **data-quality analysis register only**. The underlying EUR/USD candles are not changed. No candle is inserted, removed, interpolated, or synthetically generated. Each detected timestamp interval is retained for traceability.

## Source and reproducibility

- Provider: Twelve Data, EUR/USD H1.
- Re-fetch window requested: 2022-01-01 through 2024-12-31 23:00 UTC.
- Retrieved observations: 18,596.
- First / last retrieved timestamps: 2022-01-02 20:00 UTC / 2024-12-31 12:00 UTC.
- Re-fetch run: [47111458736](https://github.com/Antoniodecaprio/eurusd-backend/actions/runs/47111458736).
- The original and re-fetched 2022–2024 slices matched exactly: 18,596/18,596 timestamps and every OHLC value; no original-only or fresh-only timestamps.
- Re-fetch SHA-256: `9f31e87790885007741a6eba03144e7f85aea5a104ef23a79166c3516c4060c0`.

An exact match proves that the same provider history was reproducibly returned. It does **not** prove that the provider history is complete or that every interval is a valid market closure.

## Classification summary

| Classification | Intervals | Interpretation |
|---|---:|---|
| Regular weekend closure candidate | 154 | 45–55 hour intervals resuming Sunday; strong recurring pattern, not a formal exchange calendar certification |
| Extended weekend/holiday closure candidate | 2 | 70 and 71 hour Friday-to-Monday intervals around Christmas/New Year |
| Christmas-period closure candidate | 1 | 34 hour interval on Dec 24–25, 2024; needs separate interpretation |
| Sunday reopening timing variation | 4 | 2-hour gaps during Sunday reopen; not treated as weekday missing candles |
| Holiday/provider-session ambiguity | 1 | Jul 4, 2022; no definitive cause |
| Holiday-adjacent/provider ambiguity | 1 | Nov 25, 2022; no definitive cause |
| Unresolved weekday provider/session gap | 4 | Nov 16–17, 2022; Feb 22–23, 2023; Dec 4–5, 2024 |
| Weekday gap with incident overlap, unconfirmed | 1 | Jul 19, 2023; status-page date/time overlap is not proof of causation |

**Totals:** 168 intervals: 11 short intervals (up to 24 hours) and 157 long intervals (over 24 hours).

## Priority observations

1. **Feb 22–23, 2023: 15 hours.** This is the largest unresolved short interval. A separately reported Twelve Data incident on Feb 23 occurred outside this gap and does not explain it on current evidence.
2. **Nov 16–17, 2022: 2 and 5 hours.** Both are weekday intervals. Leave unresolved; do not infer a regular closure.
3. **Jul 19, 2023: 4 hours.** A provider incident was reported on the same date, but the reported duration was much shorter than this missing interval. Do not attribute the entire gap to that event.
4. **Jul 4 and Nov 25, 2022.** US holiday context is relevant, but FX is OTC and holiday dates alone do not establish a complete closure.

The individual 11 short-interval records, UTC/New York times, classifications, confidence labels, and notes are in `eurusd_h1_short_gap_register_2022_2024.csv`.

## Limitations

- The long-closure categories use recurring timestamp patterns, not an authoritative global FX holiday/session calendar.
- Sunday reopen times vary in the sampled Twelve Data series.
- No fully independent feed has authenticated the specific gaps. BiQuote is not treated as an independent check because its historical data may overlap with Yahoo-derived data.
- The conservative audit is a screening rule, not proof of provider completeness.
- This register is not a reason to discard data or to repair the price history. The records should remain visible to later validation and model diagnostics.
