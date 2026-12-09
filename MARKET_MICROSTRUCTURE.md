# Market microstructure context — v4.4 experimental

## Purpose
This branch adds a separate, advisory market-structure layer to the existing EUR/USD v4.4 short-term forecast response. It enriches interpretation without changing the production probability, BUY/SELL/HOLD rules, macro forecast, or execution logic.

## What is measured
- Repeated, confirmed OHLC swing pivots clustered into nearby structural liquidity proxies.
- Completed-candle breaches of prior 20-bar extremes followed by a close back inside the prior range.
- Close-location and candle-body pressure proxy.
- A range-expansion/small-body absorption-like proxy.
- Optional provider volume ratio only when a volume field exists; volume semantics are explicitly unverified.

## What is not measured
The module does not observe a consolidated EUR/USD order book, resting limit orders, aggressor-side executed volume, cancellations, queue position, or actual absorption. Spot FX is fragmented. A price-level cluster is not an observed liquidity pool, and an OHLC sweep is not proof that stop orders were triggered.

## Accuracy-first rollout
1. Keep the new layer out of the live model feature vector and signal gates initially.
2. Collect time-aligned feature snapshots and future outcomes using only completed candles.
3. Evaluate candidate features in purged chronological walk-forward folds against the existing baseline, with the target horizon's full label-maturity embargo.
4. Compare Brier/log loss, calibration, directional skill, MAE/RMSE where relevant, and interval coverage/width for any path model.
5. Run feature ablations and a sealed final holdout. Require positive paired out-of-sample skill with uncertainty bounds before considering model integration.
6. If features fail to improve skill, retain them as descriptive chart context only or remove them.

## Data limitations
Twelve Data and Yahoo EUR/USD candles are price data; their volume field, when present, must not be described as centralized FX traded volume. BiQuote remains indicative-only and is not an independent historical source. No provider's candle history is assumed to reveal the full OTC FX order book.

## API
The /short_term_forecast response adds a nested market_structure object. Existing fields and signal semantics remain unchanged. If market-structure calculation fails or candle history is insufficient, the object reports an unavailable status rather than fabricating values.

## Walk-forward ablation evaluator
The branch includes `evaluate_market_structure.py`. Run it on timestamped historical H1 OHLC data:

```bash
python evaluate_market_structure.py eurusd_h1.csv --horizons 1,3,6,12,24 --folds 5 --min-train 300 --output microstructure_ablation.json
```

The baseline is a regularized logistic model using lagged returns and realized volatility. The challenger uses the same baseline plus causal OHLC-derived structure proxies. Features use only information available at or before their timestamp; expanding chronological folds purge training labels overlapping validation, and preprocessing is fit on each training fold only.

This is a screening experiment, not proof of a durable edge. Before promotion, require a separate sealed holdout, paired uncertainty bounds, multiple market regimes, realistic spread/slippage sensitivity, and a pre-registered decision threshold.

## Multi-year historical data export
The exporter supports up to 5,000 candles per provider call and bounded date-range chunks for longer histories. The default chunk is 200 calendar days to remain below the provider's maximum bar count even if every hour were present.

```bash
export TWELVE_DATA_KEY="your-key"
python fetch_eurusd_research_data.py --output data/eurusd_h1.csv --years 2
# Or specify an exact UTC date range:
python fetch_eurusd_research_data.py --output data/eurusd_h1.csv --start-date 2023-01-01 --end-date 2026-01-01
```

The exporter records UTC coverage, valid rows, chunk count, and time-gap diagnostics in a metadata JSON. Credentials are read from the environment and never written to disk or printed. Provider OHLC is not a consolidated OTC FX order book or centralized traded volume.

## Price-path metric interpretation
The evaluator's Ridge regression estimates a horizon-endpoint future price from predicted log return. These endpoint MAE/RMSE metrics are not a full timestamp-by-timestamp forecast-curve replay or a tradable backtest. They exclude spread, slippage, financing, and execution effects.

## Research results — 9 December 2026
See `MARKET_STRUCTURE_RESULTS_2026-12-09.md`. The first 5,000-candle experiment did not justify promotion of the full challenger. The full challenger worsened Brier score and log loss at all tested horizons; pressure was only a tentative 1-hour candidate with paired intervals crossing zero. Keep features descriptive until a longer-history, exact-v4.4 replay and sealed holdout establish incremental skill.

## GitHub Actions research workflow
The branch workflow runs automatically after relevant branch pushes and can also be manually dispatched. It uses the existing `TWELVE_DATA_KEY` Actions secret, retrieves two years of H1 history by default, evaluates horizons 1, 3, 6, and 12, and 24 hours, and uploads the result artifact for 14 days. It does not deploy or alter production forecasts.
