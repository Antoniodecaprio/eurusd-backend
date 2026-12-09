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
