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
The branch includes `evaluate_market_structure.py`. Run it on a timestamped historical H1 OHLC CSV:

```bash
python evaluate_market_structure.py eurusd_h1.csv --horizon 6 --folds 5 --min-train 300 --output microstructure_ablation.json
```

The baseline is a regularized logistic model using lagged returns and realized volatility. The challenger uses the same baseline plus causal OHLC-derived structure proxies. The evaluator:
- computes each feature from data available at or before its timestamp;
- labels the direction using the future close at the requested horizon;
- uses expanding chronological folds and purges training rows whose forward labels overlap validation;
- fits imputation/scaling/model parameters on each training fold only;
- reports pooled out-of-sample accuracy, balanced accuracy, Brier score and log loss.

This is a screening experiment, not proof of a durable edge. Before promotion, require a separate sealed holdout, confidence intervals for paired score differences, multiple market regimes, realistic spread/slippage sensitivity, and a pre-registered decision threshold. Do not tune on the sealed holdout.

## Reproducible historical data export
Use `fetch_eurusd_research_data.py` to request up to 5,000 EUR/USD H1 candles from Twelve Data, matching the application's existing market-data provider:

```bash
export TWELVE_DATA_KEY="your-key"
python fetch_eurusd_research_data.py --output data/eurusd_h1.csv --outputsize 5000
python evaluate_market_structure.py data/eurusd_h1.csv --horizon 6 --folds 5 --min-train 300 --output microstructure_ablation.json
```

The exporter writes a metadata JSON with the UTC date range, valid row count and time-gap diagnostics. Credentials are read from the environment and are not written to files or printed. Do not commit downloaded market data or metadata if they contain licensed or account-specific data. Check provider plan limits before running. Exported candles are provider OHLC data, not a consolidated OTC FX order book.

## Multi-horizon price-path evaluation
The evaluator accepts a comma-separated horizon set. Example:

```bash
python evaluate_market_structure.py data/eurusd_h1.csv --horizons 1,3,6,12,24 --folds 5 --min-train 300 --output microstructure_ablation.json
```

For each horizon it reports directional classification metrics and a separate ridge-regression return forecast. The regression output is converted back to an implied future EUR/USD price using the current close, and scored with future-price MAE/RMSE in pips against a zero-return persistence baseline. These are horizon-endpoint errors, not a full timestamp-by-timestamp simulated trading path.

The grouped ablations test pressure, liquidity proximity, same-candle sweep/rejection, and absorption-like OHLC proxies independently. Paired moving-block-bootstrap intervals are screening estimates; use a separate sealed holdout and regime-specific replication before promotion.

Important: this is a transparent research benchmark built from lagged returns and volatility, not a replay of the live v4.4 production forecaster. A separate production-model replay adapter is required before claiming that a feature improves v4.4 itself.

## GitHub Actions research run
The manual workflow `.github/workflows/market-structure-research.yml` can be started from Actions after adding `TWELVE_DATA_KEY` as a repository Actions secret. It fetches H1 candles, runs the requested horizons and uploads a 14-day artifact. It does not deploy or alter production forecasts.
