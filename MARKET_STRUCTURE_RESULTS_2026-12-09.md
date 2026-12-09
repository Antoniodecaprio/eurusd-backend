# EUR/USD market-structure research results — 2026-12-09

## Decision

**Do not promote the full market-structure challenger into the v4.4 live forecast model.** Keep the branch's `market_structure` response as explicitly advisory/descriptive context only. Do not alter production probabilities, macro forecasts, signal gates, entries, stops, or execution logic.

The research workflow completed successfully on commit `e092233bfa8087a6cbfa247aacd1e26c8c524206`. Artifact: `eurusd-market-structure-research`, workflow run `48343940346`.

## Data and method

- Provider: Twelve Data EUR/USD H1 OHLC.
- 5,000 valid candles, 15 May 2026 09:00 UTC through 9 December 2026 16:00 UTC.
- Five expanding, chronological, purged walk-forward folds.
- Evaluation horizons: 1, 3, 6, 12 and 24 H1 bars.
- Pooled out-of-sample observations: 4,146 / 4,145 / 4,142 / 4,137 / 4,127 by horizon.
- Baseline: regularized lagged-return and realized-volatility model.
- Challenger: same baseline plus pressure, liquidity-proximity, sweep/rejection and absorption-like OHLC proxies.
- Paired circular moving-block bootstrap: 1,000 repetitions, horizon-dependent block length.

This is a research benchmark, **not a replay of the live v4.4 production forecaster**. The seven-month sample is not a representative multi-regime history. These OHLC proxies are not observed OTC order-book liquidity, aggressor volume, or confirmed absorption.

## Main results

| Horizon | Baseline balanced accuracy | Challenger balanced accuracy | Challenger Δ Brier | Challenger Δ log loss |
|---:|---:|---:|---:|---:|
| 1h | 50.88% | 52.32% | +0.00095 | +0.00232 |
| 3h | 51.97% | 52.95% | +0.00274 | +0.00638 |
| 6h | 50.01% | 52.40% | +0.00259 | +0.00618 |
| 12h | 51.23% | 52.75% | +0.00388 | +0.01474 |
| 24h | 53.71% | 51.61% | +0.01016 | +0.02536 |

For Brier score and log loss, **lower is better**. The full challenger worsened both metrics at every horizon. At 3h, 6h and 24h, paired 95% bootstrap intervals for the challenger-minus-baseline Brier difference were entirely positive. The 12h log-loss difference interval was also entirely positive. At 24h the challenger also lost balanced accuracy.

## Feature-group findings

- **Pressure:** best screening candidate at 1h. Brier difference was -0.000327 and log-loss difference -0.000612, but both paired 95% intervals crossed zero. Not validated.
- **Liquidity proximity:** deteriorated probability calibration at all horizons. The deterioration was especially clear at 3h, 12h and 24h. Do not use it as a directional probability input.
- **Sweep/rejection:** no repeatable probability-score improvement.
- **Absorption proxy:** no robust general benefit; calibration deterioration appeared at longer horizons.

## Price-path regression check

The separate Ridge endpoint-price model did not beat the zero-return persistence baseline on future-price MAE at any horizon. Example: at 1h, baseline MAE was 4.189 pips versus 4.175 pips for zero-return persistence; the full challenger was 4.226 pips. At 24h, baseline MAE was 21.565 pips versus 21.263 pips for persistence; the full challenger was 22.149 pips.

These are endpoint-price errors, not a complete forecast-curve replay or a tradable backtest. They exclude spread, slippage, financing, and execution effects.

## Next development gate

1. Preserve the current feature layer as descriptive context; no model weighting or signal-gate changes.
2. Extend historical coverage using bounded date-range requests and verify provider coverage, duplicates, gaps, and rate limits before interpreting a longer run.
3. Build a production-replay evaluator that runs the exact v4.4 forecaster at each historical origin, stores its forecast path/probabilities, then compares baseline vs feature-augmented forecasts on identical timestamps.
4. Freeze a chronological sealed holdout before further feature selection; report calibration, Brier/log loss, path MAE/RMSE, interval coverage/width, and paired block-bootstrap intervals.
5. Only consider promotion if the exact production replay shows stable, material out-of-sample gains across multiple market regimes and after realistic spread/slippage sensitivity.

No production deployment or merge is authorized by this report.
