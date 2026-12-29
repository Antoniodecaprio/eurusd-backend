# V6 Chart Intelligence API Contract

## Endpoint
`GET /v6/chart-intelligence?timeframe=H1&limit=300`

Supported timeframes are M15, H1, H4 and D1. Limit is 30–500 completed candles. The endpoint uses the existing V6 market-data adapter and preserves its selected-source, provider-family, cache, quality and session metadata.

## Contract sections
- `market.candles[]`: completed OHLC bars with UTC timestamp and explicit completion flags.
- `market.reference_price`: latest completed research-feed close; never an executable Bid/Ask.
- `provenance`: selected source, provider family, source role, arbitration evidence, freshness/cache metadata, quality and broker-alignment status.
- `studies`: existing causal V6 chart-analysis output: EMA20/50/200, RSI14, MACD, ADX/DI, ATR14, Bollinger Bands, confirmed swing levels and data-quality counts.
- `overlays.fibonacci`: retracement and extension levels from the latest two confirmed opposing fractal pivots. Each pivot includes its confirmation time; a pivot is not available until two right-hand bars have closed.
- `overlays.support_resistance`: nearest confirmed swing references from the existing chart-analysis module.
- `overlays.atr_trade_references`: existing 1.0 ATR stop / 1.5 ATR target research reference. It is not an execution order and excludes actual broker costs.
- `capabilities`: separates server-calculated studies, client-side manual drawing objects, and unavailable data-dependent features.
- `linked_analytics`: points to the existing forecast-path, validation, backtest and market-quality endpoints.

## Currency-derived factor read path

`GET /v6/currency-forecast/latest?timeframe=H1&horizon_bars=72` reads the last persisted currency-derived forecast from the existing V6 currency forecast store. It never triggers model fitting on the request path. The response preserves the stored forecast object, issue time, source candle-close time and validation summary. If storage is not configured, the row is missing, or the stored payload is malformed, the endpoint returns an explicit unavailable status; it does not fabricate a factor value.

The current background scheduler refreshes H1 / 72-bar currency intelligence. Other timeframe/horizon combinations are only available if a matching row has actually been persisted. The chart API links to the scheduled H1 / 72 product but does not claim that every chart timeframe has a matching currency-factor forecast.

## Forecast and factor separation
The endpoint deliberately does not refit a forecast or recreate the path simulator. The authoritative distribution, quantile bands, scenario paths, barrier outcomes and trade-plan candidate remain in `/v6/forecast-path` and its validation endpoints. The frontend should request these resources independently and align them using timeframe and forecast-origin timestamps.

Currency-derived intelligence remains a separate model/data product. Do not infer currency-factor values from the chart indicators or treat the technical indicators as independent predictive votes. Add its actual output only through the existing currency-intelligence contract once that response schema and freshness are confirmed.

## Interpretation and safety
- Research-feed candles are not broker executable prices.
- Spot FX has no consolidated exchange volume/order book. Do not fabricate volume profile, footprint, delta or depth from OHLC.
- Fibonacci and swing levels are descriptive objects, not standalone signals.
- Technical studies are descriptive and are not calibrated probabilities.
- `trading_enabled` and `execution_enabled` remain false.
- If market quality is not ready, the payload says `market.status=not_ready`; the frontend must display that state rather than presenting the data as live/validated.

## Frontend integration requirements
1. Treat `schema_version` as the contract version.
2. Keep candle timestamps in UTC and use exact timestamps when aligning forecast paths.
3. Display source, freshness, session status and broker-alignment caveat.
4. Keep forecast probability/calibration panels separate from technical indicator values.
5. Render unavailable overlays as unavailable; do not draw guessed levels.
6. Manual drawing objects are frontend interactions and should not be persisted as backend market facts unless a separate user-drawing storage contract is implemented.
