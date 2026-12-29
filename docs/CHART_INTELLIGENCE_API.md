# V6 Chart Intelligence API Contract

## Endpoint
`GET /v6/chart-intelligence?timeframe=H1&limit=300`

Supported timeframes are M15, H1, H4 and D1. Limit is 30–500 completed candles. The endpoint uses the existing V6 market-data adapter and preserves its selected-source, provider-family, cache, quality and session metadata.

## Contract sections
- `market.candles[]`: completed OHLC bars with UTC timestamp and explicit completion flags.
- `market.reference_price`: latest completed research-feed close; never an executable Bid/Ask.
- `provenance`: selected source, provider family, source role, arbitration evidence, freshness/cache metadata, quality and broker-alignment status.
- `studies`: existing causal V6 chart-analysis output: EMA20/50/200, RSI14, MACD, ADX/DI, ATR14, Bollinger Bands, confirmed swing levels and data-quality counts. The bounded `indicator_series[]` includes plot-ready EMA/Bollinger, RSI, MACD line/signal/histogram, ADX/DI and ATR values for chart overlays and oscillator panes.
- `overlays.fibonacci`: retracement and extension levels from the latest two confirmed opposing fractal pivots. Each pivot includes its confirmation time; a pivot is not available until two right-hand bars have closed.
- `overlays.support_resistance`: nearest confirmed swing references from the existing chart-analysis module.
- `overlays.atr_trade_references`: existing 1.0 ATR stop / 1.5 ATR target research reference. It is not an execution order and excludes actual broker costs.
- `capabilities`: separates server-calculated studies, client-side manual drawing objects, and unavailable data-dependent features.
- `linked_analytics`: points to the existing forecast-path, adaptive accuracy, outcome validation, path backtest, currency-intelligence, synthetic-FX and market-quality endpoints.

## Currency-derived factor read path

The chart contract links to the existing `GET /v6/research/currency-forecast?timeframe=H1&horizon_bars=72` endpoint. That endpoint reads the persisted currency-derived forecast, reports its issue time, candle-close time, age/stale state and validation summary, and does not fit models on the request path. It returns an explicit warming/unavailable state when no persisted result exists.

The current background scheduler refreshes H1 / 72-bar currency intelligence. Other timeframe/horizon combinations are only available if a matching row has actually been persisted. The chart API links to the existing currency-intelligence contract rather than introducing a second cache reader or a competing schema. Synthetic GBP, JPY and CHF route candles/comparisons remain in the existing protected `/v6/synthetic-fx/*` endpoints; those routes preserve their route formulas, provenance, eligibility and validation diagnostics. The chart API links to them rather than embedding raw cross-provider observations.

## Forecast and factor separation
The endpoint deliberately does not refit a forecast or recreate the path simulator. The authoritative distribution, quantile bands, scenario paths, barrier outcomes and trade-plan candidate remain in `/v6/forecast-path` and its validation endpoints. The frontend should request these resources independently and align them using timeframe and forecast-origin timestamps.

Currency-derived intelligence remains a separate model/data product. Do not infer currency-factor values from the chart indicators or treat the technical indicators as independent predictive votes. Add its actual output only through the existing currency-intelligence contract once that response schema and freshness are confirmed.

## Interpretation and safety
- Research-feed candles are not broker executable prices.
- Spot FX has no consolidated exchange volume/order book. Do not fabricate volume profile, footprint, delta or depth from OHLC.
- Fibonacci and swing levels are descriptive objects, not standalone signals.
- Technical studies are descriptive and are not calibrated probabilities.
- `trading_enabled` and `execution_enabled` remain false.
- Market state is explicit: `ready`, `market_closed`, `stale` or `not_ready`. The frontend must preserve the returned state rather than presenting every non-empty candle array as live/validated.

## Frontend integration requirements
1. Treat `schema_version` as the contract version.
2. Keep candle timestamps in UTC and use exact timestamps when aligning forecast paths.
3. Display source, freshness, session status and broker-alignment caveat.
4. Keep forecast probability/calibration panels separate from technical indicator values.
5. Render unavailable overlays as unavailable; do not draw guessed levels.
6. Manual drawing objects are frontend interactions and should not be persisted as backend market facts unless a separate user-drawing storage contract is implemented.


## Current V6 frontend integration audit (29 December 2026)

The existing Floot V6 project currently routes `forecast-path` to `/v6/forecast-path` and `currency-forecast` to `/v6/research/currency-forecast`. It also has proxy views for market snapshot/quality, provider evidence, synthetic FX and the existing research panels. The current forecast page builds its projected chart from `forecast.forecast_path` and scenario paths; it does not yet request `/v6/chart-candles`, `/v6/chart-analysis` or the new `/v6/chart-intelligence` endpoint.

The future frontend adapter should add a `chart-intelligence` view to the Zod view enum and proxy switch, forwarding `timeframe` and `limit` (30–500). It should continue to use the existing `currency-forecast` view for currency-derived factors and the existing `forecast-path` view for simulated forecast paths and trade plans. Do not introduce a second client-side implementation of those calculations.

The new chart screen will therefore compose three independent responses:
1. `chart-intelligence`: historical candles, studies, Fibonacci/swing overlays and market provenance.
2. `forecast-path`: future quantile paths, scenario factors, decision diagnostics and trade-plan candidates.
3. `currency-forecast`: persisted currency-strength/model output and its freshness/validation metadata.

Align them by instrument, timeframe and explicit source candle-close/forecast-origin timestamps. A response being available does not imply that another response is available or aligned.
