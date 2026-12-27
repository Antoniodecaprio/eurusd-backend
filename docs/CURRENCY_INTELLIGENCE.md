# Currency intelligence and synthetic market data

This document distinguishes two separate V6 components.

## Currency-derived forecasting model

The Currency Intelligence model builds time-aligned currency strength, breadth,
dispersion, macro, and cross-pair features. It is a separately registered
Forecast Arena participant and is not itself a replacement OHLC market-data
provider. Its fit/validation process and forecasting equations are unchanged
by the synthetic market-data adapter described below.

## Synthetic EUR/USD OHLC market-data source

The synthetic quote stream reconstructs EUR/USD bid/ask crosses from three
routes: EUR/GBP multiplied by GBP/USD; EUR/JPY divided by USD/JPY; and EUR/CHF
divided by USD/CHF. It aggregates observed reconstructed midpoint quotes into
OHLC candles. It does not derive OHLC from component close-only bars, and it
does not average the three routes.

Coverage certification is mandatory before a candle can enter the market-data
adapter: verified local receipt times, component freshness and skew, within-
candle event coverage, bounded gaps, stable source signatures, FX-session
validity, and bid/ask spread limits. Historical REST seeds without verified
local receipt time remain archived diagnostics and are not forecast-eligible.
The direct BiQuote EUR/USD tick route is reference-only and is excluded from
the synthetic fallback.

The capture and archive support M15, H1, H4, and D1. H4 synthetic candles are
eligible only as a fallback when primary H1-derived H4 history is unavailable
or fails its existing readiness gate. D1 synthetic candles use UTC calendar
days and are considered only when direct D1 history is unavailable or unready.
Their UTC daily boundary is not verified to match each broker's New York-close
D1 bar. The quality gate allows the expected non-trading tail after the FX
session close but continues to enforce observed intraday coverage and spread
limits.

The main market-data adapter consumes only one selected eligible route,
selected by the latest completed candle and then history depth. It does not
blend routes, add a predictive model, or change forecast equations, model
weights, calibration, or decision thresholds. All three routes originate from
the same BiQuote upstream family; route diversity is not provider independence.
The stream is research-only and does not provide centralized traded volume or
broker execution prices.
