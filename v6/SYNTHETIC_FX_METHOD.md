# V6 Synthetic FX reconstruction — method and validation contract

## Scope

This component reconstructs a cross currency from timestamped bid/ask quotes. It does not fetch provider data, infer ticks from OHLC bars, claim exchange-wide truth, or feed the forecast model automatically. The initial implementation is a deterministic mathematical core.

## Cross-rate arithmetic

For a conversion leg quoted directly as A/B, conversion A -> B uses bid and ask as supplied. For a reverse conversion B -> A, executable sides reverse:

- bid(B -> A) = 1 / ask(A/B)
- ask(B -> A) = 1 / bid(A/B)

For a route C0 -> C1 -> ... -> Cn, multiply the oriented bid rates to obtain the route bid and multiply the oriented ask rates to obtain the route ask. This produces the executable cross bid/ask bounds under the supplied component quotes. Midpoint is calculated only after cross bid and ask are constructed.

Initial routes:
- EUR -> GBP -> USD
- EUR -> JPY -> USD
- EUR -> CHF -> USD

## Event-time and causality contract

- All timestamps are timezone-aware UTC.
- A component quote later than the requested as-of time is never eligible.
- Each component must satisfy a maximum age.
- The difference between the newest and oldest selected component timestamps must satisfy a maximum synchronization skew.
- The synthetic quote timestamp is the oldest component timestamp, not the request time or newest leg timestamp.
- Missing, stale, or excessively asynchronous legs cause route rejection; there is no silent forward fill or interpolation.
- Source identity and component timestamps are retained in the synthetic observation.

This is deliberately conservative. A provider adapter must establish the semantics and quality of its timestamps before these controls can be calibrated.

## Candle construction

Synthetic OHLC is aggregated from a sequence of synchronized synthetic quotes. It is not calculated by multiplying component OHLC highs or lows, because those extrema may occur at different instants.

The aggregator retains midpoint OHLC plus separate bid OHLC, ask OHLC and spread observations. A minimum quote count is only a basic eligibility condition. The first implementation labels candles as not yet session-certified; it does not claim complete time coverage from a count threshold.

## Validation and deployment boundary

The current module is not connected to a live pair-feed adapter or the V6 forecast path. It must not be described as a live synthetic EUR/USD feed until:
1. Pair-level quote sources, symbol conventions and timestamp semantics are verified.
2. Source and route provenance are persisted.
3. Session coverage, gaps, duplicate events and outliers are measured.
4. A chronological reconstruction comparison is completed against direct EUR/USD observations.
5. Forecast impact is evaluated using rolling-origin out-of-sample tests, with purging/embargo where labels overlap.

## Research basis

- Ruey S. Tsay, *Analysis of Financial Time Series*, 3rd ed., Chapter 5, §5.1 “Nonsynchronous Trading” (printed pages 207–209): asynchronous observations can distort measured relationships. This motivates strict quote-time synchronization and prohibits mixing component OHLC extrema.
- Rob J. Hyndman and George Athanasopoulos, *Forecasting: Principles and Practice*, §5.10 “Forecasting evaluation” / rolling-origin evaluation: forecast evaluation must preserve time order and use only information available at each origin.
- Marcos López de Prado, *Advances in Financial Machine Learning*, Chapter 7, “Cross-Validation in Finance”: purging and embargo address leakage when financial labels overlap in time.

These references motivate validation discipline; they do not establish that the synthetic series is more accurate than any direct provider.
