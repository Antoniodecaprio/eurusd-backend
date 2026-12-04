# Phase 2 — Probabilistic forecast engine

## Purpose

Phase 2 adds a conditional distribution forecast and model-conditional outcome probabilities to the v6 research API. It remains a forecasting application: these probabilities describe defined hypothetical outcomes and are not broker instructions or guaranteed trade success rates.

## Price distribution model

For log price x, the fitted one-step model is:

`x[t+1] = a + phi * x[t] + epsilon[t]`

where epsilon is treated as Gaussian with estimated innovation variance. When fitted persistence is admissible, equilibrium is `mu = a / (1 - phi)`. The h-step log-price mean is `mu + phi^h * (x[t] - mu)`; variance is `sigma_epsilon^2 * (1 - phi^(2h)) / (1 - phi^2)`.

The forecast endpoint returns the conditional median, central 50%/90% intervals and probabilities above/below the reference price.

## BUY / SELL / HOLD outcome probabilities

`GET /v6/outcome-probabilities` estimates three mutually exclusive first-passage events using Monte Carlo paths from the fitted discrete OU model.

- **BUY success:** the upper favourable price barrier is touched before the lower adverse barrier within the selected horizon.
- **SELL success:** the lower favourable price barrier is touched before the upper adverse barrier within the selected horizon.
- **HOLD success:** neither barrier is touched before the horizon expires.

The endpoint exposes `timeframe`, `horizon_bars`, `target_pips`, `adverse_pips` and `simulations`. EUR/USD pip size is 0.0001. The three path counts partition the simulated sample and probabilities sum to one. The response includes exact barrier prices, horizon and event definitions.

These are **model-conditional first-passage probabilities**, not empirically calibrated success rates. They inherit the OU Gaussian and constant-parameter assumptions. Spread, commission, slippage, financing and broker execution are not included. A HOLD outcome means neither barrier was touched; it is not automatically a profitable or optimal decision. The current endpoint uses equal configurable favourable/adverse pip barriers as a transparent research definition, not as universal trading parameters.

Before presenting these values as reliable success rates, walk-forward evaluation must replay the same barrier events on unseen candles, include realistic transaction costs, report calibration and proper scoring metrics by horizon, and compare against simple baselines. Monte Carlo precision does not remove model uncertainty.

## Model acceptance and data

The initial OU fit rejects insufficient, flat, non-identifiable, explosive, negative-persistence and weakly mean-reverting fits. The OLS standard-error guard is not a formal unit-root test. Endpoints use completed candles from the v6 market-data adapter; a live BiQuote tick is not silently inserted into historical estimation.

## Walk-forward validation

`GET /v6/forecast-validation` compares random-walk, drift and OU distributions chronologically. Each origin uses only observations before its target. It reports median error, interval coverage/width, Brier score and log loss. OU rejection counts are retained. No automatic model winner is selected.

## Limitations and release gates

- Gaussian innovations and constant parameters are approximations; structural breaks and macro regimes can invalidate them.
- Forecast probabilities require empirical walk-forward calibration.
- Current validation still lacks confidence intervals, block-bootstrap significance, reliability bins, regime slices and a final untouched holdout.
- Outcome probabilities still need dedicated walk-forward barrier-event scoring and transaction-cost sensitivity analysis.
- Research-feed candles are not executable broker quotes.
- No profitability claim is made and no trade execution is enabled.


## BUY/SELL/HOLD walk-forward outcome validation

`GET /v6/outcome-validation` evaluates the first-passage event probabilities chronologically. At each origin, the OU fit uses only closes before the forecast horizon. It scores future close-only barrier labels and includes an expanding historical outcome-frequency baseline, which is estimated only from event windows fully observed before that origin. If fewer than 20 historical labels are available, the baseline uses uniform probabilities.


The output reports multiclass Brier score, multiclass log loss, observed class frequencies, average predicted class probabilities, and reliability bins for each outcome class. Lower Brier and log loss are better; compare the OU forecasts against the historical-frequency baseline on the same origins. The baseline is a simple reference, not a trade strategy.


The outcome label uses **close-only first touches**. If a candle's high and low cross both barriers, OHLC data cannot establish which barrier was hit first, so this version avoids intrabar ambiguity by only using closes. This can undercount actual touches. The test set remains historical walk-forward data, not an independent untouched holdout. Outcomes may be serially dependent; no block-bootstrap intervals are included yet. Barrier thresholds are symmetric fixed pips, and costs are not modeled.


## Timestamped price-path forecast and trade-plan research

`GET /v6/forecast-path` returns a candle-by-candle conditional price path for M15, H1, H4 or D1. Example:

```http
GET /v6/forecast-path?timeframe=H1&horizon_bars=72&simulations=5000
```

### Timestamp and price semantics

- `forecast_origin` is the close time of the latest completed candle. Provider candle indices are candle-open times, so the endpoint converts the final training candle to its close timestamp.
- `forecast_path[].timestamp` is the expected close time of each future bar. Intraday timestamps skip the normal weekend FX closure using the New York session clock; daily timestamps skip weekends.
- `reference_price` is the latest completed research-feed close, not an executable bid/ask quote.
- EUR/USD pip conversion uses 0.0001 price units per pip.

### Forecast path fields

Each `forecast_path[]` row contains the timestamp, median price, central 50% and 90% price bands, probability above/below the origin reference, next-bar up/down frequencies, median one-bar price change in pips, and 95th-to-5th path dispersion in pips.

It also includes simulated candle-range descriptors: median high, median low, 90th-percentile high and 10th-percentile low. These are range references, not additional close-price confidence intervals.

### Simulated OHLC and barrier outcomes

Future candle ranges are generated by sampling paired historical upper/lower wick excursions after normalising them by historical ATR, then scaling by the latest completed-candle ATR. Circular moving blocks preserve short-range clustering in the paired wick observations.

BUY and SELL trade plans test TP/SL barriers against these simulated high/low ranges. If a simulated candle touches both barriers, it is counted as ambiguous and is not credited as TP-first. Historical OHLC scoring uses the same candle-level convention and records ambiguous double touches separately.

This range model is an empirical approximation. It does not reconstruct tick-by-tick paths, future volatility regimes or exact intrabar ordering. The response exposes its method and keeps `trading_enabled=false`.

### Trade-plan fields

The trade-plan object contains:
- `signal`: BUY, SELL or HOLD.
- `status`: provisional research candidate or no trade.
- `entry_zone_reference`: a reference-feed zone, not an executable order.
- `stop_distance_pips` and `target_distance_pips`: ATR-derived research distances.
- BUY and SELL candidates with TP-before-SL, SL-before-TP, ambiguous and unresolved simulation frequencies, net reward/risk after the configured round-trip cost assumption, and decision thresholds.

These frequencies are model-conditional simulation outputs until path and barrier calibration has been established on chronological out-of-sample data. The entry zone must be rechecked against the broker bid/ask, spread and slippage.

## Timestamped path walk-forward endpoint

`GET /v6/walk-forward-path-backtest` runs an expanding-window historical evaluation using the configured research candle feed. It generates each forecast from a training prefix that ends before its target candles, freezes the path, then scores the path against exact future candle-close timestamps and the selected trade plan against subsequent historical OHLC candles.

Example:

```http
GET /v6/walk-forward-path-backtest?timeframe=H1&horizon_bars=24&simulations=500&max_origins=20
```

The endpoint returns horizon-wise MAE/RMSE, skill against a random-walk carry-forward baseline, directional accuracy, interval coverage, Brier score and log loss. Trade outcomes include TP-first, SL-first, same-candle ambiguous and unresolved counts. The evaluator also reports barrier-price net P&L after the configured round-trip cost, average net pips, net win rate, profit factor when defined, and net R-multiple. Each origin also preserves the terminal-direction and late-path-persistence gate values, BUY/SELL candidate status, and explicit rejection reasons (TP-first probability below threshold, net reward/risk below threshold, or non-positive net reward). The aggregate response counts these rejection reasons and gate passes, making HOLD/no-trade decisions auditable rather than opaque. A cost-sensitivity table re-scores the same selected trades at 0, configured, 2, 3 and 5 pip costs; it does not re-run candidate selection at each cost, so it is a sensitivity diagnostic rather than a separate strategy backtest. Ambiguous double touches are treated as stop losses, while unresolved trades are excluded from resolved-trade P&L. Fill prices are assumed at the barrier; gap-through slippage and broker-specific execution are not modelled. `include_archive=true` optionally returns the full per-origin forecast archive; by default only summary metrics are returned.

Origins are horizon-spaced by default to reduce target overlap. Overlapping origins, if explicitly requested with a shorter stride, remain statistically dependent. The evaluator does not automatically promote a model or enable trading.

## Timestamped model-comparison endpoint

`GET /v6/walk-forward-model-validation` compares the zero-drift random walk, estimated drift and admissible OU model on expanding-window historical origins using the configured candle feed.

Example:

```http
GET /v6/walk-forward-model-validation?timeframe=H1&minimum_training_candles=300&max_origins=100
```

The response reports horizon-wise median-price MAE, RMSE, bias, Brier score, log loss, 50%/90% interval coverage and interval width. It also reports OU rejection reasons and operational availability. Drift-versus-random-walk metrics use the same origins; the paired OU-versus-random-walk section scores both models on exactly the same origins where OU was estimable. Relative MAE, RMSE and Brier skill scores are reported against the random-walk baseline (positive values indicate improvement; negative values indicate degradation). This avoids misleading comparisons across different test samples. No model is automatically declared the winner: lower point error must be considered alongside probability calibration and interval coverage/width.

This endpoint evaluates close-price distributions, not executable trades. Use the timestamped path backtest for first-touch and cost-adjusted trade-plan evaluation. Both endpoints are research-only and return `trading_enabled=false`.

## Frontend contract guidance

- Plot `median_price` as the primary forecast line.
- Use `lower_50` / `upper_50` as the inner uncertainty band and `lower_90` / `upper_90` as the outer band.
- Keep future high/low range descriptors visually separate from the close-price confidence bands.
- Render all timestamps in the user's selected timezone while retaining the UTC timestamp as the source value.
- Display BUY/SELL/HOLD separately from the forecast direction. A directional forecast can still have a no-trade plan.
- Preserve the source, quality, calibration and execution limitations in the UI. Never convert unavailable values to apparently meaningful zeroes.


## Adaptive accuracy engine

`GET /v6/adaptive-accuracy` runs a nested chronological evaluation. At each outer origin, it uses only the historical prefix to tune drift shrinkage and the volatility-estimation window on an earlier inner validation segment. It then fits a probability calibration map on those inner forecasts and scores the selected configuration on the next unseen outer horizon. The same outer origins are scored by a zero-drift random-walk baseline.

Example:

```http
GET /v6/adaptive-accuracy?timeframe=H1&minimum_training_candles=400&max_origins=80
```

The candidate grid tests drift shrinkage values 0, 0.25, 0.50, 0.75 and 1.00, paired with 50, 100 and 200-return volatility windows. Selection minimises inner-validation price MAE, using Brier score as a tie-break. Volatility estimates winsorise the training sample's outer 5% tails. Probability calibration uses regularised Platt scaling fitted only to inner validation forecasts; when fewer than 30 inner forecasts are available it falls back to the unmodified probability.

The response reports outer-sample MAE, RMSE, bias, Brier score, log loss, directional accuracy, 50%/90% interval coverage and widths, reliability bins, selected-configuration frequencies, and relative skill against the random-walk baseline. Positive skill indicates lower error than the baseline. Adaptive and baseline scores use identical outer origins.

This is a controlled first optimisation stage, not an unrestricted hyperparameter search. It does not alter the live forecast model, persist or automatically promote selected parameters, or enable trading. A later promotion process should require a separate untouched holdout and repeatable improvement across multiple horizons and market regimes.
