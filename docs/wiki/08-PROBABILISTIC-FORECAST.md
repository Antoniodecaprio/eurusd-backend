# Phase 2 — Probabilistic forecast engine

## Purpose

Phase 2 adds a conditional distribution forecast to the v6 research API. It is not a trading terminal and emits no BUY/SELL/HOLD labels, orders, stops, targets, or execution instructions.

## Model

For log price x, the fitted one-step model is:

`x[t+1] = a + phi * x[t] + epsilon[t]`

where epsilon is treated as Gaussian with estimated innovation variance. When the fitted persistence coefficient is admissible, the corresponding equilibrium is:

`mu = a / (1 - phi)`

and the conditional h-step log-price distribution has:

- Mean: `mu + phi^h * (x[t] - mu)`
- Variance: `sigma_epsilon^2 * (1 - phi^(2h)) / (1 - phi^2)`

The displayed median is the exponentiated conditional log mean. Central 50% and 90% intervals are calculated from the Gaussian quantiles. Probabilities above/below a reference price are calculated from the same conditional distribution.

## Model acceptance and rejection

The first implementation rejects insufficient, flat, non-identifiable, explosive, negative-persistence, and weakly mean-reverting fits. The OLS standard error guard is deliberately conservative but is **not** a formal unit-root test. A model rejection is a valid outcome; the API returns HTTP 422 with `status=model_not_supported` and no fabricated forecast.

## Data

The endpoint uses completed candles returned by the existing v6 market-data adapter. It reports the feed, timeframe, candle count, last completed candle and quality metadata. A live BiQuote tick is not silently inserted into historical model estimation.

## Limitations

- Gaussian innovations and constant parameters are approximations.
- Structural breaks and macroeconomic regimes can invalidate fitted parameters.
- OLS standard errors are not a formal stationarity or cointegration test.
- Forecast probabilities are conditional model probabilities, not calibrated real-world frequencies until walk-forward validation demonstrates calibration.
- Research-feed candles are not executable broker quotes.
- No profitability claim is made.

## Next validation gate

Before production use, extend the walk-forward evaluation to compare this distribution against random-walk and drift baselines; measure error, 50%/90% interval coverage and width, probability Brier/log scores, and calibration by horizon and timeframe. Do not promote the model solely because it produces plausible-looking fan charts.
