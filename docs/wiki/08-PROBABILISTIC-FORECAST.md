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

## Walk-forward validation (Phase 2B)

`GET /v6/forecast-validation` compares three forecast distributions using completed candles:

- **Random walk:** zero conditional drift; variance scales with horizon using the training-window return variance.
- **Drift:** training-window mean log return extrapolated over the horizon; variance uses demeaned training returns.
- **OU:** the Phase 2 AR(1)/OU fit, only at origins where its acceptance gates pass. Rejections are counted and reported; they are not silently converted into forecasts.

The evaluation is chronological and expanding-window. At each origin, parameters are estimated only from observations strictly before the target; the future close is used only for scoring. Origins are stepped by the forecast horizon to reduce target overlap. Defaults are 1, 4 and 24 bars for H1; other timeframe defaults are listed in the API schema. The API caps the number of origins.

Per-model, per-horizon output includes forecast count, median MAE/RMSE in log-price and EUR/USD pips, empirical 50%/90% interval coverage, mean interval width in log-price and pips, Brier score and log loss for the event that the future close is above the forecast-origin close, and mean predicted versus observed event frequency. A forecast exactly equal to the origin close is counted as **not above**. OU rejection reasons and attempted-origin denominators are retained.

### Interpretation

- Lower MAE/RMSE is better for the conditional median.
- Coverage should be judged against nominal 50%/90%; coverage alone is not sufficient.
- Narrower intervals are useful only when coverage remains appropriate.
- Lower Brier/log loss is better for the above-origin event.
- Compare models on the same timeframe, horizon and sample period. OU can have fewer evaluated forecasts than the baselines.
- No model is automatically selected. The endpoint is a research diagnostic, not evidence of profitability or a guarantee of future calibration.

### Known limitations of this first validation layer

The first pass reports aggregate metrics, not confidence intervals, block-bootstrap significance, reliability-bin tables or explicit trend/range/volatility regime slices. These are deliberate follow-on work; do not imply they have been completed. The historical sample and provider quality constrain every result. The OU standard-error acceptance gate remains a guardrail, not a formal unit-root test.

## Next validation gate

The next gate is to add calibration bins, uncertainty bands for metric differences, and regime-conditional diagnostics. Do not promote the model solely because it produces plausible-looking fan charts.
