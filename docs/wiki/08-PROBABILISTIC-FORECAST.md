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
