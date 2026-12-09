# v4.4 Alltra-inspired mathematical enhancement plan

## Scope and safety

This branch adds isolated research components. It does not change the v4.4
production endpoint, response schema, FlutterFlow contract, provider selection,
or deployment command. Integration is a later gated step after chronological
out-of-sample evidence. Do not merge based on model count or in-sample fit.

## Mathematical relevance to EUR/USD

1. **Volatility clustering — GARCH(1,1) with Student-t innovations**
   - EUR/USD absolute returns exhibit time-varying volatility and heavy tails.
   - Conditional variance: h[t] = omega + alpha * e[t-1]^2 + beta * h[t-1].
   - Student-t shocks reduce the underestimation of tail events versus Gaussian
     innovations. A causal EWMA fallback protects service availability.
   - The model is for conditional dispersion, not standalone direction.

2. **Adaptive latent trend — local-linear Kalman filter**
   - State is [log-price level, trend slope].
   - The filter separates noisy observed prices from a smoother latent trend.
   - Only observations available up to each timestamp may be used. Noise
     parameters must be fitted inside each training fold, never on the full
     evaluation sample.

3. **Market-regime diagnostics**
   - Labels trending, range/uncertain, or high-volatility using realized
     volatility relative to its trailing reference, trend t-statistic and
     directional efficiency.
   - Regime labels are descriptive routing features, not future-known states.
   - Thresholds require walk-forward tuning and stability checks before routing.

4. **Conditional Monte Carlo price paths**
   - Simulates log-price trajectories with GARCH conditional variance and
     standardized Student-t innovations.
   - Returns median, central 50% and 90% intervals and final-above-spot
     probability. The probability is conditional on the supplied drift and
     volatility model, not a calibrated trading probability by itself.

5. **Forecast scoring and model weighting**
   - MAE, RMSE, bias, directional accuracy, interval coverage, width and
     Winkler score assess point and interval quality.
   - Empirical CRPS scores the full predictive distribution.
   - Softmax inverse-loss weights accept only precomputed out-of-sample losses.
     Training/in-sample losses must never be passed as model evidence.

6. **Purged walk-forward validation**
   - Expanding chronological folds; a training row is excluded if its target
     window reaches or crosses the next test origin.
   - FX hourly data require explicit weekend/session-gap handling and
     timestamp-consistent provider data. Never interpolate across market
     closures merely to make a regular index.

## Required validation protocol before production integration

- Compare each challenger independently against random-walk/last-value and
  current v4.4 production forecasts on identical origins and horizons.
- Use point-in-time inputs; no revised macro vintages or future candle data.
- Purge overlapping target windows and use block bootstrap confidence
  intervals for paired loss differences.
- Report MAE, RMSE, CRPS, directional accuracy, 50%/90% interval coverage,
  mean interval width, and performance by regime and horizon.
- Calibrate intervals on a separate chronological calibration block. Never
  widen/narrow intervals using the final test outcomes.
- Accept a component only if it improves the predeclared primary score without
  material degradation in calibration, regime stability, latency or failure
  rate. Keep challengers in shadow mode until this gate passes.

## Integration contract

- Existing API response fields remain unchanged.
- New diagnostics are additive and versioned; do not replace existing keys.
- No dependency additions are required: numpy, scipy and pandas already exist.
- No external data calls are made by this module.
- Do not promote BUY/SELL merely from a regime label or Monte Carlo median.
- Keep the current mainline untouched until the branch is validated and reviewed.
