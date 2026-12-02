# Accuracy-first EUR/USD 72-hour challenger

This branch adds a separate 72-hour research engine alongside the existing v4.4 forecast engine. It is intentionally **advisory only** until trained on real, sufficiently long H1 history and its promotion gates pass. It does not alter the long-horizon macro `/forecast` calculation or replace the current BUY/SELL/HOLD logic.

## Added components

- `accuracy_engine.py`: causal H1 feature builder; unconditional 72-completed-H1-bar return target (approximately three trading days); separate neutral-move-filtered direction target; purged walk-forward evaluation; EWMA/HAR-RV/Student-t GARCH/GJR-GARCH volatility challengers; quantile regression; chronological conformal interval calibration; separately fitted non-negative ensemble weights, horizon-embargoed blend/conformal/shrinkage calibration blocks and fold-preserving moving-block Brier uncertainty; Brier skill with moving-block uncertainty, pinball, approximate CRPS, QLIKE, reliability/PIT, and paired volatility loss diagnostics. A current-origin filtered Markov-switching regime diagnostic is available separately; the supervised feature remains a transparent rolling high-volatility proxy, not a Markov probability.
- `train_accuracy_engine.py`: offline artifact training CLI. No model fitting is added to the request path.
- `tests/test_accuracy_engine.py`: tests for causal features, quantile ordering, probability bounds, shrinkage, volatility baseline, label purging, calibration embargoes and fold-preserving bootstrap.
- `main.py`: optional artifact load/predict path in `/short_term_forecast`. It returns `accuracy_engine_status` and `accuracy_first` separately; it does not change the legacy probability or signal.
- `requirements.txt`: free/open-source `arch` and `joblib` dependencies.

## Regime-model discipline

Two independent two-state regime diagnostics are implemented: statsmodels Markov-switching regression and a Gaussian HMM fitted by Baum-Welch to standardized log absolute returns. Both expose the current filtered state probability, not smoothed probabilities. They are diagnostics for offline comparison only and are not fitted on the HTTP request path.

Compare both against the rolling volatility proxy using identical purged, chronological forecast origins. Any regime feature must use only information available at its forecast origin and may be promoted only if it improves held-out Brier/log loss or volatility QLIKE with paired uncertainty evidence. Neither regime probability is currently used as a forecast gate or trade signal.

## Training

Prepare an H1 CSV with columns `datetime,Open,High,Low,Close`, containing only completed candles, sorted by UTC time and without duplicates. Add context columns only when they are point-in-time correct. Then run:

```bash
python train_accuracy_engine.py --input completed_eurusd_h1.csv --output artifacts/eurusd_72h_accuracy.joblib --horizon-hours 72
```

The script exits non-zero when promotion gates fail. Do not deploy an artifact merely because the file was created. Review its validation JSON and ensure all gates and sample counts are credible.

Set `ACCURACY_MODEL_PATH` to the artifact path in the runtime environment. The API reloads the artifact when its file modification time changes. The challenger currently supports the 3-day request only, interpreted as 72 completed H1 bars (approximately three trading days); other horizons continue through the existing engine.

## Critical deployment note

The artifact is **not** automatically trained or refreshed by this branch. Configure an external scheduled job to fetch validated H1 history, run the trainer, retain the previous artifact if training fails, and publish the new artifact atomically only when all gates pass. On ephemeral hosts such as Render, use persistent storage or an artifact store; do not rely on a local file surviving redeploys.

BiQuote remains available for quote/spread/context and entry monitoring. It is not treated as independent historical-price confirmation unless upstream provenance is independently established. Existing Twelve Data/Yahoo source quality checks remain in place.

## Promotion rules

- Direction: Brier skill must be non-negative on purged out-of-sample windows.
- Distribution: 90% interval coverage must be in the 87–93% range; quantile pinball loss must beat the normal/EWMA-style baseline.
- Volatility: at least one non-EWMA candidate must beat EWMA QLIKE on paired forecast origins.
- No directional edge: shrinkage should approach zero and the forecast should remain near the base rate.

The current implementation is a challenger framework, not evidence that EUR/USD forecasts are now more accurate. A 72-hour direction edge must be demonstrated on unseen data; it must not be assumed.

## Current integration boundary

The existing `probability_engine.py` stack, its metrics, the long-term macro endpoint, and the legacy trade-signal rules remain intact. The challenger is returned separately so the frontend can compare it without silently mixing incompatible probability definitions.


The Gaussian HMM additionally reports a one-step-ahead high-volatility-state probability by propagating the current filtered state posterior through its estimated transition matrix. This is a next-H1 regime probability, not a 72-hour EUR/USD direction probability. The Markov-switching diagnostic currently reports the filtered current-state probability only. Do not compare these different forecast horizons as if they were equivalent.


The regime event evaluator scores the next-H1 absolute-return exceedance using the origin-specific trailing absolute-return quantile. Markov-switching probabilities use the fitted state mean and variance; the Gaussian HMM uses its fitted log-absolute-return emission distribution. Both are compared against the rolling empirical event probability available at that same origin. These are one-hour volatility-event diagnostics, not 72-hour direction forecasts.


Implementation note: statsmodels exposes Markov parameter names through `fit.model.param_names`; the helper maps regime-specific `const[i]` and `sigma2[i]` parameters explicitly. This avoids silently treating an unavailable wrapper attribute as a model-fit failure and ensures each state's mean is used in the two-sided event probability.


## Offline regime challenger experiment

Run `python evaluate_regime_challengers.py --input completed_h1.csv` with completed hourly OHLC bars. The runner defaults to 12 weekly-spaced forecast origins and a one-year rolling estimation window to limit repeated latent-state fitting. It writes JSON results for next-H1 absolute-return exceedance probabilities, scored against the origin-specific trailing empirical event rate. This is a volatility-regime diagnostic, not a 72-hour direction forecast. Use a longer untouched evaluation period and more origins before making promotion decisions.
