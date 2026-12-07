# Accuracy-first EUR/USD 72-hour challenger

This branch adds a separate 72-hour research engine alongside the existing v4.4 forecast engine. It is intentionally **advisory only** until trained on real, sufficiently long H1 history and its promotion gates pass. It does not alter the long-horizon macro `/forecast` calculation or replace the current BUY/SELL/HOLD logic.

## Added components

- `accuracy_engine.py`: causal H1 feature builder; unconditional 72-completed-H1-bar return target (approximately three trading days); separate neutral-move-filtered direction target; purged walk-forward evaluation; EWMA/HAR-RV/Student-t GARCH/GJR-GARCH volatility challengers; quantile regression; chronological conformal interval calibration; separately fitted non-negative ensemble weights, horizon-embargoed blend/conformal/shrinkage calibration blocks and fold-preserving moving-block Brier uncertainty; Brier skill with moving-block uncertainty, pinball, approximate CRPS, QLIKE, reliability/PIT, and paired volatility loss diagnostics. A current-origin filtered Markov-switching regime diagnostic is available separately; the supervised feature remains a transparent rolling high-volatility proxy, not a Markov probability.
- `train_accuracy_engine.py`: offline artifact training CLI. No model fitting is added to the request path.
- `tests/test_accuracy_engine.py`: tests for causal features, quantile ordering, probability bounds, shrinkage, volatility baseline, label purging, calibration embargoes and fold-preserving bootstrap.
- `main.py`: optional artifact load/predict path in `/short_term_forecast`. It returns `accuracy_engine_status` and `accuracy_first` separately; it does not change the legacy probability or signal. The accuracy-first result also exposes the artifact timestamp and training-data provenance manifest for frontend audit.
- `requirements.txt`: free/open-source `arch` and `joblib` dependencies.

## Regime-model discipline

Two independent two-state regime diagnostics are implemented: statsmodels Markov-switching regression and a Gaussian HMM fitted by Baum-Welch to standardized log absolute returns. Both expose current filtered state probabilities, not smoothed probabilities. An offline next-H1 event tournament compares Markov and HMM tail probabilities against an origin-known empirical event rate, Gaussian EWMA, Student-t GARCH(1,1), and Student-t GJR-GARCH(1,1). All candidates use the same forecast origins; GARCH fits are optional and fail independently. These diagnostics are not fitted on the HTTP request path.

Compare all five challengers on identical chronological forecast origins. The event target is whether the next completed H1 absolute return exceeds the trailing-history quantile fixed at that forecast origin. The empirical benchmark probability is computed only from history available at that origin. Report Brier score, log loss, Brier skill and reliability bins. The report also includes pairwise candidate comparisons restricted to the exact common forecast origins, so a failed model fit cannot change one candidate's sample and distort the comparison. The small, weekly-spaced default run is an engineering smoke test, not promotion evidence. Any regime feature must use only information available at its forecast origin and may be promoted only after a larger untouched chronological evaluation demonstrates stable improvement over EWMA/GARCH with paired uncertainty evidence. Neither regime probability is currently used as a forecast gate or trade signal.

## Training

Prepare an H1 CSV with columns `datetime,Open,High,Low,Close`, containing only completed candles, sorted by UTC time and without duplicates. Add context columns only when they are point-in-time correct. Then run:

```bash
python train_accuracy_engine.py --input completed_eurusd_h1.csv --output artifacts/eurusd_72h_accuracy.joblib --horizon-hours 72 --provenance-note "Direct H1 export; inspect provider lineage separately"
```

The script exits non-zero when promotion gates fail. A rejected research candidate is written to `<output-stem>.rejected<extension>` (for example, `eurusd_72h_accuracy.rejected.joblib`, with its JSON report) and never overwrites the configured live artifact path. Only a candidate that passes every promotion gate is written to the requested output path. Do not deploy an artifact merely because a file was created; review its validation JSON and ensure all gates and sample counts are credible.

Set `ACCURACY_MODEL_PATH` to the artifact path in the runtime environment. The API reloads the artifact when its file modification time changes. The challenger currently supports the 3-day request only, interpreted as 72 completed H1 bars (approximately three trading days); other horizons continue through the existing engine.

## Critical deployment note

The artifact is **not** automatically trained or refreshed by this branch. Configure an external scheduled job to fetch validated H1 history, run the trainer, retain the previous artifact if training fails, and publish the new artifact atomically only when all gates pass. On ephemeral hosts such as Render, use persistent storage or an artifact store; do not rely on a local file surviving redeploys.

BiQuote remains available for quote/spread/context and entry monitoring. It is not treated as independent historical-price confirmation unless upstream provenance is independently established. Existing Twelve Data/Yahoo source quality checks remain in place.

## Out-of-sample regime stability

The 72-hour evaluator now reports direction Brier score and Brier skill separately for low- and high-volatility origins, plus weak/range-like and stronger-trend origins. Volatility labels use the causal rolling high-volatility proxy already available at each forecast origin; the `0.5` warm-up/unknown value is kept in a separate unclassified bucket rather than being mislabeled high volatility. Trend strength is computed from the trailing 72-hour return divided by trailing 72-hour realized volatility. These slices are descriptive diagnostics only: they do not change model weights, calibration, or promotion gates. A slice with fewer than 30 OOS observations is explicitly marked insufficient rather than presented as evidence. Inspect the sample counts and per-slice base-rate comparison before interpreting apparent stability; a positive score in one regime does not establish a tradable edge.

## Shock-origin stability diagnostics

The 72-hour evaluator separates forecasts made immediately after an unusually large completed H1 move from forecasts made at non-shock origins. A shock origin is defined when the absolute log return of the just-completed H1 candle exceeds the 99th percentile of absolute H1 returns over the prior 30 days. The threshold is shifted by one bar, so it is calculated strictly from history before the current candle; the current candle's completed return is then observable when the forecast is issued. Origins without the minimum seven-day threshold history remain unclassified and are excluded from both groups. The report gives sample counts, Brier score, origin-specific baseline Brier score, Brier skill and log loss for shock and non-shock origins. This is a conditional diagnostic, not a prediction that a shock will occur, not a future-outcome-defined subgroup, and not a promotion gate. Small groups are explicitly marked insufficient.

### Shock-threshold sensitivity

In addition to the primary 30-day/99th-percentile shock definition, the evaluator repeats the shock-origin scoring across a predeclared grid: 7-, 30- and 60-day rolling lookbacks crossed with 95th, 97.5th and 99th percentiles. Every threshold is shifted one completed H1 bar, so the threshold at origin t uses only returns strictly before t; the completed return at t is then compared with it. Each definition reports shock and non-shock sample counts, Brier skill and log loss, and groups below the minimum sample count remain unscored. The grid is a robustness diagnostic, not a search for the most flattering threshold; none of its results alter training, calibration, weights or promotion gates. Because the definitions overlap and share forecast origins, their scores must not be treated as nine independent experiments.

## Temporal stability and model-decay diagnostics

The 72-hour evaluator also divides its out-of-sample predictions into chronological, equal-count windows (four by default) and reports each window's sample count, date range, event rate, mean forecast probability, Brier score, origin-specific baseline Brier score, Brier skill and log loss. It compares the first and last adequately populated windows to describe score deterioration or improvement. Windows below 30 observations are marked insufficient and are excluded from the endpoint comparison. This is a descriptive drift monitor, not a formal change-point test, and it does not alter model fitting, calibration, weights or promotion gates. A deterioration flag is a reason to investigate and extend validation—not an automatic signal to switch models.

## Promotion rules

- Direction: Brier skill must be non-negative on purged out-of-sample windows.
- Distribution: 90% interval coverage must be in the 87–93% range; quantile pinball loss must beat the normal/EWMA-style baseline.
- Volatility: a candidate must beat EWMA QLIKE on paired development origins, show development DM evidence, and then independently beat EWMA on the sealed final holdout.
- No directional edge: shrinkage should approach zero and the forecast should remain near the base rate.

The current implementation is a challenger framework, not evidence that EUR/USD forecasts are now more accurate. A 72-hour direction edge must be demonstrated on unseen data; it must not be assumed.

## Current integration boundary

The existing `probability_engine.py` stack, its metrics, the long-term macro endpoint, and the legacy trade-signal rules remain intact. The challenger is returned separately so the frontend can compare it without silently mixing incompatible probability definitions.


The Gaussian HMM additionally reports a one-step-ahead high-volatility-state probability by propagating the current filtered state posterior through its estimated transition matrix. This is a next-H1 regime probability, not a 72-hour EUR/USD direction probability. The Markov-switching diagnostic currently reports the filtered current-state probability only. Do not compare these different forecast horizons as if they were equivalent.


The regime event evaluator scores the next-H1 absolute-return exceedance using the origin-specific trailing absolute-return quantile. Markov-switching probabilities use the fitted state mean and variance; the Gaussian HMM uses its fitted log-absolute-return emission distribution. Both are compared against the rolling empirical event probability available at that same origin. These are one-hour volatility-event diagnostics, not 72-hour direction forecasts.


Implementation note: statsmodels exposes Markov parameter names through `fit.model.param_names`; the helper maps regime-specific `const[i]` and `sigma2[i]` parameters explicitly. This avoids silently treating an unavailable wrapper attribute as a model-fit failure and ensures each state's mean is used in the two-sided event probability.


## Offline regime challenger experiment

Run `python evaluate_regime_challengers.py --input completed_h1.csv` with completed hourly OHLC bars. The runner defaults to 12 weekly-spaced forecast origins and a one-year rolling estimation window to limit repeated latent-state fitting. It writes JSON results for next-H1 absolute-return exceedance probabilities, scored against the origin-specific trailing empirical event rate. This is a volatility-regime diagnostic, not a 72-hour direction forecast. Use a longer untouched evaluation period and more origins before making promotion decisions.


Run the regime tournament with:

```bash
python evaluate_regime_challengers.py --input completed_eurusd_h1.csv --step-hours 168 --max-origins 12 --history-hours 8760
```

The JSON report includes Markov, HMM, Gaussian-EWMA, Student-t GARCH, Student-t GJR-GARCH, and empirical-base-rate scores. Failed GARCH fits are counted as skipped rather than silently replaced by another candidate. Use a much larger, untouched sample before making any model-promotion decision.


## Historical data audit

Before training or running a tournament, audit the downloaded CSV and its SHA-256 acquisition manifest:

```bash
python audit_eurusd_h1.py --input completed_eurusd_h1.csv --output eurusd_h1_audit.json
```

The audit checks timestamps, duplicates, OHLC validity, short intraday gaps, large hourly-return outliers and the acquisition-manifest hash. It reports long closures separately rather than treating weekends/holidays as missing candles. It never interpolates or repairs the history. Both the training CLI and regime-tournament CLI run this audit automatically and require a matching acquisition manifest, valid H1 metadata, completed-candle declaration, and SHA-256 match. A missing or mismatched manifest fails closed. Short intraday gaps and unverified hourly returns above 2% also block fitting/evaluation; long closures are reported separately. Unsorted rows may be sorted after the audit warning, but invalid timestamps and duplicates are never silently dropped. The hash proves that the manifest matches the CSV bytes; it does not authenticate the provider or prove independence from another vendor.

## Historical H1 data acquisition

Use the Twelve Data downloader to prepare completed H1 candles for offline experiments:

```bash
export TWELVE_DATA_KEY="your-key"
python download_eurusd_h1.py --start-date 2022-01-01 --output completed_eurusd_h1.csv
python train_accuracy_engine.py --input completed_eurusd_h1.csv --output artifacts/eurusd_72h_accuracy.joblib --provenance-note "Direct API H1 download; inspect provider lineage separately"
python evaluate_regime_challengers.py --input completed_eurusd_h1.csv
```

The downloader uses UTC, bounded date windows of at most 120 days, preserves duplicate timestamps so the independent audit can reject them, validates OHLC geometry, excludes the currently forming H1 candle, retries rate-limit, transient server and connection errors with bounded backoff, and writes a SHA-256 manifest. Twelve Data documents a maximum of 5,000 time-series points per request and supports date-bounded intraday retrieval; the 90-day default chunk stays below that ceiling for H1 data. Provider plan limits and historical availability still apply. BiQuote is deliberately not used as a historical feed unless its upstream lineage can be independently verified.


## Sealed final chronological holdout

Offline artifact training reserves the latest 20% of matured supervised rows as a final
chronological holdout. The earlier 80% is the development period. The walk-forward report is also
restricted to this development period; no fold diagnostics are calculated on the
sealed block. Development labels whose target_end_time reaches the holdout boundary
are purged. Within development,
the first 70% is used to fit the quantile and direction models; the remaining
calibration period is divided into chronological blend, conformal and shrinkage
blocks with the 72-hour label-maturity embargo between blocks. Fit labels must
mature before calibration begins.

The frozen models and calibration parameters are scored on the final block without
refitting. The report includes Brier skill against the development-period base rate,
log loss, quantile pinball losses and 90% interval coverage. The final holdout is
not used for model selection, feature selection, calibration or tuning. A candidate
cannot be promoted unless the holdout has at least 100 observations, positive
direction Brier skill, and a positive lower 95% moving-block-bootstrap skill bound
with at least 95% of bootstrap replicates showing positive skill. The final holdout
quantile forecasts must also beat the standard-normal quantile baseline on mean
pinball loss, with a positive lower 95% 72-observation moving-block-bootstrap bound
and at least 95% positive-skill replicates. Both gates apply in addition to the
existing development-only walk-forward promotion gates. Bootstrap blocks are 72 observations
to respect the overlapping three-day target horizon.

The volatility challenger is selected using development walk-forward results only.
That selected candidate is then evaluated on non-overlapping origins in the final
holdout, with each forecast generated only from history available at its origin.
The final comparison uses paired QLIKE and a moving-block bootstrap over four
consecutive forecast origins; at least 30 valid holdout forecasts are required.
The holdout comparison is confirmation only and cannot select a different
challenger. If the holdout is too short, the volatility gate remains false and
the artifact is not promoted. EWMA is scored on exactly the same origins as the
selected candidate.

This is a single final historical test, not proof of future profitability. Repeatedly
changing the model after inspecting this score turns the holdout into development
data; if that happens, a new later holdout period is needed.

## Timestamped 72-hour path (provisional)

When a validated 72-hour artifact is loaded, `predict_artifact` also returns
`forecast_path`: 6-hourly points plus the terminal 72-hour point, each with
a UTC timestamp, median, central 50% and 90% bands, and five price quantiles.
The terminal point exactly matches the calibrated terminal quantiles.

Important limitation: the intermediate points are **not separately trained
6h/12h/... horizon forecasts**. They are derived from the trained terminal
distribution using a diffusion-style assumption: median log-return drift scales
linearly with elapsed time, while deviations around the median scale with the
square root of elapsed time. The method is labelled
`diffusion_scaled_terminal_quantiles` and timestamp basis
`elapsed_UTC_clock_hours_not_exchange_session_adjusted`. These are provisional
marginal projections for charting and scenario inspection, not a learned
intraday trajectory, not a path probability, and not a trade-entry signal.
Weekends and market closures are represented as elapsed UTC clock time; no
synthetic candles or session-aware bar timestamps are created. The frontend
must show the method and timestamp basis and must not describe intermediate
points as independently validated forecasts.

The next research stage should train and evaluate direct multi-horizon models
at predeclared elapsed/session horizons (for example 6, 12, 24, 48 and 72
completed H1 bars), with horizon-specific purging, calibration, interval
coverage and a sealed holdout. Replace the provisional diffusion path only
after those horizon-specific forecasts pass the same chronological baseline
and calibration gates.
