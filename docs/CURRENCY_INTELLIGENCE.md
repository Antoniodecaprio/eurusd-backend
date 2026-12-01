# Currency Intelligence and EUR/USD derived forecasting

## Architecture

The currency subsystem is a separate Forecast Arena participant named
`CURRENCY_DERIVED`. It does not modify ARIMA, MSM, TAR/SETAR, the adaptive
forecast, BMA/AFC algorithms, or the 72-hour H1 Arena target.

### Inputs and provenance

- **BiQuote OHLC**: primary free cross-pair feed. Public OHLC endpoints require
  no key. The feed exposes a rolling window (168 H1 bars, 192 M15/M30 bars,
  180 H4 bars and 500 D1 bars), not a long-term archive.
- **Twelve Data**: per-pair fallback when `TWELVE_DATA_KEY` is configured.
  Provider lineage is recorded separately; it is not assumed independent of
  any other source.
- **ECB Data Portal**: daily reference rates provide long historical context
  for EUR and derived USD cross strength. Daily observations are made available
  only from the following UTC day in the model to avoid publication-day leakage.
- **FRED DTWEXBGS**: broad trade-weighted USD context, not a pair-specific
  EUR/USD quote. It is treated as slow macro context and lagged one UTC day.

Cross-pair baskets exclude EUR/USD itself:
- EUR: EURGBP, EURJPY, EURCHF, EURAUD.
- USD: USDJPY, USDCHF, USDCAD, GBPUSD, AUDUSD.

Cross-pair returns are timestamp-exact and never forward-filled. When short
BiQuote history does not cover the historical EUR/USD training window, lagged
ECB daily cross-rate strength supplies the historical context. Recent intraday
cross-pair measurements take precedence when they are available. These pairs
are correlated exposures, not independent votes.

## Model

The model predicts the H-bar EUR/USD log return from:
- EUR, USD and relative strength, breadth, dispersion and currency momentum;
- price momentum and realized volatility;
- lagged official daily EUR and broad USD context.

The ensemble contains a regularized Ridge model, ExtraTrees and
HistGradientBoosting. Validation is chronological, non-overlapping at the
forecast horizon, and purges every training row whose target endpoint reaches
the validation origin. Model weights use common validation origins and only
positive out-of-sample skill against a zero-return/random-walk baseline.
Without positive skill, the forecast is strongly shrunk toward zero.

Predictive intervals use out-of-sample residual quantiles where enough
validation origins exist; otherwise the model uses a conservative historical
target-volatility fallback. This is a research estimate, not a guarantee of
calibrated 90% coverage. Arena settlement remains the final ongoing evaluation.

## Endpoints

- `GET /v6/research/currency-forecast?timeframe=H1&horizon_bars=72`
- Arena participant `CURRENCY_DERIVED` is stored in the existing frozen
  forecast vintage and scored on the same 72-hour settlement as other models.

## Persistent history and learning

- Cross-pair closes are idempotently archived in Supabase table `currency_observations`, keyed by pair, timeframe, timestamp and provider family.
- Each six-hour refresh upserts the provider window and reads back up to 50,000 observations per pair. Current live values win timestamp collisions; historical observations are not fabricated or forward-filled.
- Archive access is best-effort. Missing Supabase configuration or an archive outage does not block the currency model or any existing Arena model.
- Run `docs/CURRENCY_ARCHIVE_SETUP.sql` once in the Supabase SQL editor. The backend uses the existing `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY`; never expose the service-role key to FlutterFlow or a client app.
- Arena settlement stores matured model outcomes. The currency participant now reports historical Brier score and directional accuracy and applies probability-only reliability calibration after at least 20 effectively independent matured outcomes. Calibration is shrunk toward the raw probability; median and intervals remain unchanged. BMA/AFC continue to learn from the same matured, de-overlapped Arena evidence.
- No model is automatically promoted and no broker execution is enabled.

## Operational safeguards

- Every provider request has a bounded timeout.
- Each cross pair has independent error and provenance metadata.
- Insufficient basket coverage, stale alignment or model errors produce an
  unavailable currency forecast; existing model runners are isolated.
- No trading, execution, or automatic model promotion is enabled.
- The current implementation does not persist raw cross-pair history itself.
  BiQuote's short rolling windows mean continuous long-history learning still
  requires the configured Twelve Data history or a later persistent currency
  observation store. The official daily ECB series supplies a long-history
  fallback for slower currency-strength context.

## Source references

- BiQuote API reference: https://biquote.io/docs/
- ECB Data Portal API: https://data-api.ecb.europa.eu/service/data/EXR/
- FRED broad dollar index DTWEXBGS: https://fred.stlouisfed.org/series/DTWEXBGS
