# Macro Forecast Rebuild — Research Specification

Status: isolated development branch macro-forecast-rebuild. This is not a production release and has not been merged into main, accuracy-first-v4.4, or v6-development.

## Objective

Build a defensible 1-, 3-, and 5-year EUR/USD macro forecast using long monthly price history, data vintages, transparent benchmarks, and honest uncertainty reporting. The implementation is a baseline research engine, not a claim that the forecasts are accurate or profitable.

## Source series

| Role | Series | Convention |
|---|---|---|
| EUR/USD spot | DEXUSEU | Daily USD per one EUR |
| United States prices | CPIAUCNS | Monthly CPI, not seasonally adjusted |
| Euro-area prices | Eurostat `prc_hicp_fpd` | First-published monthly HICP index, 2015=100, euro-area all-items |

Both CPI series are rebased independently to their own 2000 calendar-year average (=100), using only observations and revisions available at each forecast origin. This removes dependence on their published index reference years. It does not make the two consumer baskets identical.

The euro-area HICP series has historical release records beginning in 2012. Forecast origins before its first available vintage are skipped and reported; the model does not backfill those origins with a series that was not yet available.

## Data-vintage policy

The data loader uses ALFRED release rows (date, realtime_start, value) for DEXUSEU and US CPI. At each forecast origin, only releases published on or before that date are eligible, and the latest eligible vintage is retained. Euro-area HICP uses first-published observations and the 35-day conservative availability proxy.

US CPI and euro-area HICP are first intersected on a common reference month; the latest month available in both is carried backward to each spot month. This prevents a real-exchange-rate observation from comparing different national CPI reference months. The latest common CPI reference may be at most four calendar months old; older data cause a fail-closed response. Its reference month and age are returned by the API. Monthly spot is the last available daily observation in the month. Missing internal HICP months or discontinuous paired CPI histories are rejected rather than interpolated.

The live endpoint uses the latest available daily DEXUSEU observation as spot, while the estimation history uses completed monthly observations. Returned observation dates identify the actual market-data date.

## Quote convention and PPP identity

DEXUSEU is quoted in USD per EUR. Let S be that quote, P_US the US price index and P_EUR the euro-area price index. The log real exchange rate used here is:

q_t = ln(S_t) + ln(P_EUR,t) - ln(P_US,t)

The corresponding nominal relative-PPP relationship is:

Delta ln(S) ≈ ln(1 + pi_US) - ln(1 + pi_EUR)

The inflation assumptions are annual decimal rates. The API defaults to 2% for each region; these are explicit user/request assumptions, not forecasts produced by the model.

## Baseline dynamics

The real exchange-rate history is estimated as an AR(1) with an intercept. Mean reversion is accepted only when all of these conditions hold:

1. ADF rejects the unit-root null at the 5% level.
2. KPSS does not reject level-stationarity at the 5% level.
3. The estimated AR coefficient is finite and strictly between zero and one.

If any condition fails, the model uses a random-walk fallback. A fallback drift is retained only when its Newey-West/HAC t-statistic exceeds 1.96 in absolute value; otherwise drift is set to zero.

The AR(1) and random-walk forecasts produce a conditional lognormal price distribution. The expected price includes the lognormal variance adjustment; the median is the exponentiated conditional mean log price. p_up is the implied probability that the forecast log price exceeds the current spot.

The 50% and 90% intervals currently include only estimated real-rate process uncertainty. They exclude parameter-estimation uncertainty, future inflation uncertainty, structural breaks and other macro shocks. They must not be described as calibrated until the historical coverage and proper interval scores demonstrate that.

## Historical evaluation

GET /macro_backtest runs a point-in-time expanding-origin evaluation for 1-, 3-, and 5-year horizons.

- Minimum estimation history: 120 monthly observations.
- Forecast origins: monthly by default.
- Historical features and CPI vintages are rebuilt using releases available at each origin.
- Origins before macro-series first availability, or with invalid/discontinuous historical inputs, are skipped and counted.
- Realized future spot outcomes use the latest available DEXUSEU history.
- Comparators: random walk (unchanged nominal spot) and relative PPP using the trailing five-year annualized inflation differential known at each forecast origin. This benchmark is distinct from the fixed annual inflation assumptions supplied to the forecast model.
- Point metrics: log-price MAE, RMSE, bias and directional hit rate.
- Probability metrics: Brier score, log loss, reliability bins, and skill against neutral and origin-known historical direction priors.
- Interval metrics: 50%/90% coverage, width, Winkler interval score and quantile pinball loss.
- MAE-skill uncertainty uses moving blocks at least as long as the forecast horizon. A 95% bootstrap interval is withheld unless at least ten effective non-overlapping blocks are available.

Because long-horizon forecasts overlap heavily, many monthly origins do not represent independent forecasts. Especially for 3- and 5-year horizons, the effective sample may be too small for strong inferential claims. The report exposes effective block counts and warnings.

## API surface

- POST /forecast: retains the existing current_state, forecast, and historical_data sections and existing primary field names; adds 50% bounds, data-vintage and CPI-base metadata, CPI reference month/age, the Eurostat publication-lag proxy, explicit user-supplied inflation assumptions, and model diagnostics.
- GET /macro_backtest: produces the benchmark and calibration report.

A data/calculation problem returns HTTP 503 with a generic unavailable response; the server logs the detailed exception. No forecast is better than silently substituting invalid or stale macro inputs.

## Current limitations / next research stages

This baseline has not yet been validated against live ALFRED pulls or a completed real-data backtest. The Eurostat endpoint and the source-audit parser have passed live checks. The FRED/ALFRED spot and US CPI histories still require the repository Actions secret FRED_API_KEY before a real-data replay can be completed. It also omits policy-rate differentials, real yields, GDP/activity, labour-market conditions, current accounts, energy shocks, risk sentiment, central-bank communication and regime-break models. These should be added as independent challengers and retained only if they improve true out-of-sample performance over both benchmarks without leakage.

Before any branch integration, inspect all branches and select either accuracy-first-v4.4 or v6-development as the destination. This development branch remains isolated until that review.