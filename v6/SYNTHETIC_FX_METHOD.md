# V6 Synthetic FX reconstruction — method and validation contract

## Purpose and boundaries

This V6 research subsystem receives timestamped BiQuote bid/ask ticks, seeds a bounded recent-history window, reconstructs EUR/USD from three cross-pair paths, constructs a separate DIRECT EUR/USD tick-midpoint candle path, and persists quote-derived candles. It is not proof of an exchange-wide "true" price. The DIRECT path and synthetic routes are reference/research series only; neither is connected to the main V6 forecast features or trading execution. Forecast adoption remains a separate out-of-sample validation gate.

## Bid/ask cross-rate arithmetic

For a direct quote A/B, conversion A -> B uses bid and ask as supplied. For the inverse conversion B -> A:

- bid(B -> A) = 1 / ask(A/B)
- ask(B -> A) = 1 / bid(A/B)

For a route C0 -> C1 -> ... -> Cn, multiply all oriented bid legs to obtain the route bid bound and multiply all oriented ask legs to obtain the route ask bound. Calculate midpoint only after constructing those bounds:

- cross bid = product(leg bids)
- cross ask = product(leg asks)
- cross mid = (cross bid + cross ask) / 2
- relative spread (bps) = 10,000 * (ask - bid) / mid

This side-aware arithmetic is consistent with triangular cross-rate construction. However, the module does not establish that input quotes are firm, executable or simultaneously tradable. A route's bid/ask output is only executable if every component quote has those properties and their market/venue constraints are satisfied. Indicative midpoints alone are not sufficient to establish executable arbitrage.

Initial paths:
- EUR -> GBP -> USD
- EUR -> JPY -> USD
- EUR -> CHF -> USD

## Event-time, synchronization and causality

The first implementation contained a material timestamp defect: it selected the latest available quote for each leg but labelled the reconstructed observation with the oldest component timestamp. If one leg was observed later than another, the composite value could therefore be assigned to a time before all its inputs existed. That is look-ahead leakage. A second timestamp is now retained for receipt/availability time because a provider can deliver a quote after its market-event timestamp.

The corrected rule is:
- Every selected component timestamp must be <= the as-of time.
- Every component must be no older than the configured maximum age relative to as-of.
- The difference between newest and oldest component event timestamps must be within the event-time synchronization skew.
- When local receipt timestamps exist for every leg, their maximum-minus-minimum difference must also be within a separate receipt-time skew limit. This catches same-second provider timestamps whose updates reached the process at materially different times.
- The synthetic market-event timestamp is the **newest** component event timestamp.
- Each input can also carry an available-at/receipt timestamp. A quote is not eligible before its receipt time, even if its event timestamp is earlier. The synthetic available-at timestamp is the latest component receipt time.
- If receipt timestamps are absent, event time is used as a proxy and the output explicitly marks availability timing as unverified. Such data cannot support a fully latency-aware historical backtest.
- If multiple providers publish different quotes for the same pair at the same latest timestamp, the route is rejected as ambiguous rather than choosing by input order.
- Missing, stale or asynchronous legs cause rejection. There is no silent forward-fill or interpolation.
- Source identity and all component timestamps are retained.
- Repeated polling snapshots of unchanged component quotes must not be emitted repeatedly as new synthetic path observations. The candle aggregator rejects duplicate synthetic event timestamps. A future feed adapter must emit quote-state changes once, retain provider sequence/revision identifiers where available, and quarantine late same-event-time revisions instead of silently rewriting a candle.

A production adapter must distinguish provider event timestamps from local receipt timestamps and establish whether the provider timestamps represent quote time, candle time or retrieval time. The core cannot correct inaccurate timestamp semantics. The reusable FXQuoteBook groups by currency pair, sorts once, and uses binary search for latest eligible event observations; it should be built once and reused across historical as-of queries. This avoids rescanning entire quote histories for every candle.

Tsay, *Analysis of Financial Time Series*, 3rd ed., Chapter 5, §5.1 (printed pp. 207–209), explains how nonsynchronous observations can create spurious cross-correlations and apparent lead/lag effects. This is why a component-pair route must be synchronized before returns or forecast features are calculated.

## Route agreement, not automatic blending

Route diagnostics report:
- number of available paths;
- median route midpoint;
- max-minus-min route midpoint in pips;
- median absolute deviation of route log-midpoints, converted approximately to pips;
- maximum route deviation from the log-median;
- whether route bid/ask quote intervals overlap (descriptive, not an execution or arbitrage test);
- event-time and receipt-time synchronization across routes;
- route spread and source signatures;
- an explicit statement that source independence is not inferred from route diversity.

These diagnostics do not manufacture a consensus price. Distinct currency paths may share the same provider, liquidity pool or upstream pricing source. Different routes are not necessarily independent observations. Source provenance must be considered separately from path diversity. A bid/ask interval is only an executable bound if the underlying component quotes are firm, simultaneously available and tradable; this core module does not yet verify those properties. The BIS describes spot FX as decentralized and fragmented across OTC venues and dealer liquidity pools, so there is no single universal consolidated spot price. The 2025 BIS execution-landscape review is relevant to this limitation.

## Synthetic candle construction

Synthetic OHLC is aggregated from the timestamped synthetic quote path. It is never calculated by multiplying component OHLC highs or lows, since those extrema may have occurred at different instants.

These are quote-derived candles, not transaction candles. They do not imply traded volume, a consolidated order book or a unique market-wide price. Spot FX is decentralized and fragmented across dealers and venues; route diversity does not create a universal consolidated tape.

A historical target built from EUR/GBP, GBP/USD, EUR/JPY or USD/JPY shares the lineage of those same component series. It must not be presented as independent ground truth when compared with models or features built from the same inputs. For forecast evaluation, preserve a direct EUR/USD holdout with independently verified source lineage where possible. At a forecast origin T, use only component observations available by T to form predictors; a synthetic target at T+H is an outcome, not a contemporaneous feature. This distinction prevents algebraic reconstruction from being mistaken for predictive skill.

Each candle retains:
- midpoint OHLC;
- bid OHLC and ask OHLC;
- spread OHLC and relative spread;
- log return;
- observation count;
- maximum component age, event-time skew and verified receipt-time skew;
- the latest receipt/availability time and whether all component receipt timestamps were verified;
- route and source signatures;
- explicit incomplete/session-coverage status.

A minimum observation count is not proof of complete coverage. Session boundaries, expected observation frequency, gaps, duplicates and quote arrival delays must be measured by the feed adapter before any candle can be marked complete.

## Volatility diagnostics

For midpoint path m_0,...,m_n, log returns are r_i = ln(m_i / m_{i-1}).

Observed-path realized variance:
RV = sum(r_i^2).

A bipower-variation diagnostic:
BV = (pi / 2) * sum(|r_i| * |r_{i-1}|).

For two component log returns, cross-return variance must retain covariance:
- Product route: Var(r1 + r2) = Var(r1) + Var(r2) + 2 Cov(r1,r2).
- Ratio route: Var(r1 - r2) = Var(r1) + Var(r2) - 2 Cov(r1,r2).

The implementation includes a covariance-aware two-leg propagation helper and rejects covariance values outside the positive-semidefinite bound |Cov| <= sqrt(Var(r1) Var(r2)). This helper propagates supplied estimates; it does not estimate the component covariance. The component return series and variance windows must first be aligned to identical event-time intervals and sampling rules. Assuming zero covariance without testing it can materially misstate synthetic volatility.

For candle open O, high H, low L and close C, the module also reports:
- Parkinson variance: ln(H/L)^2 / (4 ln 2), based on a continuous zero-drift diffusion range model.
- Garman-Klass variance: 0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2, also relying on continuous diffusion and zero-drift assumptions.
- Rogers-Satchell variance: ln(H/C) ln(H/O) + ln(L/C) ln(L/O), designed to accommodate drift under a continuous diffusion model.

These are within-candle range estimators, not annualized volatility forecasts. Their assumptions and sampling sensitivity differ. They must not be averaged blindly or treated as interchangeable with quote-path realized variance. Sparse observations and market microstructure noise can distort high-frequency realized measures; sampling frequency must be validated empirically. Tsay, *Analysis of Financial Time Series*, 3rd ed., Chapter 5, §5.2, describes bid-ask bounce and sampling-frequency effects. Chaboud et al. (Federal Reserve IFDP 905 / BIS Working Paper 249) found that standard realized-volatility estimates for their EUR/USD data tolerated roughly 15–20 second sampling, while a realized-kernel estimator supported finer sampling. Those findings are specific to their data and estimator; they are not a universal sampling rule for our component feeds. We should estimate volatility signature plots for each actual source/path before fixing a sampling frequency.

## Forecasting-app integration policy

Synthetic candles are a candidate data representation, not a forecast improvement by definition. The V6 app must keep direct and synthetic histories side by side and preserve provenance. Forecast features must be computed from data available at each forecast origin.

Evaluation must use:
- rolling-origin chronological evaluation, with no future observations in training (Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, §5.1, pp. 58–59 in the uploaded edition);
- separate evaluation by horizon, timeframe, session and volatility regime;
- point metrics (MAE, RMSE and signed bias) for price/return forecasts;
- probability metrics (Brier score and log loss), reliability bins and calibration curves for directional forecasts;
- prediction-interval empirical coverage, mean width and interval score, plus posterior-predictive checks before trusting simulated price distributions (Gelman et al., *Bayesian Data Analysis*, Chapter 6);
- a horizon-aware purge: if a training target at row t uses a future close at t+H, the target must mature strictly before a validation origin T; the current V6 currency forecaster uses the strict condition t+H < T. The helper therefore removes at least H rows before each test origin;
- purging and embargo where target/label intervals overlap in non-chronological validation schemes (López de Prado, *Advances in Financial Machine Learning*, Chapter 7). In an expanding-window split with no post-test training rows, a separate post-test embargo is not needed; overlapping test blocks still create dependent errors and are marked;
- regime-transition probabilities only where state definitions and transition estimates are fitted on past data and validated out of sample (Ross, *Introduction to Probability Models*, Chapter 4);
- a baseline comparison against the current V6 model and simple random-walk/naive benchmarks.

Brier skill is only reported when a baseline probability fixed using information available at the forecast origin is supplied; the realised prevalence of the scored test sample is not used as an oracle baseline. Reliability-bin ECE is reported as a descriptive calibration diagnostic and must be interpreted with bin counts and sample size. A candle source should only influence forecast probabilities after it demonstrates incremental out-of-sample value and stable calibration. A better-looking chart or lower in-sample error is not evidence.

## Dependency policy

The mathematical module uses only Python's standard library. No new runtime package is required. Pandas and the current V6 data stack remain relevant only when a future provider adapter loads and aligns historical observations. This keeps the arithmetic core lightweight and independently testable.

## Research references

- Ruey S. Tsay, *Analysis of Financial Time Series*, 3rd ed., Chapter 5, §5.1 “Nonsynchronous Trading”, printed pp. 207–209; §5.2 “Bid-Ask Spread” and realized-volatility sampling discussion.
- Rob J. Hyndman and George Athanasopoulos, *Forecasting: Principles and Practice*, uploaded edition, §5.1 “Cross-validation”, pp. 58–59; Chapter 2, §2.6 “Evaluating forecast accuracy”.
- Marcos López de Prado, *Advances in Financial Machine Learning*, Chapter 7, “Cross-Validation in Finance”, including purging and embargoing.
- Chaboud, Chiquoine, Hjalmarsson and Loretan, Federal Reserve IFDP 905 (revised 2009) / BIS Working Paper 249 (2008), “Frequency of Observation and the Estimation of Integrated Volatility in Deep and Liquid Financial Markets”: sampling-frequency recommendations are market- and estimator-specific; their EUR/USD results must not be transferred mechanically to other provider pairs or quote feeds.
- BIS, “The FX trade execution landscape through the prism of the 2025 BIS Triennial Survey” (December 2025): OTC fragmentation and dealer internalisation mean provider quotes are venue-specific observations rather than one consolidated universal price.
- Andrew Gelman et al., *Bayesian Data Analysis*, 3rd ed., Chapter 6, “Model Checking”, especially posterior predictive checking; Chapter 7, information criteria and cross-validation.
- Sheldon M. Ross, *Introduction to Probability Models*, 12th ed., Chapter 4, “Markov Chains”, for conditional transition probabilities and state dependence.
- Fenn, Howison, and others, “The Mirage of Triangular Arbitrage”, for executable bid/ask constraints and the importance of distinguishing indicative from executable prices.
- Hyndman, “Measuring Forecast Accuracy”, for the distinction between genuine out-of-sample forecast errors and in-sample residuals.

These sources motivate the controls; they do not establish that our synthetic candles are more accurate than Twelve Data or Dukascopy. That must be measured.


## BiQuote component-pair ingestion and limitations

The V6 adapter uses BiQuote's public read-only REST tick history and SignalR tick hub:
- REST: `GET https://biquote.io/api/{symbol}/history?count=1000`
- SignalR: `https://biquote.io/hubs/tick`, `Subscribe(string[] symbols)`, `ReceiveTick` events.

Official documentation says REST reads require no API key, history is a recent rolling window capped at 1,000 ticks per symbol, and the history endpoint is oldest-first. The adapter therefore seeds only recent history; it does not claim multi-year historical quote availability. See [BiQuote API documentation](https://biquote.io/docs/).

The stream reports quote timestamps in UTC at whole-second precision. Multiple sampled price updates can share one timestamp second; there are no sequence numbers, and older updates may be dropped under load. The adapter:
- preserves distinct same-second live updates when local receipt timestamps differ;
- collapses same-second REST history records to the last returned record because their sub-second ordering/receipt times are unavailable;
- rejects out-of-order live events from replacing a newer per-symbol state;
- reconnects with exponential backoff and re-seeds from the recent history endpoint after reconnect;
- appends a cross-route observation only when the arriving symbol belongs to that route and all route legs have verified local receipt timestamps;
- records direct EURUSD ticks on a separate `DIRECT` path. Direct EURUSD never enters the GBP/JPY/CHF cross equations;
- sorts candle paths by market-event timestamp, not receipt order. Local receipt time is retained for causal availability and same-event tie-breaking, so network arrival order cannot rewrite candle open/close or the observed return path.

BiQuote's FX tick data reports zero for trade volume/last price. Tick update counts are quote-update counts, not traded volume. The engine does not expose them as volume or use them as a liquidity-volume proxy.

BiQuote OHLC bars are midpoint bars and can include backfilled bars with source-specific differences. The synthetic engine does not multiply BiQuote component OHLC highs/lows; it constructs its own quote path from bid/ask ticks. The live tick stream is sampled, not a consolidated exchange tape.

## Capture, persistence and quality certification

The background capture service is disabled by `V6_SYNTHETIC_STREAM_ENABLED=0`; by default it starts with the V6 staging process. It uses one WebSocket/SignalR connection for the six required pairs, bounded in-memory quote buffers, per-pair raw tick batches and immutable content-addressed snapshots in the existing `v6_source_series_snapshots` archive. No new database table is required.

Series identifiers:
- `BIQUOTE_TICK:{PAIR}` for raw quote observations.
- `SYNTHETIC_EURUSD:{ROUTE}:{TIMEFRAME}` for reconstructed candles.

A completed candle is persisted even when it fails quality certification, with explicit quality reasons. Only candles that pass all configured gates receive `complete=true` and `model_eligible=true`. Initial defaults require minimum unique source-event seconds, bounded first/last quote distance from bucket boundaries, bounded inter-observation gaps, verified receipt times, bounded component age/skew, stable source signatures, and a valid FX session. These are provisional engineering policies, not published universal market thresholds; they must be calibrated from coverage distributions and realised forecast errors for each feed/timeframe. Passing this gate is a provisional research-data policy, not proof of a consolidated or complete market tape.

The Render instance may sleep or restart. Capture gaps are expected in that environment; a restart seeds only from the provider's recent 1,000-tick window. Persisted snapshots survive process restarts, but missing market intervals are not interpolated or fabricated.

## Synthetic probability challenger

The challenger uses certified synthetic features but keeps direct EUR/USD candles as the supervised target:
- direct-only technical/return features form the baseline;
- direct plus exact-time synthetic route returns, spreads and route dispersion form the challenger;
- both models share identical validation origins and matured labels;
- target direction is based on the H-bar future direct close return;
- training rows are allowed only when the H-bar outcome endpoint is strictly before the validation origin;
- test origins are spaced by at least the target horizon to avoid overlapping outcome intervals;
- Brier score, log loss, reliability bins, ECE and HAC diagnostics for paired loss differences are reported.

The current forecast is exposed only as a research challenger probability. The module cannot change main V6 forecast probabilities, promote a model, or enable trading. A single provider family and distinct currency routes do not establish independent market-data sources. The current architecture therefore records source-lineage uncertainty and does not infer independence from route diversity.

The challenger uses candle-close availability timestamps, not candle-open labels: OHLC-derived features are shifted to the bucket close before joining to future direct EUR/USD outcomes. Training labels must mature strictly before each forecast origin, including the current challenger estimate.

## Research and source basis

The implementation follows the methodological distinctions in:
- Tsay, *Analysis of Financial Time Series*, 3rd ed., Chapter 5 §§5.1–5.2 (nonsynchronous observations and bid-ask effects), and Chapter 3's realized-volatility discussion.
- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, §2.6 (forecast accuracy) and §5.1 (time-series cross-validation).
- López de Prado, *Advances in Financial Machine Learning*, Chapter 7 (purging and embargo).
- Gelman et al., *Bayesian Data Analysis*, 3rd ed., §6.3 (posterior predictive checks).
- Ross, *Introduction to Probability Models*, Chapter 4 (Markov chains and state-transition probabilities).

The current model evaluation is a paired research challenger, not evidence that synthetic candles are more accurate than direct feeds. Direct-vs-synthetic reconstruction error and forecast improvement are reported separately.


## Access and permitted use of the BiQuote-derived research data

The detailed candle, direct-comparison and challenger endpoints require the backend-only `V6_SYNTHETIC_API_KEY` header and are disabled with HTTP 503 until that secret is configured. The public status endpoint is sanitized and omits quote prices. Raw tick archive data is not exposed through a public route.

BiQuote's terms permit use of its data within an application and storage for that application, but prohibit redistributing its raw feed, exposing its quotes/OHLC through a public API, bulk data downloads, or presenting a competing market-data service. They also describe the prices as indicative and potentially delayed, incomplete or wrong. The V6 design therefore confines detailed derived observations to an authenticated research surface and must not market them as an independent consolidated price feed. See [BiQuote Terms of Use](https://api.biquote.io/terms.html), last updated 30 September 2026.

The backend key is intended for a trusted server-side application proxy, not embedding in browser JavaScript. Until a secure app-to-backend proxy is configured, those detailed endpoints remain inaccessible to unauthenticated clients.


## Live quote freshness semantics

The capture service separates socket connectivity from source event-time freshness and local receipt-time freshness. A SignalR connection can remain healthy while the provider replays an old cached quote; receipt age alone must never make that old event appear to be a current market price.

- Event age = current UTC time minus the provider's source event timestamp.
- Receipt age = current UTC time minus the local time the process received that message.
- A live-data status is based on event age, not receipt age.
- The status distinguishes disconnected, connected with no quotes seen, connected with stale quote events, mixed quote freshness, and receiving recent market quotes.
- The initial operational event-age threshold is 120 seconds. It is an alarm threshold, not a market-hours classifier or an accuracy claim.
- Route reconstruction independently rejects component observations that exceed the stricter configured age, event-skew and receipt-skew limits.

This prevents a healthy network connection or a newly delivered cached message from being reported as a fresh EUR/USD observation.

## Render free-instance runtime limitation

Render documents that free web services spin down after 15 minutes without inbound traffic. A service can remain active while it receives qualifying inbound HTTP requests or WebSocket messages from clients connected to it. The BiQuote connection in this architecture is initiated outbound by V6, so it must not be assumed to keep the Render web service awake by itself. Capture on the free V6 service is therefore opportunistic while the web service is awake; the frontend should request the app's backend while in use, and gaps on spin-down/restart must be recorded rather than filled with fabricated candles. A continuously running collector requires an always-on runtime or another legitimate inbound activity pattern, subject to Render's plan/usage limits. See [Render free instances](https://render.com/docs/free) and [the February 24, 2026 WebSocket idle-spin-down clarification](https://render.com/changelog/free-web-services-now-remain-active-while-receiving-websocket-messages).


## Current challenger probability freshness

The research challenger separates historical out-of-sample scores from a current probability estimate. It may report historical Brier/log-loss/calibration results from archived data, but it returns no current probability unless:
- the latest direct EUR/USD candle aligns with a certified synthetic feature row at its completed-candle close time;
- the latest direct input close is no older than one hour for M15 or four hours for H1;
- the configured minimum count of matured training labels is available;
- the minimum number of chronological OOS origins has been evaluated.

The M15/H1 age limits are provisional availability cutoffs, not market-session calendars. They only prevent a stale close from being called current. They do not make an old price accurate, nor do they authorise promotion into main V6 forecasts or trading.


Receipt-time quality diagnostics distinguish missing receipt metadata from a measured receipt-time skew violation. Missing metadata is unverified, not evidence that the measured skew exceeded its threshold.


Synthetic candle certification also checks the maximum observed bid/ask spread. The initial configurable ceiling is 5 pips; it is a conservative screening policy, not a universal FX spread or liquidity threshold, and must be calibrated against the actual feed and session.


## Direct BiQuote EUR/USD reference and provider-use boundary

The capture connection subscribes to seven symbols: the six component pairs used by the GBP/JPY/CHF synthetic routes, plus a separate direct EURUSD symbol. The direct EURUSD tick is archived under its own `BIQUOTE_TICK:EURUSD` series and contributes to source-freshness diagnostics; it is never used as an input to the synthetic route equations.

The SignalR direct EURUSD bid/ask stream now also builds a separate `DIRECT` candle series:
- for each tick, the midpoint is calculated from that same tick's bid and ask;
- OHLC is aggregated from the ordered direct quote-event path for M15, H1 and H4;
- the local receipt timestamp is retained separately from the provider event timestamp;
- late ticks are not allowed to reopen a finalized bucket;
- direct candles are coverage-certified but remain `model_eligible=false` and `forecast_feature_eligible=false` until provider lineage and chronological forecast value are demonstrated;
- the series is archived under `SYNTHETIC_EURUSD:DIRECT:{timeframe}` with provider identity `biquote_direct_eurusd_tick_mid_v1`.

The DIRECT candle path is not a synthetic cross and is not a new independent data vendor. Its comparison with BiQuote's own REST OHLC measures internal consistency between two BiQuote products. Comparing it with Twelve Data or Dukascopy is more informative, but still requires matched event/session conventions and does not itself establish which vendor is correct.

A second adapter reads BiQuote's direct EURUSD M15/H1/D1 OHLC endpoint for provider comparison. It:
- excludes `isOpen=true` bars;
- excludes provider-backfilled bars because the documentation warns that their price basis may be bid or last rather than live midpoint;
- independently verifies that each bucket's full interval has elapsed, even if the provider marks it closed;
- preserves tickVolume only as `QuoteUpdates`, never traded volume;
- records rejected/open/backfilled/premature bar counts and its rolling-window scope.

The OHLC endpoint is a rolling window, not a historical archive: current documentation lists 192 M15 and 168 H1 bars. It is therefore a recent direct comparison feed, not the main long-history training database. Raw BiQuote bars/ticks remain inside V6's application storage; the public provider-evidence endpoint redacts BiQuote candle observations and returns only provider status, quality counts and pairwise difference metrics. This follows BiQuote's stated no-redistribution rule.

## Dukascopy historical tick reconstruction

The Dukascopy adapter uses `dukascopy-python` `fetch_ticks` to request timestamped bid/ask ticks in bounded one-day chunks for EUR/USD. For every tick observation at timestamp t:

[
m_t=\frac{bid_t+ask_t}{2}
]

The M15/H1 synthetic-source OHLC is then formed from the ordered midpoint tick path inside each UTC bucket. This is materially different from averaging BID and ASK candle highs/lows: the two sides' extrema may not have occurred at the same timestamps.

The adapter records the tick count, per-candle quote-update count, median observed spread, exact feed versions used and any failed date chunks. Quote-update counts are not trade volume. The source remains historical-only. Feed version 2 is attempted first; version 1 is tried only after an HTTP 403 from version 2, using the documented chart Origin/Referer request headers. If both are denied, the adapter stops rather than repeatedly retrying every day in the lookback window. A seven-day lookback and 5/15-minute M15/H1 cache refresh (5 minutes for M15, 15 minutes for H1) constrain network, CPU and memory use. Dukascopy availability is still determined by actual retrieval, not by successful code integration.

## Provider comparison and runtime policy

The V6 provider comparison runs Twelve Data, Yahoo, Dukascopy and BiQuote direct EUR/USD data independently, plus OANDA only if legitimately configured. It compares completed candles on exact matching UTC candle-open timestamps, never averages provider prices, and records the reference pair selected for the top-level comparison. Each source keeps its own cache/freshness and price-basis metadata. The whole comparison has a 25-second deadline; a slow source is marked timeout while completed sources remain available.

BiQuote direct OHLC is intentionally not a fallback for the public market-candle endpoint: its terms prohibit exposing its raw OHLC/quotes through our public API. Its data is used internally for source comparison, captured inside the app, and represented publicly only by non-raw quality and pairwise-difference diagnostics. Dukascopy and Twelve Data remain separate provider data sources, with their own retrieval status.


## Capture, connection and data-arrival timing

The collector has four distinct milestones. They must not be collapsed into a generic `connected` flag:

1. The HTTP SignalR negotiate request returns a connection token.
2. The WebSocket opens and the SignalR JSON handshake completes.
3. The client sends the `Subscribe` invocation for the seven symbols. An invocation-completion frame (type 3) is recorded as an acknowledgement when the provider returns one; otherwise state remains `subscribe_request_sent_unconfirmed`.
4. A `ReceiveTick` event proves that a price message has actually arrived. Only then does the state become `receiving_ticks`.

SignalR JSON messages end with the actual U+001E record-separator character. Application-level type-6 pings are sent every 15 seconds. Incoming server type-6 pings and every received WebSocket message are counted separately. If no server message is received for 60 seconds, the client closes and reconnects with exponential backoff from 5 seconds, doubling to a 120-second ceiling. A type-7 close frame or an explicit Subscribe invocation error is treated as a connection failure, not as a successful subscription.

History seeding runs for the seven symbols with at most three concurrent requests, up to 1,000 recent observations per symbol. The worker measures each source request duration from inside the worker (excluding executor queue wait) and records start/finish timestamps, observation count, first/last event time and source scope. The entire history-seed duration is measured separately from WebSocket negotiate/handshake/subscribe setup duration.

These clocks are different:
- `request_duration_ms`: time spent making a provider request;
- `cache_age_seconds`: how old the cached provider response is;
- `source_data_age_seconds`: how old the newest completed candle is at comparison time;
- `event_to_receipt_offset_ms`: difference between source event timestamp and local receipt time. This is not a one-way network RTT because provider timestamps have only one-second resolution and provider clock offset is not independently calibrated;
- ping interval and last server-message age: transport-health diagnostics, not proof that fresh market prices are arriving.

A healthy WebSocket with a stale quote is `connected_but_no_fresh_live_quotes`, not a live price feed. Fresh live status requires both event age and local receipt age to be within the freshness policy. REST-seeded history is explicitly unverified for local availability and is never counted as a live tick.

Render's free web-service suspension is a separate operational constraint. The V6 process can stop after the platform's idle window when there is no qualifying inbound activity; the outbound BiQuote socket must not be assumed to keep the Render service awake. A platform `/health` probe is not a market-data request and must not be counted as a tick or provider fetch. Collector gaps across sleep/restart are recorded, never filled with fabricated prices.

## Alpha Vantage and D1 comparison

Alpha Vantage is included only through its `FX_DAILY` endpoint. The free intraday FX endpoint is not assumed available. Its daily response date is a provider calendar-date label; the adapter stores the label as a UTC-normalised index for deterministic date matching and records that this is not proof of the provider's actual session-open instant. The D1 comparison therefore reports price differences on matching provider date labels and retains the session-boundary caveat. It must not silently imply that Alpha Vantage's daily OHLC high/low were sampled over the same session window as Twelve Data, BiQuote or an MT5 broker.

The D1 source set is Twelve Data, Alpha Vantage FX_DAILY when configured, BiQuote recent-history D1 bars and Yahoo Finance where available. Dukascopy is deliberately absent from D1 because its current adapter supports only historical M15/H1 tick aggregation. Daily source integrity is assessed separately from intraday integrity.

The provider-evidence API accepts `M15`, `H1` and `D1`. Alpha Vantage's raw daily observations are not subject to BiQuote's redaction rule; BiQuote raw observations remain persisted internally and redacted from this public comparison response. The API key is read only from the server environment and is never returned or logged.

## Provider integrity, price agreement and forecast accuracy

These are separate measurements:
- **Integrity:** timestamp validity, completed-bucket status, OHLC envelope, duplicates, missing intervals, freshness, session inclusion, source-cache age and data semantics.
- **Agreement:** pairwise differences on the same timestamp/date labels. Agreement does not prove correctness because feeds can share liquidity venues, upstream aggregators or session conventions.
- **Forecast accuracy:** incremental performance on later unseen outcomes. A feed should influence forecast features only after it improves chronological out-of-sample loss against the same benchmark and target series.

BiQuote's six cross-pair legs are not six independent vendors. They originate from one BiQuote connection/provider family. GBP, JPY and CHF paths are alternative mathematical reconstructions, not three new independent price sources. Archive lineage for BiQuote therefore remains `unknown` unless its upstream quote lineage can be independently verified.

The data-source promotion gate uses completed-candle exact date/time alignment and reports pairwise signed bias, mean absolute difference, median absolute difference, 90th-percentile absolute difference and maximum divergence in pips. For the model-level assessment, evaluate the direct and synthetic candidates against untouched later target candles using Brier score/skill for directional probabilities, CRPS for distributions, pinball loss for quantiles, empirical prediction-interval coverage and QLIKE for volatility. A 90% interval should be checked for approximately 90% empirical coverage across multiple chronological windows; low-width intervals alone are not better if they under-cover. The feature/source choice must use purged chronological walk-forward validation, a separate calibration block and an untouched final test block. Do not select or calibrate on the same observations used for the reported final score.

The initial provider deviation thresholds (M15 0.5 pips, H1 1 pip, D1 2 pips) are diagnostics only, not truth tolerances or universal market-quality standards. They flag disagreement; they do not automatically reject either provider or declare the smaller deviation more accurate.
