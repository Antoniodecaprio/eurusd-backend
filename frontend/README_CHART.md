# Custom EUR/USD chart (V6)

A canvas chart written for this app. **No charting library, no widget, no iframe, no third-party logo.** The V6 integration uses the current `v6-development` app/API contract; provider history and live quote behaviour are covered by automated tests. Live production visual smoke testing remains separate from build verification.

## Paste this to ChatGPT
> Add the attached files to `frontend/` on branch `v6-cloudflare-frontend`, keeping their paths. Do not rewrite or shorten them. Then run `python3 APP_PATCH.py` inside `frontend/`, then `npm install` and `npm run build`, and fix nothing else. Do not change any Python file. Show me the diff before pushing.

## Files
| File | What it does |
|---|---|
| `src/eurusd-chart/types.ts` | Input schema and the replaceable data adapter interface |
| `src/eurusd-chart/adapter.ts` | Adapter for your V6 backend: candles, live ticks, saved forecast |
| `src/eurusd-chart/math.ts` | Indicators, live-candle building, likely range, scorecard |
| `src/eurusd-chart/render.ts` | Canvas drawing |
| `src/eurusd-chart/EurUsdChart.tsx` | The component: controls, gestures, replay, side cards |
| `src/eurusd-chart/ForecastPathChart.tsx` | Chart for the Forecast screen |
| `src/eurusd-chart/eurusd-chart.css` | All styles and layout, including phone rules |
| `src/eurusd-chart/index.ts` | Exports |
| `worker/index.ts`, `wrangler.jsonc` | Cloudflare proxy that keeps the secret key off the browser |
| `package.json` | Exact versions; the old TradingView-made library is removed |
| `APP_PATCH.py` | Makes the edits to `src/App.tsx` (run once) |

`package.json` no longer lists `lightweight-charts`, so run `APP_PATCH.py` before building. After `npm install`, commit `package-lock.json` too.

## Settings (required for currency-derived candles)
1. **Render** (service `eurusd-v6-staging-keiu`): the variable `V6_SYNTHETIC_API_KEY` must be set to a long random value.
2. **Cloudflare** (Worker `eurusd-v6` > Settings > Variables and Secrets): add a **Secret** with the same name and value.
3. Never put that key in a `VITE_` variable or commit it. For local testing put it in `frontend/.dev.vars` (add that file to `.gitignore`) and run `npm run preview:worker`. Plain `npm run dev` has no proxy, so the chart has no data there.
4. **Protect the site.** With the proxy, anyone who has your site address can read the derived candles, which your backend treats as licensed data. Turn on Cloudflare Access for the Worker so only you can open it.

## Input schema
All times are ISO-8601 in UTC; the chart shows Africa/Kampala (change with the `timeZone` prop).

```ts
Candle   { time: string; open: number; high: number; low: number; close: number; bid?: OHLC; ask?: OHLC; spreadOHLC?: OHLC; ticks?: number; spread?: number; complete?: boolean }
Tick     { time: string; mid: number; bid?: number; ask?: number }
Forecast { label: string; points: { time: string; median: number; lower90: number; upper90: number }[] }
Event    { time: string; title: string }
```
Candle response the V6 adapter reads (placeholders, not prices):
```json
{ "candles": [ { "time": "<UTC ISO>", "open": 0, "high": 0, "low": 0, "close": 0,
                 "observation_count": 0, "spread_close": 0, "is_complete": true } ] }
```

## Using your own data
```tsx
const myAdapter: ChartDataAdapter = {
  sources: [{ id: 'mine', label: 'My candles' }],
  getCandles: async (source, tf, signal) =>
    cleanCandles((await (await fetch(`/my/candles?tf=${tf}`, { signal })).json()).candles),
};
<EurUsdChart adapter={myAdapter} />   // create the adapter outside your component
```
`subscribeTicks`, `getForecast` and `getEvents` are optional. If you use a new backend path, add it to `ALLOWED` in `worker/index.ts`.

## What you can do on the chart
- Hover or tap: date, time, midpoint OHLC, synthetic BID/ASK OHLC and spread OHLC when the selected source actually provides them; provider quote-update counts where supplied.
- Drag to pan; wheel or pinch to zoom; arrow keys and + / - on a keyboard; Latest.
- M15, H1, H4, D1; three V6 providers (currency-derived, Twelve Data and Dukascopy). Currency-derived has GBP/JPY/CHF routes and two explicit constructions: BiQuote synchronized bid/ask quote candles or separately archived Dukascopy component-BID history. Live BiQuote updates are enabled only for the matching BiQuote construction.
- EMA 20/50/200, SMA/WMA, Bollinger, Keltner, Donchian, Parabolic SAR, Ichimoku, support/resistance, sessions, RSI, MACD, ADX, Stochastic, CCI, ATR and source-supplied quote-update counts. VWAP is enabled only when the provider supplies volume with usable semantics.
- Drawing: level, trend line, box, measure; Undo, Clear. Drawings are saved in the browser.
- Replay slider and Step, Big chart, one-column phone layout.

## Things to know
- Completed-candle indicators use the canonical V6 server series. Limited OHLC-only calculations are used for a forming live candle when applicable.
- The range is not one of your server models. It needs at least 150 completed candles and 20 horizon-matched historical outcomes before its coverage score is displayed.
- BiQuote history is never silently substituted by Dukascopy. A short BiQuote archive is shown with its actual returned count. The explicit component-history mode is a separate Dukascopy component-BID envelope, is not synchronized tick-mid history, has no inferred ASK, and is chart/reference-only (zero forecast-model eligibility).
- Live quotes are a two-second check of `/v6/synthetic-fx/live`, not a complete raw tick stream. Per-candle counts are provider-supplied quote/observation updates, not consolidated market trades.
- The chart's likely-range overlay is a separate historical empirical diagnostic, not a server forecast. The saved V6 server forecast is shown separately; the Forecast workspace retains both 50% and 90% simulation bands.
- Weekends are skipped for future times; holidays are not.
- The calendar card appears only if your adapter supplies events; the V6 adapter supplies none.

## Licence and attribution
The chart code is custom and needs no attribution. It uses React (MIT). The rest of your app keeps `lucide-react` (ISC). Build tools: Vite (MIT), TypeScript (Apache-2.0), Wrangler (MIT or Apache-2.0). Rights to show market data depend on your data provider's terms, not on this code.


---

## Integration notes for the current V6 frontend

The archive was authored against an older `v6-cloudflare-frontend` snapshot. The active V6 frontend has moved to `v6-development`, so this integration keeps the current app and its Worker deployment layout instead of rolling back to the older branch.

- The live chart component is the supplied `src/eurusd-chart/` canvas implementation.
- The source selector has three providers: `currency_derived`, `twelve_data`, and `dukascopy`. Currency-derived has a separate GBP/JPY/CHF route selector and an explicit history-construction selector: BiQuote synchronized quote candles or a separately archived Dukascopy component-BID OHLC history.
- The adapter requests up to 5,000 candles from `/v6/synthetic-fx/chart-analysis` and validates both provider and Currency-derived history mode. A short BiQuote archive remains short; it is never automatically substituted by Dukascopy. The component-history mode is an explicit selection, persisted under a separate immutable series ID.
- Live tick polling is enabled only for the BiQuote quote-built mode when provider family, route and price basis match. Component BID-OHLC history cannot be modified by live BiQuote quotes. Twelve Data and native Dukascopy remain historical-candle sources in this chart.
- The current Wrangler entrypoint remains `worker.ts`; the supplied `worker/index.ts` is retained at its archive path but is not the deployed entrypoint. The existing `wrangler.jsonc` keeps its current V6 configuration and routes the chart, live-quote and saved-forecast requests through the active Worker.
- The V6 saved forecast is labelled as a separate server-model feed; it is not represented as having been fitted from the selected chart candles.
- The App patch was validated in CI against a clean copy of the current base `App.tsx`. The actual App integration is already applied in this feature branch.
- The V6 integration makes targeted backend changes to `v6/synthetic_api.py` and `v6/synthetic_archive.py` to isolate BiQuote and component-history series, preserve synthetic BID/ASK/spread OHLC, and remove automatic source substitution. The existing `v6/dukascopy_data.py` component-history builder is reused; it is never used as a hidden fallback.

**Security:** the Worker secret stays server-side and `.dev.vars` is ignored by Git. The Worker proxy does make the allowed chart data readable to anyone who can access the site URL. Cloudflare Access has not been configured by this change; enable it before exposing licensed/derived chart data publicly.


## Extended V6 indicator integration

The current V6 chart endpoint supplies a canonical, time-aligned indicator series produced by the same backend technical-context implementation used by the rest of V6. The canvas uses that canonical series for completed candles. Basic OHLC fallbacks are used only for a live forming candle or an older response schema.

The restored chart studies include EMA, SMA, WMA, Bollinger, Keltner, Donchian, Parabolic SAR, unshifted Ichimoku spans, RSI, MACD line/signal/histogram, ADX with +DI/-DI, Stochastic K/D, CCI and ATR. Rolling VWAP remains unavailable unless the selected provider actually supplies a usable volume field; no synthetic tick count or spot-FX volume is invented.

The historical range scorecard is chronological. Each past residual is standardised using the volatility profile known at that residual's own origin. It uses no later price observations or future candle timestamps to calculate that historical scaling. The scorecard is descriptive and is not a calibrated trading edge.
