# Custom EUR/USD chart (V6)

A canvas chart written for this app. **No charting library, no widget, no iframe, no third-party logo.**
Tested with made-up data against a copy of `v6-cloudflare-frontend` at commit 4796db1. Not yet run against the live backend.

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
Candle   { time: string; open: number; high: number; low: number; close: number; ticks?: number; spread?: number; complete?: boolean }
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
- Hover or tap: date, time, open, high, low, close, move, tick count, spread.
- Drag to pan; wheel or pinch to zoom; arrow keys and + / - on a keyboard; Latest.
- M15, H1, H4, D1; five candle sources; live ticks with bid and ask lines.
- EMA 20/50/200, Bollinger, support and resistance, sessions, RSI, MACD, ATR, ticks per candle.
- Drawing: level, trend line, box, measure; Undo, Clear. Drawings are saved in the browser.
- Replay slider and Step, Big chart, one-column phone layout.

## Things to know
- Indicators and the likely range are calculated in the browser from the candles shown, so they can differ slightly from server values.
- The range is not one of your server models. It needs at least 150 closed candles, and 30 past tests before it gives a verdict.
- A currency source shows "no candles yet" until the backend's quote capture has saved some.
- Live ticks are a 2-second check of `/v6/synthetic-fx/live`, not a push stream.
- The saved server forecast gives the end of its horizon only (orange marker; zoom out to see it).
- Weekends are skipped for future times; holidays are not.
- The calendar card appears only if your adapter supplies events; the V6 adapter supplies none.

## Licence and attribution
The chart code is custom and needs no attribution. It uses React (MIT). The rest of your app keeps `lucide-react` (ISC). Build tools: Vite (MIT), TypeScript (Apache-2.0), Wrangler (MIT or Apache-2.0). Rights to show market data depend on your data provider's terms, not on this code.
