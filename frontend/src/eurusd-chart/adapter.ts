import type { Candle, ChartDataAdapter, Forecast, Timeframe, Source } from './types';

type Json = Record<string, any>;
export const SECONDS: Record<Timeframe, number> = { M15: 900, H1: 3600, H4: 14400, D1: 86400 };
const CHART_LIMIT = 5000;

async function getJson(url: string, signal?: AbortSignal): Promise<Json> {
  const res = await fetch(url, { signal, headers: { Accept: 'application/json' } });
  const body = await res.json().catch(() => null);
  if (!res.ok || !body) throw new Error(body?.detail ? String(body.detail) : `The data service replied ${res.status}`);
  return body;
}

function finite(value: unknown): number | undefined {
  if (value === null || value === undefined || value === '') return undefined;
  const n = Number(value);
  return Number.isFinite(n) ? n : undefined;
}

/** Drops incomplete/invalid OHLC, sorts by time and removes duplicate timestamps. */
export function cleanCandles(rows: Json[]): Candle[] {
  const byTime = new Map<number, Candle>();
  for (const r of rows ?? []) {
    if (r.is_complete === false || r.is_forming === true || r.complete === false) continue;
    const t = Date.parse(r.time);
    const [o, h, l, c] = [r.open, r.high, r.low, r.close].map(Number);
    if (!Number.isFinite(t) || ![o, h, l, c].every((v) => Number.isFinite(v) && v > 0)) continue;
    if (h < Math.max(o, c, l) || l > Math.min(o, c, h)) continue;
    const ticks = finite(r.quote_updates ?? r.observation_count ?? r.ticks);
    const spread = finite(r.median_spread ?? r.spread_close ?? r.spread);
    byTime.set(t, {
      time: new Date(t).toISOString(), open: o, high: h, low: l, close: c,
      ticks, spread,
      complete: true,
    });
  }
  return [...byTime.entries()].sort((a, b) => a[0] - b[0]).map(([, candle]) => candle);
}

/**
 * V6 data adapter. The Worker proxy injects V6_SYNTHETIC_API_KEY on protected
 * synthetic paths. The browser never receives that secret.
 */
export function createV6Adapter(base = '/api', forecastHorizon = 72): ChartDataAdapter {
  const routes: Source[] = [
    { id: 'GBP', label: 'GBP cross', note: 'EUR/GBP × GBP/USD' },
    { id: 'JPY', label: 'JPY cross', note: 'EUR/JPY ÷ USD/JPY' },
    { id: 'CHF', label: 'CHF cross', note: 'EUR/CHF ÷ USD/CHF' },
  ];

  return {
    sources: [
      { id: 'currency_derived', label: 'Currency-derived', note: 'BiQuote archive or explicit Dukascopy component-history fallback' },
      { id: 'twelve_data', label: 'Twelve Data', note: 'Provider EUR/USD OHLC' },
      { id: 'dukascopy', label: 'Dukascopy', note: 'Historical EUR/USD BID OHLC' },
    ],
    routes,

    async getCandles(source, tf, signal, route = 'GBP') {
      if (!['currency_derived', 'twelve_data', 'dukascopy'].includes(source)) {
        throw new Error('Unsupported V6 chart source: ' + source);
      }
      const params = new URLSearchParams({
        provider: source,
        timeframe: tf,
        limit: String(CHART_LIMIT),
      });
      if (source === 'currency_derived') params.set('route', route);
      const body = await getJson(`${base}/v6/synthetic-fx/chart-analysis?${params.toString()}`, signal);
      if (body.provider_selection !== source) {
        throw new Error(`Source mismatch: requested ${source}, server returned ${String(body.provider_selection ?? 'unknown')}`);
      }
      const candles = cleanCandles(body.candles);
      if (!candles.length) {
        throw new Error(body.status === 'warming'
          ? `Not enough completed candles from ${body.provider || source} yet.`
          : `No completed candles were returned by ${body.provider || source}.`);
      }
      return candles;
    },

    // Only the BiQuote currency-derived source has a compatible live quote
    // path. Historical Dukascopy bars and Twelve Data candles are not labelled
    // as live ticks, and are never blended with another provider.
    subscribeTicks(source, onTick, onStatus, route = 'GBP') {
      if (source !== 'currency_derived') {
        onStatus(source === 'dukascopy' ? 'Historical Dukascopy candles; no live tick stream' : 'No live tick stream for Twelve Data');
        return () => {};
      }
      let stopped = false, timer = 0, last = '';
      const poll = async () => {
        try {
          const body = await getJson(`${base}/v6/synthetic-fx/live`);
          const quote = body.synthetic_routes?.[route];
          if (stopped) return;
          if (quote?.status === 'available' && Number(quote.mid) > 0 && quote.event_timestamp_utc) {
            onStatus('Live');
            const key = `${quote.event_timestamp_utc}|${quote.mid}`;
            if (key !== last) {
              last = key;
              onTick({ time: quote.event_timestamp_utc, mid: Number(quote.mid), bid: finite(quote.bid), ask: finite(quote.ask) });
            }
          } else onStatus('No fresh quote for ' + route);
        } catch (error) {
          if (!stopped) onStatus(error instanceof Error ? error.message : 'Live quotes unavailable');
        }
        if (!stopped) timer = window.setTimeout(poll, document.hidden ? 15000 : 2000);
      };
      void poll();
      return () => { stopped = true; window.clearTimeout(timer); };
    },

    // This is a separately produced V6 server forecast, not a forecast fitted
    // from the currently selected chart provider. The UI keeps its label clear.
    async getForecast(_source, tf, signal): Promise<Forecast | null> {
      const f = await getJson(`${base}/v6/research/currency-forecast?timeframe=${tf}&horizon_bars=${forecastHorizon}`, signal);
      const lower = finite(f.interval_90?.lower), upper = finite(f.interval_90?.upper), median = finite(f.median);
      const origin = Date.parse(f.cache?.candle_close_at ?? f.issued_at);
      if (f.status !== 'available' || f.stale || !(median && lower && upper) || !Number.isFinite(origin)) return null;
      let timestamp = origin, bars = 0;
      while (bars < forecastHorizon) {
        timestamp += SECONDS[tf] * 1000;
        const date = new Date(timestamp), day = date.getUTCDay(), hour = date.getUTCHours();
        if (!(day === 6 || (day === 5 && hour >= 22) || (day === 0 && hour < 22))) bars++;
      }
      return {
        label: 'V6 saved server forecast (separate model feed)',
        points: [{ time: new Date(timestamp).toISOString(), median, lower90: lower, upper90: upper }],
      };
    },
  };
}
