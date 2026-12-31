import type { Candle, CandleSeries, ChartDataAdapter, Forecast, Timeframe } from './types';

type Json = Record<string, any>;
export const SECONDS: Record<Timeframe, number> = { M15: 900, H1: 3600, H4: 14400, D1: 86400 };

async function getJson(url: string, signal?: AbortSignal): Promise<Json> {
  const res = await fetch(url, { signal, headers: { Accept: 'application/json' } });
  const body = await res.json().catch(() => null);
  if (!res.ok || !body) throw new Error(body?.detail ? String(body.detail) : `The data service replied ${res.status}`);
  return body;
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
    const ticks = Number(r.quote_updates ?? r.observation_count ?? r.ticks);
    const spread = Number(r.median_spread ?? r.spread_close ?? r.spread);
    byTime.set(t, {
      time: new Date(t).toISOString(), open: o, high: h, low: l, close: c,
      ticks: Number.isFinite(ticks) && ticks > 0 ? ticks : undefined,
      spread: Number.isFinite(spread) && spread >= 0 ? spread : undefined,
      complete: true,
    });
  }
  return [...byTime.entries()].sort((a, b) => a[0] - b[0]).map(([, candle]) => candle);
}

/**
 * EUR/USD V6 backend adapter. The same-origin Worker proxy injects the
 * V6_SYNTHETIC_API_KEY. The key is never included in browser JavaScript.
 */
export function createV6Adapter(base = '/api', forecastHorizon = 72): ChartDataAdapter {
  const routes = [
    { id: 'GBP', label: 'GBP cross', note: 'EUR/GBP × GBP/USD' },
    { id: 'JPY', label: 'JPY cross', note: 'EUR/JPY ÷ USD/JPY' },
    { id: 'CHF', label: 'CHF cross', note: 'EUR/CHF ÷ USD/CHF' },
  ];

  return {
    sources: [
      { id: 'currency_derived', label: 'Currency-derived candles', note: 'BiQuote archive or explicitly labelled component-history fallback' },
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
        limit: '5000',
      });
      if (source === 'currency_derived') params.set('route', route);
      const body = await getJson(`${base}/v6/synthetic-fx/chart-analysis?${params.toString()}`, signal);
      if (body.provider_selection !== source) {
        throw new Error(`Source mismatch: requested ${source}, server returned ${String(body.provider_selection ?? 'unknown')}`);
      }
      const candles = cleanCandles(body.candles) as CandleSeries;
      if (!candles.length) {
        throw new Error(body.status === 'warming'
          ? `Not enough completed candles from ${body.provider || source} yet.`
          : `No completed candles were returned by ${body.provider || source}.`);
      }
      candles.metadata = {
        provider: body.provider,
        provider_family: body.provider_family,
        provider_selection: body.provider_selection,
        route: body.route,
        route_formula: body.route_formula,
        timeframe: body.timeframe,
        candle_count: body.candle_count,
        completed_candle_count: body.completed_candle_count,
        latest_candle_time: body.latest_candle_time,
        oldest_candle_time: body.oldest_candle_time,
        retrieved_at_utc: body.retrieved_at_utc,
        source_fetched_at_utc: body.source_fetched_at_utc,
        source_cache_status: body.source_cache_status,
        source_cache_age_seconds: body.source_cache_age_seconds,
        price_basis: body.price_basis,
        source_independence_status: body.source_independence_status,
        source_semantics: body.source_semantics,
        quality: body.quality,
        indicator_schema_version: body.indicator_schema_version,
        indicator_series: body.indicator_series,
        indicators_latest: body.indicators_latest,
        directional_bias: body.directional_bias,
        momentum: body.momentum,
        trend: body.trend,
        trend_strength: body.trend_strength,
        volatility: body.volatility,
        atr_levels: body.atr_levels,
        structure: body.structure,
        volume_semantics: body.volume_semantics,
        data_quality: body.data_quality,
        data: body.data,
      };
      return candles;
    },

    // Only the currency-derived BiQuote stream has a matching live quote path.
    // Historical Dukascopy BID candles and Twelve Data OHLC are never relabelled
    // as live midpoint ticks or mixed into the selected source.
    subscribeTicks(source, onTick, onStatus, route = 'GBP') {
      if (source !== 'currency_derived') {
        onStatus(source === 'dukascopy' ? 'Dukascopy history only; no live tick stream' : 'No live tick stream for Twelve Data');
        return () => {};
      }
      let stopped = false, timer = 0, last = '';
      const poll = async () => {
        try {
          const body = await getJson(`${base}/v6/synthetic-fx/live`);
          const q = body.synthetic_routes?.[route];
          if (stopped) return;
          if (q?.status === 'available' && Number(q.mid) > 0 && q.event_timestamp_utc) {
            onStatus('Live BiQuote route ' + route);
            const key = `${q.event_timestamp_utc}|${q.mid}`;
            if (key !== last) {
              last = key;
              onTick({ time: q.event_timestamp_utc, mid: Number(q.mid), bid: Number.isFinite(Number(q.bid)) ? Number(q.bid) : undefined, ask: Number.isFinite(Number(q.ask)) ? Number(q.ask) : undefined });
            }
          } else onStatus('No fresh BiQuote for ' + route);
        } catch (error) {
          if (!stopped) onStatus(error instanceof Error ? error.message : 'Live quotes unavailable');
        }
        if (!stopped) timer = window.setTimeout(poll, document.hidden ? 15000 : 2000);
      };
      void poll();
      return () => { stopped = true; window.clearTimeout(timer); };
    },

    // The saved V6 currency forecast is a separate model feed, not a forecast
    // fitted from the selected chart provider. The UI keeps that provenance label.
    async getForecast(_source, tf, signal): Promise<Forecast | null> {
      const f = await getJson(`${base}/v6/research/currency-forecast?timeframe=${tf}&horizon_bars=${forecastHorizon}`, signal);
      const lower = Number(f.interval_90?.lower), upper = Number(f.interval_90?.upper), median = Number(f.median);
      const origin = Date.parse(f.cache?.candle_close_at ?? f.issued_at);
      if (f.status !== 'available' || f.stale || !(median > 0) || !(lower > 0) || !(upper > 0) || !Number.isFinite(origin)) return null;
      let t = origin, n = 0;
      while (n < forecastHorizon) { // count market bars, skipping weekends
        t += SECONDS[tf] * 1000;
        const d = new Date(t).getUTCDay(), h = new Date(t).getUTCHours();
        if (!(d === 6 || (d === 5 && h >= 22) || (d === 0 && h < 22))) n++;
      }
      return { label: 'V6 saved server forecast (separate model feed)', points: [{ time: new Date(t).toISOString(), median, lower90: lower, upper90: upper }] };
    },
  };
}
