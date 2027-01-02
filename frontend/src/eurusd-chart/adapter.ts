import type { Candle, CandleOHLC, CandleSeries, ChartDataAdapter, ChartSourceMetadata, Forecast, Timeframe } from './types';

type Json = Record<string, any>;
export const SECONDS: Record<Timeframe, number> = { M15: 900, H1: 3600, H4: 14400, D1: 86400 };

const BIQUOTE_CROSS_PRICE_BASIS = 'biquote_component_cross_mid_with_bid_ask_ohlc';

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
    const readSide = (side: 'bid' | 'ask'): CandleOHLC | undefined => {
      const values = ['open', 'high', 'low', 'close'].map((part) => Number(r[`${side}_${part}`]));
      if (!values.every((value) => Number.isFinite(value) && value > 0)) return undefined;
      const [so, sh, sl, sc] = values;
      if (sh < Math.max(so, sc, sl) || sl > Math.min(so, sc, sh)) return undefined;
      return { open: so, high: sh, low: sl, close: sc };
    };
    const bid = readSide('bid');
    const ask = readSide('ask');
    // Keep BID/ASK together. A one-sided or malformed pair is not presented
    // as a complete synthetic bid/ask history.
    const compatibleSides = bid && ask && (
      ask.open >= bid.open && ask.high >= bid.high &&
      ask.low >= bid.low && ask.close >= bid.close
    );
    const spreadValues = ['open', 'high', 'low', 'close'].map((part) => Number(r[`spread_${part}`]));
    const spreadOHLC = spreadValues.every((value) => Number.isFinite(value) && value >= 0)
      && spreadValues[1] >= Math.max(spreadValues[0], spreadValues[3], spreadValues[2])
      && spreadValues[2] <= Math.min(spreadValues[0], spreadValues[3], spreadValues[1])
      ? { open: spreadValues[0], high: spreadValues[1], low: spreadValues[2], close: spreadValues[3] }
      : undefined;
    const ticks = Number(r.quote_updates ?? r.observation_count ?? r.ticks);
    const spread = Number(r.spread_close ?? r.spread);
    byTime.set(t, {
      time: new Date(t).toISOString(), open: o, high: h, low: l, close: c,
      bid: compatibleSides ? bid : undefined,
      ask: compatibleSides ? ask : undefined,
      spreadOHLC: compatibleSides ? spreadOHLC : undefined,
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
      { id: 'currency_derived', label: 'Currency-derived candles', note: 'Choose BiQuote quote-built candles or separately archived component BID history' },
      { id: 'twelve_data', label: 'Twelve Data', note: 'Provider EUR/USD OHLC' },
      { id: 'dukascopy', label: 'Dukascopy', note: 'Historical EUR/USD BID OHLC' },
    ],
    routes,

    async getCandles(source, tf, signal, route = 'GBP', historyMode = 'biquote') {
      if (!['currency_derived', 'twelve_data', 'dukascopy'].includes(source)) {
        throw new Error('Unsupported V6 chart source: ' + source);
      }
      const params = new URLSearchParams({
        provider: source,
        timeframe: tf,
        limit: '5000',
      });
      if (source === 'currency_derived') {
        params.set('route', route);
        params.set('history_mode', historyMode);
      }
      const body = await getJson(`${base}/v6/synthetic-fx/chart-analysis?${params.toString()}`, signal);
      if (body.provider_selection !== source) {
        throw new Error(`Source mismatch: requested ${source}, server returned ${String(body.provider_selection ?? 'unknown')}`);
      }
      if (body.timeframe !== tf) {
        throw new Error(`Timeframe mismatch: requested ${tf}, server returned ${String(body.timeframe ?? 'unknown')}`);
      }
      const expectedFamily = source === 'currency_derived'
        ? (historyMode === 'biquote' ? 'currency_derived_biquote' : 'currency_derived_dukascopy_components')
        : source;
      if (body.provider_family !== expectedFamily) {
        throw new Error(`Provider-family mismatch: requested ${expectedFamily}, server returned ${String(body.provider_family ?? 'unknown')}`);
      }
      if (source === 'currency_derived' && body.history_mode !== historyMode) {
        throw new Error(`History-mode mismatch: requested ${historyMode}, server returned ${String(body.history_mode ?? 'unknown')}`);
      }
      if (source === 'currency_derived' && body.route !== route) {
        throw new Error(`Route mismatch: requested ${route}, server returned ${String(body.route ?? 'unknown')}`);
      }
      const expectedPriceBasis = source === 'currency_derived'
        ? (historyMode === 'biquote'
          ? BIQUOTE_CROSS_PRICE_BASIS
          : 'dukascopy_component_bid_ohlc_derived_envelope_not_tick_midpoint')
        : undefined;
      if (expectedPriceBasis && body.price_basis !== expectedPriceBasis) {
        throw new Error(`Price-basis mismatch for ${historyMode}: ${String(body.price_basis ?? 'unknown')}`);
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
        history_mode: body.history_mode,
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
        chart_range_forecast: body.chart_range_forecast,
        data: body.data,
      };
      return candles;
    },

    // Live quote updates may only modify the matching BiQuote quote-built series.
    // Component BID-OHLC history is a distinct archive and never accepts BiQuote ticks.
    subscribeTicks(source, onTick, onStatus, route = 'GBP', metadata?: ChartSourceMetadata) {
      if (source === 'twelve_data') {
        let stopped = false, timer = 0, requestId = 0, last = '';
        let activeRequest: AbortController | null = null;
        const poll = async () => {
          if (stopped || document.hidden) return;
          const id = ++requestId;
          const controller = new AbortController();
          activeRequest = controller;
          try {
            const body = await getJson(base + '/v6/live/twelvedata', controller.signal);
            if (stopped || document.hidden || id !== requestId) return;
            const price = Number(body.price);
            const ageSeconds = Number(body.age_seconds);
            const ageText = Number.isFinite(ageSeconds)
              ? (ageSeconds < 60 ? Math.round(ageSeconds) + ' s ago' : Math.round(ageSeconds / 60) + ' min ago')
              : 'age unknown';
            const closed = String(body.market_session_status ?? '').startsWith('closed');
            const where = closed ? ' outside normal spot-FX hours; display/research only' : '';
            const connection = String(body.connection ?? 'unknown');
            const currentFreshPrice = connection === 'subscribed'
              && body.fresh === true
              && body.price_received_on_connection === true
              && price > 0
              && Boolean(body.event_time_utc);

            if (currentFreshPrice) {
              onStatus('Live Twelve Data price, ' + ageText + where);
              const key = String(body.stream_generation ?? 0) + '|' + body.event_time_utc + '|' + body.price;
              if (key !== last) {
                last = key;
                onTick({
                  time: body.event_time_utc,
                  mid: price,
                  providerFamily: 'twelve_data',
                  candles: body.candles,
                });
              }
            } else if (connection === 'subscription_refused') {
              onStatus('Twelve Data refused the EUR/USD subscription' + where);
            } else if (connection === 'not_configured') {
              onStatus('Twelve Data key is not configured on the server');
            } else if (connection === 'dependency_missing') {
              onStatus('Live feed unavailable: server WebSocket dependency is missing');
            } else if (connection === 'reconnecting') {
              onStatus('Reconnecting to Twelve Data; last quote ' + ageText + where);
            } else if (price > 0 && body.event_time_utc) {
              onStatus(connection + '; waiting for a fresh quote on this connection; last quote ' + ageText + where);
            } else {
              onStatus(connection === 'subscribing'
                ? 'Twelve Data connected; awaiting subscription and first price'
                : connection === 'connecting'
                  ? 'Connecting to Twelve Data'
                  : 'Waiting for the first Twelve Data price' + where);
            }
          } catch (error) {
            if (!stopped && !document.hidden && id === requestId && !controller.signal.aborted) {
              onStatus(error instanceof Error ? error.message : 'Live price unavailable');
            }
          } finally {
            if (activeRequest === controller) activeRequest = null;
            if (!stopped && !document.hidden && id === requestId) {
              timer = window.setTimeout(poll, 2000);
            }
          }
        };
        const onVisibilityChange = () => {
          window.clearTimeout(timer);
          if (document.hidden) {
            requestId += 1;
            activeRequest?.abort();
            activeRequest = null;
          } else {
            void poll();
          }
        };
        document.addEventListener('visibilitychange', onVisibilityChange);
        if (!document.hidden) void poll();
        return () => {
          stopped = true;
          requestId += 1;
          window.clearTimeout(timer);
          activeRequest?.abort();
          document.removeEventListener('visibilitychange', onVisibilityChange);
        };
      }
      if (source !== 'currency_derived') {
        onStatus('Dukascopy history only; no live tick stream');
        return () => {};
      }
      if (
        metadata?.provider_family !== 'currency_derived_biquote' ||
        metadata?.route !== route ||
        metadata?.price_basis !== BIQUOTE_CROSS_PRICE_BASIS
      ) {
        onStatus('Live BiQuote quotes are not compatible with this historical component-BID series');
        return () => {};
      }
      let stopped = false, timer = 0, last = '';
      const poll = async () => {
        try {
          const body = await getJson(`${base}/v6/synthetic-fx/live`);
          const q = body.synthetic_routes?.[route];
          if (stopped) return;
          const compatible = q?.status === 'available'
            && q?.provider_family === 'biquote'
            && q?.route === route
            && q?.price_basis === BIQUOTE_CROSS_PRICE_BASIS
            && Number(q.mid) > 0 && Number(q.bid) > 0 && Number(q.ask) >= Number(q.bid)
            && q.event_timestamp_utc;
          if (compatible) {
            onStatus('Live BiQuote synthetic route ' + route);
            const key = `${q.event_timestamp_utc}|${q.bid}|${q.ask}`;
            if (key !== last) {
              last = key;
              onTick({
                time: q.event_timestamp_utc,
                mid: Number(q.mid),
                bid: Number(q.bid),
                ask: Number(q.ask),
                providerFamily: 'biquote',
                route,
                priceBasis: BIQUOTE_CROSS_PRICE_BASIS,
              });
            }
          } else onStatus('No fresh compatible BiQuote route quote for ' + route);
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
