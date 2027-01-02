import test from 'node:test';
import assert from 'node:assert/strict';
import { applyTick, likelyRange } from '../src/eurusd-chart/math.ts';
import { cleanCandles, createV6Adapter } from '../src/eurusd-chart/adapter.ts';
import { buildChartStudies, hasSeries } from '../src/eurusd-chart/extendedStudies.ts';

function makeCandles(count) {
  const start = Date.UTC(2024, 0, 1, 0, 0, 0);
  let price = 1.08;
  return Array.from({ length: count }, (_, i) => {
    const close = price + 0.00012 * Math.sin(i / 7) + 0.00003 * Math.cos(i / 13);
    const row = {
      time: new Date(start + i * 3600_000).toISOString(),
      open: price,
      high: Math.max(price, close) + 0.00008,
      low: Math.min(price, close) - 0.00007,
      close,
      complete: true,
    };
    price = close;
    return row;
  });
}

test('replayed range at a historical origin is invariant to all later candles', () => {
  const candles = makeCandles(900);
  const origin = 520;
  const expected = likelyRange(candles.slice(0, origin + 1), 'H1', origin);
  const alteredFuture = candles.map((candle, index) => index <= origin ? candle : ({
    ...candle,
    open: candle.open + 0.035,
    high: candle.high + 0.08,
    low: Math.max(0.1, candle.low - 0.07),
    close: candle.close - 0.04,
    // Deliberately alter future bar timestamps too: the replay cannot use
    // future market-session gaps or prices in its historical volatility profile.
    time: new Date(Date.parse(candle.time) + 2 * 3600_000).toISOString(),
  }));
  const actual = likelyRange(alteredFuture, 'H1', origin);
  const values = (rows) => rows.map(({ lower90, lower50, median, upper50, upper90 }) =>
    [lower90, lower50, median, upper50, upper90]);
  assert.deepEqual(values(actual), values(expected));
});

test('canonical V6 ATR and MACD histogram are converted to pips exactly once', () => {
  const candles = makeCandles(80);
  const rows = candles.map((candle) => ({
    time: candle.time,
    ema20: 1.081,
    ema50: 1.080,
    ema200: 1.079,
    macd_histogram: 0.0002,
    macd: 0.0003,
    macd_signal: 0.0001,
    atr14: 0.0012,
    rsi14: 58,
    rolling_vwap24: null,
  }));
  const result = buildChartStudies(candles, rows);
  assert.equal(result.macd.at(-1), 2);
  assert.ok(Math.abs(result.atr.at(-1) - 12) < 1e-9);
  assert.equal(result.ema20.at(-1), 1.081);
  assert.equal(result.macdLine.at(-1), 0.0003);
  assert.equal(result.macdSignal.at(-1), 0.0001);
  assert.equal(result.rsi.at(-1), 58);
  assert.equal(hasSeries(result.vwap24), false);
});

test('no provider volume means no rolling VWAP series', () => {
  const candles = makeCandles(80);
  const rows = candles.map((candle) => ({ time: candle.time, ema20: 1.08, rolling_vwap24: null }));
  const result = buildChartStudies(candles, rows);
  assert.equal(hasSeries(result.vwap24), false);
  assert.ok(result.vwap24.every((value) => Number.isNaN(value)));
});


test('currency-derived adapter preserves synthetic BID ASK and spread OHLC without inventing sides', () => {
  const rows = cleanCandles([{
    time: '2026-12-30T08:00:00Z',
    open: 1.08, high: 1.081, low: 1.079, close: 1.0805,
    bid_open: 1.0799, bid_high: 1.0809, bid_low: 1.0789, bid_close: 1.0804,
    ask_open: 1.0801, ask_high: 1.0811, ask_low: 1.0791, ask_close: 1.0806,
    spread_open: 0.0002, spread_high: 0.0002, spread_low: 0.0002, spread_close: 0.0002,
    observation_count: 30, is_complete: true,
  }, {
    time: '2026-12-30T09:00:00Z',
    open: 1.08, high: 1.081, low: 1.079, close: 1.0805,
    is_complete: true,
  }]);
  assert.equal(rows.length, 2);
  assert.deepEqual(rows[0].bid, { open: 1.0799, high: 1.0809, low: 1.0789, close: 1.0804 });
  assert.deepEqual(rows[0].ask, { open: 1.0801, high: 1.0811, low: 1.0791, close: 1.0806 });
  assert.equal(rows[0].spread, 0.0002);
  assert.deepEqual(rows[0].spreadOHLC, { open: 0.0002, high: 0.0002, low: 0.0002, close: 0.0002 });
  assert.equal(rows[1].bid, undefined);
  assert.equal(rows[1].ask, undefined);
});

test('compatible live BiQuote quote updates midpoint, BID, ASK and spread OHLC together', () => {
  const initial = [{
    time: '2026-12-30T08:00:00Z',
    open: 1.08, high: 1.08, low: 1.08, close: 1.08,
    bid: { open: 1.0799, high: 1.0799, low: 1.0799, close: 1.0799 },
    ask: { open: 1.0801, high: 1.0801, low: 1.0801, close: 1.0801 },
    spread: 0.0002,
    spreadOHLC: { open: 0.0002, high: 0.0002, low: 0.0002, close: 0.0002 }, complete: true,
  }];
  const tick = {
    time: '2026-12-30T08:15:00Z', mid: 1.0805, bid: 1.0804, ask: 1.0806,
    providerFamily: 'biquote', route: 'GBP',
    priceBasis: 'biquote_component_cross_mid_with_bid_ask_ohlc',
  };
  const updated = applyTick(initial, tick, 'H1');
  assert.equal(updated.at(-1).close, 1.0805);
  assert.equal(updated.at(-1).bid.close, 1.0804);
  assert.equal(updated.at(-1).ask.close, 1.0806);
  assert.ok(Math.abs(updated.at(-1).spread - 0.0002) < 1e-12);
  assert.ok(Object.values(updated.at(-1).spreadOHLC).every((value) => Math.abs(value - 0.0002) < 1e-12));
  assert.equal(updated.at(-1).complete, false);
});

test('new compatible live quote bucket starts with paired BID ASK OHLC', () => {
  const initial = [{
    time: '2026-12-30T08:00:00Z',
    open: 1.08, high: 1.08, low: 1.08, close: 1.08,
    bid: { open: 1.0799, high: 1.0799, low: 1.0799, close: 1.0799 },
    ask: { open: 1.0801, high: 1.0801, low: 1.0801, close: 1.0801 },
    complete: true,
  }];
  const tick = {
    time: '2026-12-30T09:00:00Z', mid: 1.0805, bid: 1.0804, ask: 1.0806,
    providerFamily: 'biquote', route: 'GBP',
    priceBasis: 'biquote_component_cross_mid_with_bid_ask_ohlc',
  };
  const updated = applyTick(initial, tick, 'H1');
  assert.equal(updated.length, 2);
  assert.equal(updated[0].complete, true);
  assert.deepEqual(updated[1].bid, { open: 1.0804, high: 1.0804, low: 1.0804, close: 1.0804 });
  assert.deepEqual(updated[1].ask, { open: 1.0806, high: 1.0806, low: 1.0806, close: 1.0806 });
  assert.ok(Object.values(updated[1].spreadOHLC).every((value) => Math.abs(value - 0.0002) < 1e-12));
});


test('currency-derived adapter sends and verifies the selected history construction', async () => {
  const priorFetch = globalThis.fetch;
  let requestUrl = '';
  globalThis.fetch = async (input) => {
    requestUrl = String(input);
    return new Response(JSON.stringify({
      status: 'available',
      provider_selection: 'currency_derived',
      history_mode: 'component_history',
      provider: 'Currency-derived historical cross (Dukascopy component BID OHLC)',
      provider_family: 'currency_derived_dukascopy_components',
      route: 'JPY',
      route_formula: 'EUR/JPY ÷ USD/JPY',
      timeframe: 'H1',
      candles: [{
        time: '2026-12-30T08:00:00Z',
        open: 1.08, high: 1.081, low: 1.079, close: 1.0805,
        is_complete: true,
      }],
      candle_count: 1,
      completed_candle_count: 1,
      quality: { requested_candle_count: 5000, completed_candle_count: 1, model_eligible_candle_count: 0 },
      price_basis: 'dukascopy_component_bid_ohlc_derived_envelope_not_tick_midpoint',
    }), { status: 200, headers: { 'Content-Type': 'application/json' } });
  };
  try {
    const adapter = createV6Adapter('/api');
    const rows = await adapter.getCandles('currency_derived', 'H1', new AbortController().signal, 'JPY', 'component_history');
    const url = new URL(requestUrl, 'https://example.test');
    assert.equal(url.searchParams.get('provider'), 'currency_derived');
    assert.equal(url.searchParams.get('route'), 'JPY');
    assert.equal(url.searchParams.get('history_mode'), 'component_history');
    assert.equal(rows.length, 1);
    assert.equal(rows.metadata.history_mode, 'component_history');
    assert.equal(rows.metadata.provider_family, 'currency_derived_dukascopy_components');
  } finally {
    globalThis.fetch = priorFetch;
  }
});

test('component BID history refuses BiQuote live polling before requesting a quote', () => {
  const priorFetch = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = async () => { calls += 1; throw new Error('should not fetch live quotes'); };
  try {
    const adapter = createV6Adapter('/api');
    const statuses = [];
    adapter.subscribeTicks('currency_derived', () => {}, (status) => statuses.push(status), 'GBP', {
      provider_family: 'currency_derived_dukascopy_components',
      price_basis: 'dukascopy_component_bid_ohlc_derived_envelope_not_tick_midpoint',
    });
    assert.equal(calls, 0);
    assert.equal(statuses.length, 1);
    assert.match(statuses[0], /not compatible/i);
  } finally {
    globalThis.fetch = priorFetch;
  }
});


test('live quote does not invent historical BID ASK opens for a candle without side history', () => {
  const initial = [{
    time: '2026-12-30T08:00:00Z',
    open: 1.08, high: 1.08, low: 1.08, close: 1.08,
    complete: true,
  }];
  const tick = {
    time: '2026-12-30T08:15:00Z', mid: 1.0805, bid: 1.0804, ask: 1.0806,
    providerFamily: 'biquote', route: 'GBP',
    priceBasis: 'biquote_component_cross_mid_with_bid_ask_ohlc',
  };
  const updated = applyTick(initial, tick, 'H1');
  assert.equal(updated[0].bid, undefined);
  assert.equal(updated[0].ask, undefined);
  assert.equal(updated[0].spreadOHLC, undefined);
  assert.ok(Math.abs(updated[0].spread - 0.0002) < 1e-12);
});


test('live BiQuote snapshot for a different route cannot update selected route candles', async () => {
  const priorFetch = globalThis.fetch;
  const priorWindow = globalThis.window;
  const priorDocument = globalThis.document;
  let ticks = 0;
  const statuses = [];
  globalThis.window = { setTimeout: () => 1, clearTimeout: () => {} };
  globalThis.document = { hidden: true };
  globalThis.fetch = async () => new Response(JSON.stringify({
    synthetic_routes: {
      GBP: {
        status: 'available',
        provider_family: 'biquote',
        route: 'JPY',
        price_basis: 'biquote_component_cross_mid_with_bid_ask_ohlc',
        mid: 1.08, bid: 1.0799, ask: 1.0801,
        event_timestamp_utc: '2026-12-30T08:00:00Z',
      },
    },
  }), { status: 200, headers: { 'Content-Type': 'application/json' } });
  try {
    const adapter = createV6Adapter('/api');
    const stop = adapter.subscribeTicks('currency_derived', () => { ticks += 1; }, (s) => statuses.push(s), 'GBP', {
      provider_family: 'currency_derived_biquote',
      route: 'GBP',
      price_basis: 'biquote_component_cross_mid_with_bid_ask_ohlc',
    });
    await new Promise((resolve) => globalThis.setImmediate(resolve));
    stop();
    assert.equal(ticks, 0);
    assert.ok(statuses.some((s) => /no fresh compatible/i.test(s)));
  } finally {
    globalThis.fetch = priorFetch;
    if (priorWindow === undefined) delete globalThis.window; else globalThis.window = priorWindow;
    if (priorDocument === undefined) delete globalThis.document; else globalThis.document = priorDocument;
  }
});

test('a server forming candle supplies the open, high and low seen before the page opened', () => {
  const history = [{ time: '2027-01-04T09:00:00.000Z', open: 1.05, high: 1.051, low: 1.049, close: 1.05 }];
  const next = applyTick(history, { time: '2027-01-04T10:20:00Z', mid: 1.0505,
    candles: { H1: { time: '2027-01-04T10:00:00+00:00', open: 1.0501, high: 1.052, low: 1.0498, close: 1.0505 } } }, 'H1');
  assert.deepEqual([next[1].open, next[1].high, next[1].low, next[1].close], [1.0501, 1.052, 1.0498, 1.0505]);
});


test('server forming candle replaces stale local OHLC after a reconnect gap', () => {
  const history = [{
    time: '2027-01-04T10:00:00.000Z',
    open: 1.0500, high: 1.0520, low: 1.0490, close: 1.0510,
    complete: false,
  }];
  const next = applyTick(history, {
    time: '2027-01-04T10:04:00Z',
    mid: 1.0505,
    candles: {
      M15: {
        time: '2027-01-04T10:00:00+00:00',
        open: 1.0505, high: 1.0505, low: 1.0505, close: 1.0505,
        partial_since: '2027-01-04T10:04:00+00:00',
        continuity: 'after_reconnect',
      },
    },
  }, 'M15');
  assert.deepEqual(
    [next[0].open, next[0].high, next[0].low, next[0].close, next[0].partialSince],
    [1.0505, 1.0505, 1.0505, 1.0505, '2027-01-04T10:04:00+00:00'],
  );
});


test('a reconnect crossing a candle boundary marks the previous bar incomplete', () => {
  const history = [{
    time: '2027-01-04T10:00:00.000Z',
    open: 1.0500, high: 1.0520, low: 1.0490, close: 1.0510,
    complete: false,
  }];
  const next = applyTick(history, {
    time: '2027-01-04T10:15:01Z',
    mid: 1.0505,
    candles: {
      M15: {
        time: '2027-01-04T10:15:00+00:00',
        open: 1.0505, high: 1.0505, low: 1.0505, close: 1.0505,
        partial_since: '2027-01-04T10:15:01+00:00',
        continuity: 'after_reconnect',
        previous_partial: {
          time: '2027-01-04T10:00:00+00:00',
          partial_since: '2027-01-04T10:13:00+00:00',
          continuity: 'interrupted_before_close',
        },
      },
    },
  }, 'M15');
  assert.equal(next[0].complete, true);
  assert.equal(next[0].partialSince, '2027-01-04T10:13:00+00:00');
  assert.equal(next[0].continuity, 'interrupted_before_close');
  assert.equal(next[1].partialSince, '2027-01-04T10:15:01+00:00');
});



test('fresh Twelve Data quote reaches the chart adapter without a missing dedupe key', async () => {
  const priorFetch = globalThis.fetch;
  const priorWindow = globalThis.window;
  const priorDocument = globalThis.document;
  const ticks = [];
  const statuses = [];
  globalThis.window = { setTimeout: () => 1, clearTimeout: () => {} };
  globalThis.document = { hidden: false, addEventListener: () => {}, removeEventListener: () => {} };
  globalThis.fetch = async () => new Response(JSON.stringify({
    connection: 'subscribed',
    fresh: true,
    price_received_on_connection: true,
    stream_generation: 7,
    price: 1.05012,
    age_seconds: 2,
    event_time_utc: '2027-01-02T10:00:02Z',
    market_session_status: 'open',
    candles: {
      M15: {
        time: '2027-01-02T10:00:00Z',
        open: 1.05010,
        high: 1.05012,
        low: 1.05010,
        close: 1.05012,
      },
    },
  }), { status: 200, headers: { 'Content-Type': 'application/json' } });
  try {
    const adapter = createV6Adapter('/api');
    const stop = adapter.subscribeTicks(
      'twelve_data',
      (tick) => ticks.push(tick),
      (status) => statuses.push(status),
    );
    await new Promise((resolve) => globalThis.setImmediate(resolve));
    stop();
    assert.equal(ticks.length, 1);
    assert.equal(ticks[0].mid, 1.05012);
    assert.equal(ticks[0].providerFamily, 'twelve_data');
    assert.equal(ticks[0].candles.M15.close, 1.05012);
    assert.ok(statuses.some((status) => /Live Twelve Data price/.test(status)));
  } finally {
    globalThis.fetch = priorFetch;
    if (priorWindow === undefined) delete globalThis.window; else globalThis.window = priorWindow;
    if (priorDocument === undefined) delete globalThis.document; else globalThis.document = priorDocument;
  }
});
