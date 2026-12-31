import test from 'node:test';
import assert from 'node:assert/strict';
import { likelyRange } from '../src/eurusd-chart/math.ts';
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
