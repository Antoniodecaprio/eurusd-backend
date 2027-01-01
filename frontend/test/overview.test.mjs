import test from 'node:test';
import assert from 'node:assert/strict';
import { forecastView, latestByHorizon, liveQuotes, sessionLabel, trackRecord } from '../src/overview/data.ts';

const now = Date.parse('2027-01-04T10:00:10Z');
const quote = (time) => ({ status: 'available', mid: 1.05, bid: 1.0499, ask: 1.0501, spread_pips: 2, event_timestamp_utc: time });

test('old or missing quotes are never shown as live', () => {
  const body = { synthetic_routes: { GBP: quote('2027-01-04T10:00:05Z'), JPY: quote('2027-01-04T09:00:00Z'), CHF: { status: 'unavailable' } } };
  assert.deepEqual(liveQuotes(body, now).map((q) => q.route), ['GBP']);
  assert.deepEqual(liveQuotes(null, now), []);
});

test('holiday and weekend closures are named', () => {
  assert.equal(sessionLabel('closed_holiday').text, 'Closed for holiday');
  assert.equal(sessionLabel('closed_weekend').closed, true);
  assert.equal(sessionLabel('open').closed, false);
});

test('newest forecast per horizon, flagged when made on closed-market data', () => {
  const record = (id, issued, horizon) => ({ id, issued_at: issued, horizon_bars: horizon, spot: 1.05, payload: {
    data: { quality: { ready: false, stale: true, reasons: ['fx_market_closed'] } },
    supplementary_models: { BMA: { status: 'available', median: 1.051, interval_90: { lower: 1.04, upper: 1.06 }, probability_up: 0.4 } },
  } });
  const latest = latestByHorizon([record('a', '2027-01-01T00:00:00Z', 24), record('b', '2027-01-01T06:00:00Z', 24), record('c', '2027-01-01T06:00:00Z', 72)], 24);
  assert.equal(latest.id, 'b');
  const view = forecastView(latest);
  assert.equal(view.median, 1.051);
  assert.equal(view.marketClosed, true);
});

test('no accuracy figure is shown without scored forecasts', () => {
  assert.equal(trackRecord({ leaderboard: { BMA: { n: 0 } } }).error, null);
  assert.equal(trackRecord({ leaderboard: { BMA: { n: 2, mae_pips: 20 } } }).enough, false);
});
