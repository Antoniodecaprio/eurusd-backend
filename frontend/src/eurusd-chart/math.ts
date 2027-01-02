import type { Candle, Tick, Timeframe } from './types';
const SECONDS: Record<Timeframe, number> = { M15: 900, H1: 3600, H4: 14400, D1: 86400 };

export const PIP = 0.0001;
export const HORIZON: Record<Timeframe, number> = { M15: 32, H1: 24, H4: 18, D1: 10 };
export const MIN_HISTORY = 150;
const hourOf = (time: string) => new Date(time).getUTCHours();
const marketOpen = (ms: number) => { const d = new Date(ms).getUTCDay(), h = new Date(ms).getUTCHours(); return !(d === 6 || (d === 5 && h >= 22) || (d === 0 && h < 22)); };

export function futureTimes(last: string, tf: Timeframe, n: number): string[] {
  const out: string[] = []; let t = Date.parse(last);
  while (out.length < n) {
    t += SECONDS[tf] * 1000;
    const day = new Date(t).getUTCDay();
    if (tf === 'D1' ? day > 0 && day < 6 : marketOpen(t)) out.push(new Date(t).toISOString());
  }
  return out;
}

/** Folds a live quote into the candle list. Returns a new array. */
export function applyTick(candles: Candle[], tick: Tick, tf: Timeframe): Candle[] {
  const bucket = Math.floor(Date.parse(tick.time) / (SECONDS[tf] * 1000)) * SECONDS[tf] * 1000;
  const last = candles[candles.length - 1];
  if (!last || !Number.isFinite(bucket) || bucket < Date.parse(last.time)) return candles;
  const hasBidAsk = Number.isFinite(tick.bid) && Number.isFinite(tick.ask)
    && Number(tick.bid) > 0 && Number(tick.ask) >= Number(tick.bid)
    && Math.abs(((Number(tick.bid) + Number(tick.ask)) / 2) - tick.mid) < 0.0000002;
  const bid = hasBidAsk ? Number(tick.bid) : undefined;
  const ask = hasBidAsk ? Number(tick.ask) : undefined;
  const spread = hasBidAsk ? ask! - bid! : last.spread;
  const m = tick.mid;
  const server = tick.candles?.[tf];
  const seen = server && Date.parse(server.time) === bucket ? server : undefined;
  const updateSide = (value: number | undefined, current?: Candle['bid']) => {
    if (value === undefined) return current;
    return current
      ? { ...current, high: Math.max(current.high, value), low: Math.min(current.low, value), close: value }
      : { open: value, high: value, low: value, close: value };
  };
  if (bucket === Date.parse(last.time)) {
    const newSpread = hasBidAsk ? ask! - bid! : undefined;
    const hasHistoricalSidePath = Boolean(last.bid && last.ask);
    const spreadOHLC = newSpread === undefined || !last.spreadOHLC ? last.spreadOHLC : {
      ...last.spreadOHLC,
      high: Math.max(last.spreadOHLC.high, newSpread),
      low: Math.min(last.spreadOHLC.low, newSpread),
      close: newSpread,
    };
    return [...candles.slice(0, -1), {
      ...last,
      open: seen ? seen.open : last.open,
      close: m,
      high: seen ? Math.max(seen.high, m) : Math.max(last.high, m),
      low: seen ? Math.min(seen.low, m) : Math.min(last.low, m),
      partialSince: seen ? seen.partial_since : last.partialSince,
      continuity: seen ? seen.continuity : last.continuity,
      // Never invent the opening BID/ASK of an already-started historical
      // candle when that side path was not present in the source archive.
      bid: hasHistoricalSidePath ? updateSide(bid, last.bid) : undefined,
      ask: hasHistoricalSidePath ? updateSide(ask, last.ask) : undefined,
      spreadOHLC,
      ticks: (last.ticks ?? 0) + 1, spread, complete: false,
    }];
  }
  const previous = seen?.previous_partial;
  const interruptedPrevious = previous && Date.parse(previous.time) === Date.parse(last.time)
    ? previous : undefined;
  return [
    ...candles.slice(0, -1),
    {
      ...last,
      complete: true,
      partialSince: interruptedPrevious ? interruptedPrevious.partial_since : last.partialSince,
      continuity: interruptedPrevious ? interruptedPrevious.continuity : last.continuity,
    },
    {
      time: new Date(bucket).toISOString(), partialSince: seen?.partial_since,
      continuity: seen?.continuity,
      open: seen?.open ?? m, high: Math.max(m, seen?.high ?? m), low: Math.min(m, seen?.low ?? m), close: m,
      bid: bid !== undefined ? { open: bid, high: bid, low: bid, close: bid } : undefined,
      ask: ask !== undefined ? { open: ask, high: ask, low: ask, close: ask } : undefined,
      spreadOHLC: hasBidAsk ? { open: ask! - bid!, high: ask! - bid!, low: ask! - bid!, close: ask! - bid! } : undefined,
      ticks: 1, spread, complete: false,
    },
  ];
}

const ema = (a: number[], n: number) => { let e = a[0] ?? 0; return a.map((v) => (e += (v - e) * 2 / (n + 1))); };

export function studies(candles: Candle[]) {
  const c = candles.map((x) => x.close);
  const bbUp: number[] = [], bbLo: number[] = [], rsi: number[] = [], atr: number[] = [];
  let gain = 0, loss = 0, range = 0;
  candles.forEach((bar, i) => {
    const w = c.slice(Math.max(0, i - 19), i + 1), mean = w.reduce((a, b) => a + b, 0) / w.length;
    const sd = Math.sqrt(w.reduce((a, b) => a + (b - mean) ** 2, 0) / w.length);
    bbUp.push(mean + 2 * sd); bbLo.push(mean - 2 * sd);
    const d = i ? c[i] - c[i - 1] : 0, k = 1 / Math.min(i + 1, 14);
    gain += (Math.max(d, 0) - gain) * k; loss += (Math.max(-d, 0) - loss) * k;
    rsi.push(gain + loss ? (100 * gain) / (gain + loss) : 50);
    const tr = i ? Math.max(bar.high - bar.low, Math.abs(bar.high - c[i - 1]), Math.abs(bar.low - c[i - 1])) : bar.high - bar.low;
    range += (tr - range) * k; atr.push(range / PIP);
  });
  const fast = ema(c, 12), slow = ema(c, 26), macd = fast.map((v, i) => v - slow[i]), signal = ema(macd, 9);
  return { ema20: ema(c, 20), ema50: ema(c, 50), ema200: ema(c, 200), bbUp, bbLo, rsi, atr, macd: macd.map((v, i) => (v - signal[i]) / PIP) };
}
export type Studies = ReturnType<typeof studies>;

export function swingLevels(candles: Candle[], i: number) {
  const w = candles.slice(Math.max(0, i - 120), i + 1), price = candles[i].close;
  const res: number[] = [], sup: number[] = [];
  for (let k = 5; k < w.length - 5; k++) {
    const near = w.slice(k - 5, k + 6);
    if (w[k].high === Math.max(...near.map((b) => b.high)) && w[k].high > price) res.push(w[k].high);
    if (w[k].low === Math.min(...near.map((b) => b.low)) && w[k].low < price) sup.push(w[k].low);
  }
  return { resistance: res.length ? Math.min(...res) : null, support: sup.length ? Math.max(...sup) : null };
}

/* ---------- likely range ----------
   Recent volatility with the usual hour-of-day pattern removed, rescaled for the hours ahead,
   with widths taken from the errors of earlier forecasts (split-conformal style).
   Only candles up to the forecast origin are used. */
export interface RangePoint { time: string; lower90: number; lower50: number; median: number; upper50: number; upper90: number }

function context(candles: Candle[], tf: Timeframe) {
  const hour = candles.map((b) => hourOf(b.time));
  const ret = candles.map((b, i) => (i ? b.close - candles[i - 1].close : 0));
  // Prefix sums allow each historical forecast origin to get its own past-only
  // hour-of-day volatility profile without rescanning thousands of candles.
  const hourlySum = Array.from({ length: 24 }, () => new Float64Array(candles.length + 1));
  const hourlyCount = Array.from({ length: 24 }, () => new Uint32Array(candles.length + 1));
  const totalSum = new Float64Array(candles.length + 1);
  const totalCount = new Uint32Array(candles.length + 1);
  for (let i = 0; i < candles.length; i++) {
    const h = hour[i], v = ret[i] * ret[i];
    for (let bucket = 0; bucket < 24; bucket++) {
      hourlySum[bucket][i + 1] = hourlySum[bucket][i];
      hourlyCount[bucket][i + 1] = hourlyCount[bucket][i];
    }
    totalSum[i + 1] = totalSum[i] + (i > 0 ? v : 0);
    totalCount[i + 1] = totalCount[i] + (i > 0 ? 1 : 0);
    if (i > 0) { hourlySum[h][i + 1] += v; hourlyCount[h][i + 1] += 1; }
  }
  return { hour, ret, candles, tf, hourlySum, hourlyCount, totalSum, totalCount };
}
type Context = ReturnType<typeof context>;

function profile(x: Context, end: number) {
  if (x.tf === 'D1') return Array<number>(24).fill(1);
  const last = Math.max(1, Math.min(end, x.candles.length - 1));
  const first = Math.max(1, last - 4000);
  const all = x.totalSum[last + 1] - x.totalSum[first];
  const n = x.totalCount[last + 1] - x.totalCount[first];
  return Array.from({ length: 24 }, (_, h) => {
    const sum = x.hourlySum[h][last + 1] - x.hourlySum[h][first];
    const count = x.hourlyCount[h][last + 1] - x.hourlyCount[h][first];
    return count > 5 && n > 0 && all > 0 && sum > 0
      ? Math.sqrt((sum / count) / (all / n))
      : 1;
  });
}
function spread(x: Context, i: number, h: number, prof: number[]) {
  let v = 0, w = 0;
  for (let k = Math.max(1, i - 60); k <= i; k++) { v = 0.94 * v + 0.06 * (x.ret[k] / prof[x.hour[k]]) ** 2; w = 0.94 * w + 0.06; }
  // Forecast the future bar calendar from the origin. Do not inspect actual
  // future candle timestamps (holidays/gaps) when scoring historical origins.
  let ahead = 0;
  for (const t of futureTimes(x.candles[i].time, x.tf, h)) ahead += prof[hourOf(t)] ** 2;
  return Math.max(Math.sqrt((w ? v / w : 0) * ahead), PIP / 10);
}
const quantile = (a: number[], p: number) => { const k = (a.length - 1) * p, f = Math.floor(k); return a[f] + (a[Math.min(f + 1, a.length - 1)] - a[f]) * (k - f); };

function at(x: Context, i: number, h: number, prof: number[]) {
  const z: number[] = [], step = Math.max(1, HORIZON[x.tf] >> 2);
  for (let j = i - h; j > 40 && z.length < 140; j -= step) {
    // Standardise each historical outcome with volatility seasonality known
    // at that historical origin. Using the current origin's profile here
    // would leak future volatility structure into the calibration residuals.
    const historicalProfile = profile(x, j);
    z.push((x.candles[j + h].close - x.candles[j].close) / spread(x, j, h, historicalProfile));
  }
  if (z.length < 20) return null;
  z.sort((a, b) => a - b);
  const s = spread(x, i, h, prof), m = x.candles[i].close;
  return { lower90: m + quantile(z, 0.05) * s, lower50: m + quantile(z, 0.25) * s, median: m, upper50: m + quantile(z, 0.75) * s, upper90: m + quantile(z, 0.95) * s };
}

export function likelyRange(candles: Candle[], tf: Timeframe, i: number): RangePoint[] {
  if (i < MIN_HISTORY - 1) return [];
  const x = context(candles, tf), prof = profile(x, i), H = HORIZON[tf];
  const future = futureTimes(candles[i].time, tf, H), out: RangePoint[] = [];
  for (let h = 1; h <= H; h++) {
    const p = at(x, i, h, prof); if (!p) return [];
    out.push({ ...p, time: i + h < candles.length ? candles[i + h].time : future[h - 1] });
  }
  return out;
}

/** Walk-forward record: how often did the ranges hold, and did a simple trend model beat "no change"? */
export function scorecard(candles: Candle[], tf: Timeframe, ema20: number[]) {
  const x = context(candles, tf), H = HORIZON[tf];
  let n = 0, in50 = 0, in90 = 0, noChange = 0, trend = 0;
  for (let i = candles.length - 1 - H; i >= MIN_HISTORY && n < 120; i -= H) {
    const p = at(x, i, H, profile(x, i)); if (!p) continue;
    const actual = candles[i + H].close; n++;
    if (actual >= p.lower90 && actual <= p.upper90) in90++;
    if (actual >= p.lower50 && actual <= p.upper50) in50++;
    noChange += Math.abs(actual - candles[i].close);
    trend += Math.abs(actual - (candles[i].close + ((ema20[i] - ema20[i - 5]) / 5) * H * 0.5));
  }
  return n ? { n, cover50: in50 / n, cover90: in90 / n, noChange: noChange / n / PIP, trend: trend / n / PIP } : null;
}
