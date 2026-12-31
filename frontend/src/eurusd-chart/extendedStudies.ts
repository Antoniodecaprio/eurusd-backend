import type { Candle, ChartIndicatorPoint } from './types';
import { PIP, studies as basicStudies, type Studies } from './math';

export interface ExtendedStudies extends Studies {
  sma20: number[];
  sma50: number[];
  wma20: number[];
  bollingerMiddle: number[];
  keltnerMiddle: number[];
  keltnerUpper: number[];
  keltnerLower: number[];
  donchianUpper: number[];
  donchianLower: number[];
  sar: number[];
  ichimokuTenkan: number[];
  ichimokuKijun: number[];
  ichimokuSpanA: number[];
  ichimokuSpanB: number[];
  vwap24: number[];
  macdLine: number[];
  macdSignal: number[];
  adx14: number[];
  plusDi14: number[];
  minusDi14: number[];
  stochasticK14: number[];
  stochasticD3: number[];
  cci20: number[];
}

const missing = (n: number) => Array<number>(n).fill(Number.NaN);
const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;

function rollingMean(values: number[], period: number): number[] {
  return values.map((_, i) => i + 1 < period ? Number.NaN : mean(values.slice(i - period + 1, i + 1)));
}
function rollingWeightedMean(values: number[], period: number): number[] {
  const weights = Array.from({ length: period }, (_, i) => i + 1), total = weights.reduce((a, b) => a + b, 0);
  return values.map((_, i) => {
    if (i + 1 < period) return Number.NaN;
    return values.slice(i - period + 1, i + 1).reduce((sum, value, j) => sum + value * weights[j], 0) / total;
  });
}
function rollingExtreme(values: number[], period: number, high: boolean): number[] {
  return values.map((_, i) => {
    if (i + 1 < period) return Number.NaN;
    const w = values.slice(i - period + 1, i + 1);
    return high ? Math.max(...w) : Math.min(...w);
  });
}
function ema(values: number[], period: number): number[] {
  let value = values[0] ?? 0;
  return values.map((x) => (value += (x - value) * 2 / (period + 1)));
}
function channelMid(high: number[], low: number[], period: number): number[] {
  const upper = rollingExtreme(high, period, true), lower = rollingExtreme(low, period, false);
  return upper.map((v, i) => Number.isFinite(v) && Number.isFinite(lower[i]) ? (v + lower[i]) / 2 : Number.NaN);
}

/**
 * Prefer the V6 API's canonical chart_analysis series (the same formulas used
 * by the existing Indicators and Research workspaces). Calculate limited
 * OHLC-only fallbacks for the forming live candle and for older API schemas.
 * Missing provider volume is never replaced with synthetic volume.
 */
export function buildChartStudies(candles: Candle[], serverRows: ChartIndicatorPoint[] = []): ExtendedStudies {
  const base = basicStudies(candles);
  const n = candles.length;
  const closes = candles.map((x) => x.close);
  const highs = candles.map((x) => x.high), lows = candles.map((x) => x.low);
  const byTime = new Map<number, ChartIndicatorPoint>();
  for (const row of serverRows) {
    const t = Date.parse(row.time);
    if (Number.isFinite(t)) byTime.set(t, row);
  }

  const server = (key: string, fallback: number[] = missing(n)): number[] => {
    const present = serverRows.some((row) => Object.prototype.hasOwnProperty.call(row, key));
    if (!present) return fallback;
    return candles.map((bar, i) => {
      const row = byTime.get(Date.parse(bar.time));
      const value = row?.[key];
      if (value !== null && value !== undefined && Number.isFinite(Number(value))) return Number(value);
      // A live forming candle is not in the server's completed-candle series.
      if (!row && bar.complete === false && Number.isFinite(fallback[i])) return fallback[i];
      return Number.NaN;
    });
  };

  const fast = ema(closes, 12), slow = ema(closes, 26);
  const macdLineFallback = fast.map((x, i) => x - slow[i]);
  const macdSignalFallback = ema(macdLineFallback, 9);
  const trueRange = candles.map((bar, i) => i
    ? Math.max(bar.high - bar.low, Math.abs(bar.high - closes[i - 1]), Math.abs(bar.low - closes[i - 1]))
    : bar.high - bar.low);
  const trPips = base.atr;
  const mid20 = ema(closes, 20);
  const atrPrice = trPips.map((v) => v * PIP);
  const keltnerMidFallback = mid20;
  const keltnerUpperFallback = mid20.map((v, i) => v + 2 * atrPrice[i]);
  const keltnerLowerFallback = mid20.map((v, i) => v - 2 * atrPrice[i]);
  const ichimokuTenkanFallback = channelMid(highs, lows, 9);
  const ichimokuKijunFallback = channelMid(highs, lows, 26);
  const ichimokuSpanAFallback = ichimokuTenkanFallback.map((v, i) => (v + ichimokuKijunFallback[i]) / 2);
  const ichimokuSpanBFallback = channelMid(highs, lows, 52);

  return {
    ...base,
    ema20: server('ema20', base.ema20),
    ema50: server('ema50', base.ema50),
    ema200: server('ema200', base.ema200),
    rsi: server('rsi14', base.rsi),
    atr: server('atr14', base.atr.map((v) => v / PIP)),
    macd: server('macd_histogram', base.macd.map((v) => v)),
    macdLine: server('macd', macdLineFallback),
    macdSignal: server('macd_signal', macdSignalFallback),
    bbUp: server('bollinger_upper', base.bbUp),
    bbLo: server('bollinger_lower', base.bbLo),
    bollingerMiddle: server('bollinger_middle', rollingMean(closes, 20)),
    sma20: server('sma20', rollingMean(closes, 20)),
    sma50: server('sma50', rollingMean(closes, 50)),
    wma20: server('wma20', rollingWeightedMean(closes, 20)),
    keltnerMiddle: server('keltner_middle', keltnerMidFallback),
    keltnerUpper: server('keltner_upper', keltnerUpperFallback),
    keltnerLower: server('keltner_lower', keltnerLowerFallback),
    donchianUpper: server('donchian_upper', rollingExtreme(highs, 20, true)),
    donchianLower: server('donchian_lower', rollingExtreme(lows, 20, false)),
    sar: server('parabolic_sar'),
    ichimokuTenkan: server('ichimoku_tenkan', ichimokuTenkanFallback),
    ichimokuKijun: server('ichimoku_kijun', ichimokuKijunFallback),
    ichimokuSpanA: server('ichimoku_span_a_unshifted', ichimokuSpanAFallback),
    ichimokuSpanB: server('ichimoku_span_b_unshifted', ichimokuSpanBFallback),
    // VWAP is only plotted when the backend returns the provider's actual volume-based series.
    vwap24: server('rolling_vwap24'),
    adx14: server('adx14'),
    plusDi14: server('plus_di14'),
    minusDi14: server('minus_di14'),
    stochasticK14: server('stochastic_k14'),
    stochasticD3: server('stochastic_d3'),
    cci20: server('cci20'),
  };
}

export function hasSeries(values: number[] | undefined): boolean {
  return Boolean(values?.some((value) => Number.isFinite(value)));
}
