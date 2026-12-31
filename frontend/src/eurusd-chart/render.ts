// Custom canvas renderer. No charting library.
import type { Candle, ChartEvent, Forecast, Timeframe } from './types';
import { futureTimes, PIP, type RangePoint } from './math';
import type { ExtendedStudies } from './extendedStudies';

export interface Toggles { forecast: boolean; bidask: boolean; ema20: boolean; ema50: boolean; ema200: boolean; bollinger: boolean; keltner: boolean; donchian: boolean; sar: boolean; sma: boolean; wma: boolean; ichimoku: boolean; vwap: boolean; levels: boolean; sessions: boolean; rsi: boolean; macd: boolean; atr: boolean; ticks: boolean; adx: boolean; stochastic: boolean; cci: boolean }
export interface Anchor { t: number; p: number }  // time in ms, price
export interface Drawing { kind: 'hline' | 'trend' | 'box' | 'measure'; a: Anchor; b?: Anchor }
export interface View { end: number; bars: number }  // index at the right edge, candles visible
export interface PriceLevel { price: number; title: string; kind: 'support' | 'resistance' | 'pivot' | 'fibonacci' | 'structure' }
export interface Scene {
  candles: Candle[]; tf: Timeframe; timeZone: string; studies: ExtendedStudies; on: Toggles; view: View; origin: number;
  range: RangePoint[]; server: Forecast | null; events: ChartEvent[]; drawings: Drawing[]; pending: Anchor | null;
  cross: { x: number; y: number } | null; levels: { support: number | null; resistance: number | null }; structureLevels: PriceLevel[];
  quote: { bid?: number; ask?: number } | null;
}
export interface Geometry { plotW: number; priceH: number; step: number; indexAt(x: number): number; priceAt(y: number): number; timeAt(index: number): number }

const AXIS_W = 66, AXIS_H = 24;
const formats = new Map<string, Intl.DateTimeFormat>();
export function formatTime(ms: number, timeZone: string, style: 'full' | 'day' | 'clock' | 'date') {
  const key = timeZone + style;
  let f = formats.get(key);
  if (!f) {
    const opt: Intl.DateTimeFormatOptions = style === 'clock' ? { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' }
      : style === 'date' ? { day: 'numeric', month: 'short' }
      : { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', ...(style === 'full' ? { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' } : {}) };
    f = new Intl.DateTimeFormat('en-GB', { timeZone, ...opt }); formats.set(key, f);
  }
  return f.format(ms);
}

export function draw(canvas: HTMLCanvasElement, s: Scene): Geometry | null {
  const W = canvas.clientWidth, H = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
  const g = canvas.getContext('2d');
  if (!g || !W || !H || !s.candles.length) { g?.clearRect(0, 0, canvas.width, canvas.height); return null; }
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const css = getComputedStyle(canvas);
  const color = (name: string) => css.getPropertyValue(`--ec-${name}`).trim();
  const font = `11px ${color('mono') || 'monospace'}`; g.font = font; g.textBaseline = 'middle';

  const hasTickCounts = s.candles.some((b) => Number.isFinite(b.ticks));
  const subs = (['rsi', 'macd', 'atr', 'ticks', 'adx', 'stochastic', 'cci'] as const).filter((k) => s.on[k] && (k !== 'ticks' || hasTickCounts));
  const plotW = W - AXIS_W, subH = subs.length ? Math.min(92, Math.floor(((H - AXIS_H) * 0.46) / subs.length)) : 0;
  const priceH = H - AXIS_H - subH * subs.length;
  const step = plotW / s.view.bars, first = s.view.end - s.view.bars;
  const X = (i: number) => (i - first + 0.5) * step;
  const n = s.candles.length, from = Math.max(0, Math.floor(first)), to = Math.min(n - 1, Math.ceil(s.view.end));

  // time <-> index. Slots after the last candle count market bars only (weekends skipped).
  const lastMs = Date.parse(s.candles[n - 1].time);
  const tfMs = { M15: 900e3, H1: 3600e3, H4: 14400e3, D1: 86400e3 }[s.tf];
  const ahead = futureTimes(s.candles[n - 1].time, s.tf, 300).map((t) => Date.parse(t));
  const timeAt = (i: number) => {
    const k = Math.round(i);
    return k <= n - 1 ? Date.parse(s.candles[Math.max(0, k)].time) : ahead[Math.min(k - n, ahead.length - 1)];
  };
  const indexOf = (ms: number) => {
    if (ms > lastMs) { const k = ahead.findIndex((t) => t >= ms); return k >= 0 ? n + k : n - 1 + (ms - lastMs) / tfMs; }
    let lo = 0, hi = n - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (Date.parse(s.candles[mid].time) <= ms) lo = mid; else hi = mid - 1; }
    return lo;
  };

  // price scale from what is visible
  let min = Infinity, max = -Infinity;
  const see = (v: number) => { if (v < min) min = v; if (v > max) max = v; };
  for (let i = from; i <= to; i++) {
    const bar = s.candles[i];
    see(bar.low); see(bar.high);
    if (s.on.bidask) {
      if (bar.bid) { see(bar.bid.low); see(bar.bid.high); }
      if (bar.ask) { see(bar.ask.low); see(bar.ask.high); }
    }
  }
  // Keep backend-confirmed structure, previous-bar pivots and Fibonacci levels
  // inside the actual price scale so the restored overlays are not clipped.
  s.structureLevels.forEach((level) => { if (Number.isFinite(level.price)) see(level.price); });
  s.range.forEach((p, k) => { const i = s.origin + k + 1; if (i >= first && i <= s.view.end) { see(p.lower90); see(p.upper90); } });
  s.server?.points.forEach((p) => { const i = indexOf(Date.parse(p.time)); if (i >= first && i <= s.view.end) { see(p.lower90); see(p.upper90); } });
  if (!Number.isFinite(min)) { min = s.candles[n - 1].low; max = s.candles[n - 1].high; }
  const pad = Math.max((max - min) * 0.08, PIP * 3); min -= pad; max += pad;
  const Y = (p: number) => ((max - p) / (max - min)) * priceH;

  const line = (x1: number, y1: number, x2: number, y2: number, c: string, width = 1, dash: number[] = []) => {
    g.beginPath(); g.setLineDash(dash); g.strokeStyle = c; g.lineWidth = width; g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); g.setLineDash([]);
  };
  const tag = (y: number, text: string, bg: string) => { g.fillStyle = bg; g.fillRect(plotW + 1, y - 9, AXIS_W - 2, 18); g.fillStyle = color('card'); g.fillText(text, plotW + 6, y + 0.5); };

  // grid and price axis
  const raw = (max - min) / Math.max(3, priceH / 56), mag = 10 ** Math.floor(Math.log10(raw));
  const tick = [1, 2, 5, 10].map((m) => m * mag).find((v) => v >= raw) ?? raw;
  for (let p = Math.ceil(min / tick) * tick; p < max; p += tick) { line(0, Y(p), plotW, Y(p), color('grid')); g.fillStyle = color('muted'); g.fillText(p.toFixed(5), plotW + 6, Y(p)); }

  g.save(); g.beginPath(); g.rect(0, 0, plotW, H - AXIS_H); g.clip();
  // sessions (UTC hours): London 08-17, New York 13-22
  if (s.on.sessions && (s.tf === 'M15' || s.tf === 'H1'))
    for (let i = from; i <= to; i++) {
      const h = new Date(s.candles[i].time).getUTCHours();
      const c = h >= 13 && h < 17 ? color('overlap') : h >= 8 && h < 17 ? color('london') : h >= 17 && h < 22 ? color('newyork') : '';
      if (c) { g.fillStyle = c; g.fillRect(X(i) - step / 2, 0, step + 0.6, priceH); }
    }
  g.restore();

  // time axis labels
  g.fillStyle = color('muted');
  const every = Math.max(1, Math.ceil(90 / step));
  for (let i = Math.ceil(first / every) * every; i < s.view.end; i += every) {
    if (i < 0) continue;
    const ms = timeAt(i), label = s.tf === 'D1' || every * tfMs >= 43200e3 ? formatTime(ms, s.timeZone, 'date') : formatTime(ms, s.timeZone, 'clock');
    const newDay = i >= every && formatTime(ms, s.timeZone, 'date') !== formatTime(timeAt(i - every), s.timeZone, 'date');
    const text = newDay ? formatTime(ms, s.timeZone, 'date') : label;
    line(X(i), 0, X(i), H - AXIS_H, color('grid'));
    g.fillStyle = color('muted'); g.fillText(text, Math.min(Math.max(2, X(i) - g.measureText(text).width / 2), plotW - 40), H - AXIS_H / 2);
  }

  g.save(); g.beginPath(); g.rect(0, 0, plotW, priceH); g.clip();
  // likely range bands
  if (s.range.length && s.on.forecast) {
    const start = { lower90: s.candles[s.origin].close, lower50: s.candles[s.origin].close, median: s.candles[s.origin].close, upper50: s.candles[s.origin].close, upper90: s.candles[s.origin].close };
    const pts = [start, ...s.range];
    for (const [lo, hi, alpha] of [['lower90', 'upper90', 0.14], ['lower50', 'upper50', 0.28]] as const) {
      g.beginPath(); pts.forEach((p, k) => g[k ? 'lineTo' : 'moveTo'](X(s.origin + k), Y(p[hi])));
      for (let k = pts.length - 1; k >= 0; k--) g.lineTo(X(s.origin + k), Y(pts[k][lo]));
      g.closePath(); g.globalAlpha = alpha; g.fillStyle = color('forecast'); g.fill(); g.globalAlpha = 1;
    }
    line(X(s.origin), Y(start.median), X(s.origin + s.range.length), Y(start.median), color('forecast'), 2);
  }
  // candles; candles after a replay point are grey
  const body = Math.max(1, Math.min(step * 0.68, 18));
  for (let i = from; i <= to; i++) {
    const b = s.candles[i], c = i > s.origin ? color('muted') : b.close >= b.open ? color('up') : color('down');
    line(X(i), Y(b.high), X(i), Y(b.low), c);
    g.fillStyle = c; g.fillRect(X(i) - body / 2, Math.min(Y(b.open), Y(b.close)), body, Math.max(1, Math.abs(Y(b.open) - Y(b.close))));
  }
  // Synthetic BID/ASK are separate observed OHLC paths, not broker executable quotes.
  // Plot their close paths only when both sides were actually supplied for each bar.
  if (s.on.bidask) {
    const bidClose = s.candles.map((bar) => bar.bid?.close ?? Number.NaN);
    const askClose = s.candles.map((bar) => bar.ask?.close ?? Number.NaN);
    const pathSide = (values: number[], c: string) => {
      g.beginPath(); g.strokeStyle = c; g.lineWidth = 1.3;
      let drawing = false;
      for (let i = from; i <= Math.min(to, s.origin); i++) {
        if (!Number.isFinite(values[i])) { drawing = false; continue; }
        if (!drawing) { g.moveTo(X(i), Y(values[i])); drawing = true; }
        else g.lineTo(X(i), Y(values[i]));
      }
      g.stroke();
    };
    pathSide(bidClose, color('bid'));
    pathSide(askClose, color('ask'));
    for (let i = from; i <= Math.min(to, s.origin); i++) {
      if (!Number.isFinite(bidClose[i]) || !Number.isFinite(askClose[i])) continue;
      line(X(i), Y(askClose[i]), X(i), Y(bidClose[i]), color('muted'), Math.max(1, step * 0.15));
    }
  }
  // overlays stop at the replay point
  const path = (values: number[], c: string, yOf: (v: number) => number, dash: number[] = [], width = 1.4) => {
    g.beginPath(); g.setLineDash(dash); g.strokeStyle = c; g.lineWidth = width;
    let drawing = false;
    for (let i = from; i <= Math.min(to, s.origin); i++) {
      if (!Number.isFinite(values[i])) { drawing = false; continue; }
      if (!drawing) { g.moveTo(X(i), yOf(values[i])); drawing = true; }
      else g.lineTo(X(i), yOf(values[i]));
    }
    g.stroke(); g.setLineDash([]);
  };
  if (s.on.ema20) path(s.studies.ema20, color('ema20'), Y);
  if (s.on.ema50) path(s.studies.ema50, color('ema50'), Y);
  if (s.on.ema200) path(s.studies.ema200, color('ema200'), Y, [], 2);
  if (s.on.bollinger) { path(s.studies.bbUp, color('muted'), Y, [4, 4]); path(s.studies.bbLo, color('muted'), Y, [4, 4]); path(s.studies.bollingerMiddle, color('muted'), Y, [1, 3]); }
  if (s.on.keltner) { path(s.studies.keltnerUpper, color('newyork'), Y, [5, 3]); path(s.studies.keltnerMiddle, color('newyork'), Y, [1, 3]); path(s.studies.keltnerLower, color('newyork'), Y, [5, 3]); }
  if (s.on.donchian) { path(s.studies.donchianUpper, color('ema50'), Y, [4, 3]); path(s.studies.donchianLower, color('ema50'), Y, [4, 3]); }
  if (s.on.sma) { path(s.studies.sma20, color('draw'), Y); path(s.studies.sma50, color('overlap'), Y, [3, 2]); }
  if (s.on.wma) path(s.studies.wma20, color('ema20'), Y, [2, 2]);
  if (s.on.ichimoku) {
    path(s.studies.ichimokuTenkan, color('ema20'), Y);
    path(s.studies.ichimokuKijun, color('ema50'), Y);
    path(s.studies.ichimokuSpanA, color('up'), Y, [5, 3]);
    path(s.studies.ichimokuSpanB, color('down'), Y, [5, 3]);
  }
  if (s.on.vwap) path(s.studies.vwap24, color('event'), Y, [3, 3], 2);
  if (s.on.sar) {
    g.fillStyle = color('warn');
    for (let i = from; i <= Math.min(to, s.origin); i++) if (Number.isFinite(s.studies.sar[i])) {
      g.beginPath(); g.arc(X(i), Y(s.studies.sar[i]), Math.max(1.3, Math.min(2.3, step * 0.18)), 0, Math.PI * 2); g.fill();
    }
  }
  // server forecast: a path, or a single end-of-horizon interval
  if (s.on.forecast && s.server) {
    const pts = s.server.points.map((p) => ({ ...p, x: X(indexOf(Date.parse(p.time))) }));
    pts.forEach((p, k) => {
      if (k) (['median', 'lower90', 'upper90'] as const).forEach((key) => line(pts[k - 1].x, Y(pts[k - 1][key]), p.x, Y(p[key]), color('server'), 1.4, [5, 3]));
      else if (pts.length === 1) { line(p.x, Y(p.lower90), p.x, Y(p.upper90), color('server'), 3); g.fillStyle = color('server'); g.beginPath(); g.arc(p.x, Y(p.median), 4, 0, 7); g.fill(); }
    });
  }
  // events
  for (const e of s.events) {
    const i = indexOf(Date.parse(e.time)); if (i < first || i > s.view.end) continue;
    line(X(i), 0, X(i), priceH, color('event'), 1, [2, 4]); g.fillStyle = color('event'); g.fillText(e.title.slice(0, 18), X(i) + 4, 12);
  }
  // drawings (stored as time + price, so they survive reloads and timeframe changes)
  const pointer = s.cross ? { t: timeAt(first + s.cross.x / step - 0.5), p: max - (s.cross.y / priceH) * (max - min) } : null;
  const shapes: Drawing[] = [...s.drawings];
  if (s.pending && pointer) shapes.push({ kind: 'trend', a: s.pending, b: pointer });
  for (const d of shapes) {
    const ax = X(indexOf(d.a.t)), ay = Y(d.a.p), bx = d.b ? X(indexOf(d.b.t)) : 0, by = d.b ? Y(d.b.p) : 0, c = color('draw');
    if (d.kind === 'hline') { line(0, ay, plotW, ay, c, 1.4); g.fillStyle = c; g.fillText(d.a.p.toFixed(5), 6, ay - 8); }
    else if (d.b && d.kind === 'box') { g.globalAlpha = 0.14; g.fillStyle = c; g.fillRect(ax, ay, bx - ax, by - ay); g.globalAlpha = 1; g.strokeStyle = c; g.strokeRect(ax, ay, bx - ax, by - ay); }
    else if (d.b) {
      line(ax, ay, bx, by, c, 1.6, d.kind === 'measure' ? [6, 4] : []);
      if (d.kind === 'measure') {
        const text = `${((d.b.p - d.a.p) / PIP).toFixed(1)} pips, ${Math.abs(Math.round(indexOf(d.b.t) - indexOf(d.a.t)))} candles`;
        g.fillStyle = color('card'); g.fillRect(bx + 4, by - 10, g.measureText(text).width + 8, 20); g.fillStyle = c; g.fillText(text, bx + 8, by);
      }
    }
  }
  if (s.on.levels) {
    const levels: PriceLevel[] = s.structureLevels.length ? s.structureLevels : [
      ...(s.levels.resistance != null ? [{ price: s.levels.resistance, title: 'Resistance', kind: 'resistance' as const }] : []),
      ...(s.levels.support != null ? [{ price: s.levels.support, title: 'Support', kind: 'support' as const }] : []),
    ];
    levels.slice(0, 14).forEach((level, index) => {
      if (!Number.isFinite(level.price) || level.price <= min || level.price >= max) return;
      const c = level.kind === 'support' ? color('up')
        : level.kind === 'resistance' ? color('down')
        : level.kind === 'pivot' ? color('ema200')
        : level.kind === 'fibonacci' ? color('ema50')
        : color('muted');
      const dash = level.kind === 'support' || level.kind === 'resistance' ? [3, 3] : [1, 4];
      line(0, Y(level.price), plotW, Y(level.price), c, 0.9, dash);
      g.fillStyle = c;
      g.fillText(`${level.title} ${level.price.toFixed(5)}`, 6, Y(level.price) + (index % 2 ? 8 : -8));
    });
  }
  g.restore();

  // live quote lines and last price
  const lastBar = s.candles[s.origin];
  if (s.quote?.bid && s.quote.ask) for (const p of [s.quote.bid, s.quote.ask]) if (p > min && p < max) line(0, Y(p), plotW, Y(p), color('muted'), 0.7, [1, 3]);
  if (lastBar.close > min && lastBar.close < max) { const c = lastBar.close >= lastBar.open ? color('up') : color('down'); line(0, Y(lastBar.close), plotW, Y(lastBar.close), c, 1, [3, 3]); tag(Y(lastBar.close), lastBar.close.toFixed(5), c); }
  if (s.on.bidask && lastBar.bid && lastBar.ask) {
    if (lastBar.ask.close > min && lastBar.ask.close < max) tag(Y(lastBar.ask.close), 'A ' + lastBar.ask.close.toFixed(5), color('ask'));
    if (lastBar.bid.close > min && lastBar.bid.close < max) tag(Y(lastBar.bid.close), 'B ' + lastBar.bid.close.toFixed(5), color('bid'));
  }

  // indicator panes, sharing the same time axis
  const hover = s.cross ? Math.round(first + s.cross.x / step - 0.5) : s.origin;
  const at = Math.max(0, Math.min(s.origin, hover));
  subs.forEach((key, k) => {
    const top = priceH + k * subH;
    const valuesByKey: Record<string, number[]> = {
      rsi: s.studies.rsi, macd: s.studies.macd, atr: s.studies.atr,
      ticks: s.candles.map((b) => b.ticks ?? Number.NaN),
      adx: s.studies.adx14, stochastic: s.studies.stochasticK14, cci: s.studies.cci20,
    };
    const values = valuesByKey[key];
    const fixedPercent = key === 'rsi' || key === 'adx' || key === 'stochastic';
    let lo = (fixedPercent || key === 'ticks') ? 0 : Infinity, hi = fixedPercent ? 100 : key === 'ticks' ? 0 : -Infinity;
    for (let i = from; i <= Math.min(to, s.origin); i++) if (Number.isFinite(values[i])) { lo = Math.min(lo, values[i]); hi = Math.max(hi, values[i]); }
    if (key === 'cci' || key === 'macd') { const extent = Math.max(Math.abs(lo), Math.abs(hi), key === 'cci' ? 100 : 0.1) * 1.08; lo = -extent; hi = extent; }
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi === lo) { lo = 0; hi = 1; }
    const y = (v: number) => top + subH - 4 - ((v - lo) / (hi - lo)) * (subH - 20);
    line(0, top, W, top, color('line'));
    g.save(); g.beginPath(); g.rect(0, top, plotW, subH); g.clip();
    if (key === 'rsi') { [30, 70].forEach((v) => line(0, y(v), plotW, y(v), color('muted'), 0.8, [4, 4])); path(values, color('ema200'), y); }
    else if (key === 'adx') {
      line(0, y(25), plotW, y(25), color('muted'), 0.8, [4, 4]);
      path(values, color('ema20'), y, [], 1.6);
      path(s.studies.plusDi14, color('up'), y);
      path(s.studies.minusDi14, color('down'), y);
    } else if (key === 'stochastic') {
      [20, 80].forEach((v) => line(0, y(v), plotW, y(v), color('muted'), 0.8, [4, 4]));
      path(values, color('ema50'), y);
      path(s.studies.stochasticD3, color('ema20'), y, [3, 2]);
    } else if (key === 'cci') {
      [-100, 0, 100].forEach((v) => line(0, y(v), plotW, y(v), color('muted'), 0.8, v === 0 ? [] : [4, 4]));
      path(values, color('ema200'), y);
    } else if (key === 'atr') path(values, color('ema20'), y);
    else for (let i = from; i <= Math.min(to, s.origin); i++) {
      if (!Number.isFinite(values[i])) continue;
      g.fillStyle = key === 'ticks' ? color('ema50') : color(values[i] >= 0 ? 'up' : 'down');
      g.fillRect(X(i) - body / 2, Math.min(y(values[i]), y(0)), body, Math.abs(y(values[i]) - y(0)));
    }
    g.restore();
    const name = { rsi: 'RSI 14', macd: 'MACD histogram (pips)', atr: 'ATR (pips)', ticks: 'Quote updates per candle', adx: 'ADX 14 / +DI / -DI', stochastic: 'Stochastic 14 / 3', cci: 'CCI 20' }[key];
    const current = Number.isFinite(values[at]) ? values[at].toFixed(key === 'ticks' ? 0 : 1) : '—';
    const suffix = key === 'adx' ? ` / ${Number.isFinite(s.studies.plusDi14[at]) ? s.studies.plusDi14[at].toFixed(1) : '—'} / ${Number.isFinite(s.studies.minusDi14[at]) ? s.studies.minusDi14[at].toFixed(1) : '—'}`
      : key === 'stochastic' ? ` / D ${Number.isFinite(s.studies.stochasticD3[at]) ? s.studies.stochasticD3[at].toFixed(1) : '—'}` : '';
    g.fillStyle = color('ink'); g.fillText(`${name}  ${current}${suffix}`, 6, top + 10);
  });

  // crosshair
  if (s.cross && s.cross.x <= plotW && s.cross.y <= H - AXIS_H) {
    const i = Math.round(first + s.cross.x / step - 0.5);
    line(X(i), 0, X(i), H - AXIS_H, color('muted'), 1, [4, 4]); line(0, s.cross.y, plotW, s.cross.y, color('muted'), 1, [4, 4]);
    if (s.cross.y < priceH) tag(s.cross.y, (max - (s.cross.y / priceH) * (max - min)).toFixed(5), color('ink'));
    if (i >= 0) {
      const text = formatTime(timeAt(i), s.timeZone, s.tf === 'D1' ? 'day' : 'full'), w = g.measureText(text).width + 12;
      const x = Math.min(Math.max(0, X(i) - w / 2), plotW - w);
      g.fillStyle = color('ink'); g.fillRect(x, H - AXIS_H + 2, w, 19); g.fillStyle = color('card'); g.fillText(text, x + 6, H - AXIS_H + 12);
    }
  }
  return { plotW, priceH, step, indexAt: (x) => first + x / step - 0.5, priceAt: (y) => max - (y / priceH) * (max - min), timeAt };
}
