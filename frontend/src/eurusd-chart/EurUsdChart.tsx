import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import type { Candle, CandleSeries, ChartDataAdapter, ChartEvent, ChartSourceMetadata, Forecast, Timeframe } from './types';
import { applyTick, HORIZON, MIN_HISTORY, PIP, swingLevels } from './math';
import { buildChartStudies, hasSeries } from './extendedStudies';
import { draw, formatTime, type Anchor, type Drawing, type Geometry, type PriceLevel, type Toggles, type View } from './render';
import './eurusd-chart.css';

const TIMEFRAMES: Timeframe[] = ['M15', 'H1', 'H4', 'D1'];
const NAMES: Record<keyof Toggles, string> = { forecast: 'Likely range', bidask: 'Synthetic BID/ASK', ema20: 'EMA 20', ema50: 'EMA 50', ema200: 'EMA 200', bollinger: 'Bollinger', keltner: 'Keltner', donchian: 'Donchian', sar: 'Parabolic SAR', sma: 'SMA 20/50', wma: 'WMA 20', ichimoku: 'Ichimoku', vwap: 'Rolling VWAP 24', levels: 'Support / resistance', sessions: 'Sessions', rsi: 'RSI 14', macd: 'MACD histogram', atr: 'ATR 14', ticks: 'Quote updates', adx: 'ADX 14', stochastic: 'Stochastic', cci: 'CCI 20' };
const DEFAULT_ON: Toggles = { forecast: true, bidask: true, ema20: true, ema50: true, ema200: false, bollinger: false, keltner: false, donchian: false, sar: false, sma: false, wma: false, ichimoku: false, vwap: false, levels: true, sessions: true, rsi: true, macd: true, atr: false, ticks: false, adx: true, stochastic: true, cci: true };
type Tool = Drawing['kind'] | null;

const load = <T,>(key: string, fallback: T): T => { try { const v = localStorage.getItem(key); return v ? (JSON.parse(v) as T) : fallback; } catch { return fallback; } };
const store = (key: string, value: unknown) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage blocked */ } };

/** Time left in the current UTC-aligned candle. */
function untilClose(tf: string) {
  const size = ({ M15: 900, H1: 3600, H4: 14400, D1: 86400 } as Record<string, number>)[tf];
  const left = Math.ceil((size - (Date.now() / 1000) % size) / 60);
  return left >= 60 ? `${Math.floor(left / 60)} h ${left % 60} min` : `${left} min`;
}

function CandleReadout({ bar, loading, error, when }: { bar?: Candle; loading: boolean; error: string; when: (time: string) => string }) {
  if (!bar) return <span>{loading ? 'Loading candles…' : error ? '' : 'This source has no candles yet.'}</span>;
  return (
    <>
      <b className="ec-when">{when(bar.time)}{bar.complete === false ? ' (forming)' : ''}</b>
      {bar.partialSince && <span className="ec-when ec-warn">Partial candle: open, high and low only cover prices since {when(bar.partialSince)}</span>}
      <span>Open <b>{bar.open.toFixed(5)}</b></span>
      <span>High <b>{bar.high.toFixed(5)}</b></span>
      <span>Low <b>{bar.low.toFixed(5)}</b></span>
      <span>Close <b className={bar.close >= bar.open ? 'ec-up' : 'ec-down'}>{bar.close.toFixed(5)}</b></span>
      <span>Move <b>{((bar.close - bar.open) / PIP).toFixed(1)}</b></span>
      {bar.ticks != null && <span>Quote updates <b>{bar.ticks}</b></span>}
      {bar.bid && bar.ask ? <>
        <span className="ec-when">Synthetic BID O/H/L/C</span><span>{bar.bid.open.toFixed(5)} / {bar.bid.high.toFixed(5)} / {bar.bid.low.toFixed(5)} / {bar.bid.close.toFixed(5)}</span>
        <span className="ec-when">Synthetic ASK O/H/L/C</span><span>{bar.ask.open.toFixed(5)} / {bar.ask.high.toFixed(5)} / {bar.ask.low.toFixed(5)} / {bar.ask.close.toFixed(5)}</span>
      </> : null}
      {bar.spreadOHLC && <><span className="ec-when">Spread O/H/L/C (pips)</span><span>{(bar.spreadOHLC.open / PIP).toFixed(1)} / {(bar.spreadOHLC.high / PIP).toFixed(1)} / {(bar.spreadOHLC.low / PIP).toFixed(1)} / {(bar.spreadOHLC.close / PIP).toFixed(1)}</span></>}
      {bar.spread != null && <span>Spread close <b>{(bar.spread / PIP).toFixed(1)}</b></span>}
    </>
  );
}

export interface EurUsdChartProps {
  adapter: ChartDataAdapter;   // create it once, outside your component
  brand?: string;
  timeZone?: string;
  timeZoneLabel?: string;
  storageKey?: string;
  refreshSignal?: number;
  onAnalysis?: (metadata: ChartSourceMetadata | null) => void;
  onLoading?: (loading: boolean) => void;
}

export default function EurUsdChart({ adapter, brand = 'EUR/USD', timeZone = 'Africa/Kampala', timeZoneLabel = 'EAT', storageKey = 'eurusd-chart', refreshSignal = 0, onAnalysis, onLoading }: EurUsdChartProps) {
  const [settings, setSettings] = useState(() => {
    const saved = load<{ source?: string; route?: string; historyMode?: string; tf?: Timeframe; on?: Partial<Toggles> }>(`${storageKey}:settings`, {});
    return { source: adapter.sources.some((s) => s.id === saved.source) ? saved.source! : adapter.sources[0].id, route: adapter.routes?.some((r) => r.id === saved.route) ? saved.route! : (adapter.routes?.[0]?.id ?? 'GBP'), historyMode: saved.historyMode === 'component_history' ? 'component_history' : 'biquote', tf: saved.tf ?? 'H1', on: { ...DEFAULT_ON, ...saved.on } };
  });
  const { source, route, historyMode, tf, on } = settings;
  const [data, setData] = useState<{ key: string; candles: Candle[]; metadata?: ChartSourceMetadata }>({ key: '', candles: [] });
  const [error, setError] = useState('');
  const [reload, setReload] = useState(0);
  const [server, setServer] = useState<Forecast | null>(null);
  const [events, setEvents] = useState<ChartEvent[]>([]);
  const [live, setLive] = useState(true);
  const [liveStatus, setLiveStatus] = useState('');
  const [quote, setQuote] = useState<{ bid?: number; ask?: number } | null>(null);
  const [replay, setReplay] = useState<number | null>(null);  // candle index, null = now
  const [view, setView] = useState<View>({ end: 0, bars: 100 });
  const [cross, setCross] = useState<{ x: number; y: number } | null>(null);
  const [tool, setTool] = useState<Tool>(null);
  const [pending, setPending] = useState<Anchor | null>(null);
  const [drawings, setDrawings] = useState<Drawing[]>(() => load(`${storageKey}:drawings`, []));
  const [big, setBig] = useState(false);
  const [size, setSize] = useState(0);
  const canvas = useRef<HTMLCanvasElement>(null);
  const geometry = useRef<Geometry | null>(null);
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const gesture = useRef({ x: 0, end: 0, bars: 100, dist: 0, moved: false });
  const requestSequence = useRef(0);

  const key = `${source}:${route}:${historyMode}:${tf}`;
  const candles = useMemo(() => (data.key === key ? data.candles : []), [data, key]);  // never show another selection's data
  const metadata = data.key === key ? data.metadata : undefined;
  const hasTickCounts = candles.some((bar) => Number.isFinite(bar.ticks));
  const hasBidAsk = candles.some((bar) => bar.bid != null && bar.ask != null);
  const loading = data.key !== key && !error;
  const n = candles.length;
  const origin = replay === null ? n - 1 : Math.min(replay, n - 1);
  const completed = n && candles[n - 1].complete === false ? n - 2 : n - 1;
  const study = useMemo(() => buildChartStudies(candles, metadata?.indicator_series ?? []), [candles, metadata?.indicator_series]);
  const hasVwap = hasSeries(study.vwap24);
  const hasSar = hasSeries(study.sar);
  const hasAdx = hasSeries(study.adx14);
  const hasStochastic = hasSeries(study.stochasticK14);
  const hasCci = hasSeries(study.cci20);
  // The likely range is created and frozen by the backend for the selected
  // source/route/history-mode/timeframe and latest completed candle. Historical
  // replay does not borrow today's forecast or silently calculate a new one.
  const closedKey = `${key}:${completed}:${completed >= 0 ? candles[completed].time : ''}`;
  const savedRange = metadata?.chart_range_forecast;
  const range = useMemo(() => {
    if (!on.forecast || replay !== null || completed < 0 || savedRange?.status !== 'available') return [];
    const latestClosed = Date.parse(candles[completed]?.time ?? '');
    const savedOrigin = Date.parse(savedRange.origin_candle_open_utc ?? '');
    if (!Number.isFinite(latestClosed) || latestClosed !== savedOrigin) return [];
    return savedRange.points ?? [];
  }, [on.forecast, replay, completed, candles, savedRange]);
  const levels = useMemo(() => (origin >= 0 ? swingLevels(candles, origin) : { support: null, resistance: null }), [closedKey, origin]); // eslint-disable-line react-hooks/exhaustive-deps
  const structureLevels = useMemo<PriceLevel[]>(() => {
    const structure = metadata?.structure;
    if (!structure) return [];
    const raw = structure.support_resistance_levels?.length
      ? structure.support_resistance_levels
      : [
          ...(structure.nearest_supports ?? []).map((item) => ({ ...item, position: 'support' })),
          ...(structure.nearest_resistances ?? []).map((item) => ({ ...item, position: 'resistance' })),
        ];
    const levels: PriceLevel[] = raw.slice(0, 6).flatMap((item) => {
      const price = Number(item.price);
      if (!Number.isFinite(price)) return [];
      const kind = item.position === 'support' ? 'support' : item.position === 'resistance' ? 'resistance' : 'structure';
      return [{ price, title: kind === 'structure' ? 'Structure' : kind === 'support' ? 'Support' : 'Resistance', kind }];
    });
    const pivots = structure.previous_bar_pivots ?? {};
    for (const key of ['pivot', 'r1', 's1']) {
      const price = Number(pivots[key]);
      if (pivots[key] !== undefined && Number.isFinite(price)) levels.push({ price, title: 'Pivot ' + key.toUpperCase(), kind: 'pivot' });
    }
    const fibonacci = structure.fibonacci as { retracements?: Array<{ ratio?: number; price?: number }> } | null | undefined;
    for (const row of fibonacci?.retracements ?? []) {
      if (![0.382, 0.5, 0.618].includes(Number(row.ratio))) continue;
      const price = Number(row.price);
      if (Number.isFinite(price)) levels.push({ price, title: 'Fib ' + Number(row.ratio).toFixed(3), kind: 'fibonacci' });
    }
    return levels;
  }, [metadata]);

  useEffect(() => store(`${storageKey}:settings`, settings), [settings, storageKey]);
  useEffect(() => store(`${storageKey}:drawings`, drawings), [drawings, storageKey]);

  // candles
  useEffect(() => {
    const requestId = ++requestSequence.current;
    const abort = new AbortController();
    onLoading?.(true);
    const timeout = window.setTimeout(() => abort.abort(new Error('The data service took too long to reply')), 90000);
    setError(''); setReplay(null); setQuote(null); setPending(null); onAnalysis?.(null);
    setData((d) => (d.key === key ? { key: '', candles: [] } : d));
    adapter.getCandles(source, tf, abort.signal, route, historyMode)
      .then((rows) => { const sourceMetadata = (rows as CandleSeries).metadata; setData({ key, candles: rows, metadata: sourceMetadata }); onAnalysis?.(sourceMetadata ?? null); setView({ end: rows.length + HORIZON[tf] + 2, bars: (window.innerWidth < 600 ? 45 : 110) + HORIZON[tf] }); })
      .catch((e: unknown) => { const reason = abort.signal.reason; if (abort.signal.aborted && (!reason || (reason instanceof Error && reason.name === 'AbortError'))) return; onAnalysis?.(null); if (reason instanceof Error && reason.name !== 'AbortError') setError(reason.message); else if (!abort.signal.aborted) setError(e instanceof Error ? e.message : 'Could not load candles'); })
      .finally(() => {
        window.clearTimeout(timeout);
        if (requestSequence.current === requestId) onLoading?.(false);
      });
    return () => {
      window.clearTimeout(timeout);
      abort.abort();
      if (requestSequence.current === requestId) onLoading?.(false);
    };
  }, [adapter, source, route, historyMode, tf, key, reload, refreshSignal, onAnalysis, onLoading]);

  // Pick up newly completed candles without blanking the chart or losing the zoom.
  const current = useRef(data);
  current.current = data;
  useEffect(() => {
    const abort = new AbortController();
    const timer = window.setInterval(() => {
      // offsetParent is null while another tab is showing.
      if (document.hidden || !canvas.current?.offsetParent || current.current.key !== key) return;
      adapter.getCandles(source, tf, abort.signal, route, historyMode).then((rows) => {
        const old = current.current;
        if (abort.signal.aborted || old.key !== key || !rows.length) return;
        const sourceMetadata = (rows as CandleSeries).metadata;
        const dropped = Math.max(0, old.candles.findIndex((c) => c.time === rows[0].time));
        // Keep live-built candles newer than the reloaded history (e.g. weekend prices).
        const newest = Date.parse(rows[rows.length - 1].time);
        const ahead = source === 'twelve_data' ? old.candles.filter((c) => Date.parse(c.time) > newest) : [];
        const next = Object.assign([...rows, ...ahead], { metadata: sourceMetadata });
        setData({ key, candles: next, metadata: sourceMetadata });
        onAnalysis?.(sourceMetadata ?? null);
        setView((v) => ({ ...v, end: v.end >= old.candles.length - 1 ? v.end + next.length - old.candles.length : v.end - dropped }));
      }).catch(() => { /* keep the chart already on screen */ });
    }, 5 * 60_000);
    return () => { window.clearInterval(timer); abort.abort(); };
  }, [adapter, source, route, historyMode, tf, key, onAnalysis]);

  // optional server forecast and events
  useEffect(() => {
    const abort = new AbortController(); setServer(null);
    adapter.getForecast?.(source, tf, abort.signal).then((f) => !abort.signal.aborted && setServer(f)).catch(() => {});
    adapter.getEvents?.(abort.signal).then((e) => !abort.signal.aborted && setEvents(e)).catch(() => {});
    return () => abort.abort();
  }, [adapter, source, tf, reload, refreshSignal]);

  // Only the BiQuote-built bid/ask candle mode accepts matching BiQuote live quotes.
  const liveCompatible = (source === 'twelve_data' && metadata?.provider_family === 'twelve_data') || (source === 'currency_derived'
    && historyMode === 'biquote'
    && metadata?.provider_family === 'currency_derived_biquote'
    && metadata?.route === route
    && metadata?.price_basis === 'biquote_component_cross_mid_with_bid_ask_ohlc');
  useEffect(() => {
    if (!live || !adapter.subscribeTicks || data.key !== key || !liveCompatible) {
      if (live && !liveCompatible) setLiveStatus(source === 'currency_derived' ? 'Live updates are disabled for the selected historical component-BID series' : 'No live quote stream for this source yet');
      else if (!live) setLiveStatus('');
      return;
    }
    return adapter.subscribeTicks(source, (t) => {
      // A final client-side guard prevents cross-route or cross-price-basis ticks
      // from ever mutating the selected historical OHLC series.
      const matches = source === 'twelve_data'
        ? t.providerFamily === 'twelve_data'
        : t.providerFamily === 'biquote' && t.route === route && t.priceBasis === metadata?.price_basis;
      if (!matches) {
        setLiveStatus('Ignored an incompatible live quote; candle history was not changed');
        return;
      }
      // Twelve Data streams a single price, not a bid and ask.
      if (source !== 'twelve_data') {
        if (t.bid == null || t.ask == null) return;
        setQuote({ bid: t.bid, ask: t.ask });
      }
      setData((d) => {
        if (d.key !== key) return d;
        const next = applyTick(d.candles, t, tf);
        if (next.length > d.candles.length) setView((v) => (v.end >= d.candles.length - 1 ? { ...v, end: v.end + 1 } : v));
        return next === d.candles ? d : { ...d, candles: next };
      });
    }, setLiveStatus, route, metadata);
  }, [adapter, live, source, route, historyMode, tf, key, data.key, liveCompatible, metadata]);

  // drawing
  const paint = useCallback(() => {
    if (!canvas.current) return;
    geometry.current = draw(canvas.current, { candles, tf, timeZone, studies: study, on, view, origin: Math.max(0, origin), range,
      server: replay === null ? server : null, events, drawings, pending, cross, levels, structureLevels, quote: replay === null ? quote : null });
  }, [candles, tf, timeZone, study, on, view, origin, range, server, events, drawings, pending, cross, levels, structureLevels, quote, replay]);
  useLayoutEffect(paint, [paint, size, big]);
  useEffect(() => {
    const el = canvas.current!; const watch = new ResizeObserver(() => setSize((v) => v + 1)); watch.observe(el);
    const scheme = window.matchMedia('(prefers-color-scheme: dark)'); const redraw = () => setSize((v) => v + 1);
    scheme.addEventListener('change', redraw);
    return () => { watch.disconnect(); scheme.removeEventListener('change', redraw); };
  }, []);

  const clampView = useCallback((end: number, bars: number): View => {
    const b = Math.max(1, Math.min(bars, Math.max(40, n + 40)));
    return { bars: b, end: Math.max(Math.min(b * 0.5, n), Math.min(end, n + Math.max(HORIZON[tf], b * 0.7))) };
  }, [n, tf]);
  const zoom = useCallback((factor: number, x?: number) => setView((v) => {
    const w = geometry.current?.plotW ?? 1, share = x === undefined ? 1 : Math.min(1, x / w);
    const bars = Math.max(1, Math.min(v.bars * factor, n + 40));
    return clampView(v.end + (bars - v.bars) * (1 - share), bars);
  }), [clampView, n]);

  // wheel needs a non-passive listener so the page does not scroll while zooming
  useEffect(() => {
    const el = canvas.current!;
    const wheel = (e: WheelEvent) => { e.preventDefault(); zoom(Math.exp(e.deltaY * 0.0012), e.clientX - el.getBoundingClientRect().left); };
    el.addEventListener('wheel', wheel, { passive: false });
    return () => el.removeEventListener('wheel', wheel);
  }, [zoom]);
  useEffect(() => {
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') { setBig(false); setTool(null); setPending(null); } };
    window.addEventListener('keydown', esc); return () => window.removeEventListener('keydown', esc);
  }, []);

  const local = (e: ReactPointerEvent) => { const r = canvas.current!.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
  const spreadOf = () => { const [a, b] = [...pointers.current.values()]; return b ? Math.hypot(a.x - b.x, a.y - b.y) : 0; };
  const down = (e: ReactPointerEvent) => {
    canvas.current!.setPointerCapture(e.pointerId); pointers.current.set(e.pointerId, local(e));
    gesture.current = { x: local(e).x, end: view.end, bars: view.bars, dist: spreadOf(), moved: pointers.current.size > 1 };
    setCross(local(e));
  };
  const move = (e: ReactPointerEvent) => {
    const p = local(e);
    if (!pointers.current.has(e.pointerId)) { setCross(p); return; }
    pointers.current.set(e.pointerId, p);
    const g = gesture.current;
    if (pointers.current.size > 1) { const d = spreadOf(); if (g.dist && d) setView(clampView(g.end, g.bars * (g.dist / d))); return; }
    if (Math.abs(p.x - g.x) > 6) g.moved = true;
    if (g.moved && geometry.current) setView(clampView(g.end - (p.x - g.x) / geometry.current.step, view.bars));
    setCross(p);
  };
  const up = (e: ReactPointerEvent) => {
    const p = local(e), g = geometry.current, tapped = !gesture.current.moved;
    pointers.current.delete(e.pointerId);
    if (!tapped || !tool || !g || p.y > g.priceH || p.x > g.plotW) return;
    const anchor = { t: g.timeAt(g.indexAt(p.x)), p: g.priceAt(p.y) };
    if (tool === 'hline') { setDrawings((d) => [...d, { kind: 'hline', a: anchor }]); setTool(null); }
    else if (!pending) setPending(anchor);
    else { setDrawings((d) => [...d, { kind: tool, a: pending, b: anchor }]); setPending(null); setTool(null); }
  };

  const goReplay = (i: number) => {
    const next = i >= n - 1 ? null : Math.max(MIN_HISTORY - 1, i);
    setReplay(next); setLive(false);
    if (next !== null) setView((v) => ({ ...v, end: next + HORIZON[tf] + 4 }));
  };
  const toggle = (name: keyof Toggles) => setSettings((s) => ({ ...s, on: { ...s.on, [name]: !s.on[name] } }));
  const pick = (t: Tool) => { setTool(tool === t ? null : t); setPending(null); };

  // readout follows the crosshair
  const hovered = cross && geometry.current ? Math.round(geometry.current.indexAt(cross.x)) : origin;
  const i = Math.max(0, Math.min(n - 1, hovered));
  const bar = candles[i];
  const dayAgo = useMemo(() => { if (origin < 0) return 0; const t = Date.parse(candles[origin].time) - 86400000; for (let k = origin; k >= 0; k--) if (Date.parse(candles[k].time) <= t) return candles[k].close; return candles[0].open; }, [candles, origin]);
  const end = range[range.length - 1];
  const when = (t: string) => formatTime(Date.parse(t), timeZone, tf === 'D1' ? 'day' : 'full') + (tf === 'D1' ? '' : ` ${timeZoneLabel}`);
  const hint = tool === 'hline' ? 'Tap a price to place a level.' : tool ? (pending ? 'Tap the second point.' : 'Tap the first point.')
    : replay !== null ? 'Replay: grey candles happened after the forecast.' : 'Drag to move, pinch or scroll to zoom, tap for values.';
  const chip = (label: string, pressed: boolean | null, click: () => void, disabled = false) =>
    <button type="button" key={label} className="ec-btn" aria-pressed={pressed ?? undefined} onClick={click} disabled={disabled}>{label}</button>;

  return <div className={'ec' + (big ? ' ec-big' : '')}>
    <header className="ec-head">
      <strong className="ec-brand">{brand}</strong>
      {origin >= 0 && <><span className="ec-price">{candles[origin].close.toFixed(5)}</span>
        <span className={candles[origin].close >= dayAgo ? 'ec-up' : 'ec-down'}>{((candles[origin].close - dayAgo) / PIP).toFixed(1)} pips / 24h</span></>}
      {quote?.bid && quote.ask && replay === null ? <span className="ec-muted">Bid {quote.bid.toFixed(5)} · Ask {quote.ask.toFixed(5)} · Spread {((quote.ask - quote.bid) / PIP).toFixed(1)}</span> : null}
      {live && <span className="ec-status">{liveStatus || 'Connecting'}{liveStatus.startsWith('Live ') && ` · ${tf} candle closes in ${untilClose(tf)}`}</span>}
    </header>

    <div className="ec-bar" aria-label="Source and timeframe">
      <select className="ec-btn" aria-label="Candle source" value={source} onChange={(e) => { setLive(true); setSettings((s) => ({ ...s, source: e.target.value })); }}>
        {adapter.sources.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
      </select>
      {source === 'currency_derived' && adapter.routes?.length ? <select className="ec-btn" aria-label="Currency-derived cross route" value={route} onChange={(e) => { setLive(false); setSettings((s) => ({ ...s, route: e.target.value })); }}>
        {adapter.routes.map((r) => <option key={r.id} value={r.id}>{r.label}</option>)}
      </select> : null}
      {source === 'currency_derived' && <select className="ec-btn" aria-label="Currency-derived history construction" value={historyMode} onChange={(e) => { setLive(false); setQuote(null); setSettings((s) => ({ ...s, historyMode: e.target.value })); }}>
        <option value="biquote">BiQuote synchronized BID/ASK quotes (live-compatible)</option>
        <option value="component_history">Dukascopy component BID OHLC (historical only)</option>
      </select>}
      {TIMEFRAMES.map((t) => chip(t, tf === t, () => setSettings((s) => ({ ...s, tf: t }))))}
      {chip('Live quotes', live, () => { setReplay(null); setLive(!live); }, !adapter.subscribeTicks || !liveCompatible)}
      {chip('Reload', null, () => setReload((v) => v + 1))}
    </div>
    {metadata && <div className="ec-source-meta" aria-live="polite">
      <div className="ec-source-meta-line">
        <span><b>{metadata.provider || metadata.provider_selection || source}</b>{metadata.provider_family ? ` · ${metadata.provider_family.replace(/_/g, ' ')}` : ''}{metadata.history_mode ? ` · ${metadata.history_mode.replace(/_/g, ' ')}` : ''}</span>
        <span><b>{(completed + 1).toLocaleString()}</b> completed bars / {Number(metadata.quality?.requested_candle_count ?? 5000).toLocaleString()} requested</span>
        <span>Latest: {metadata.latest_candle_time ? when(metadata.latest_candle_time) : completed >= 0 ? when(candles[completed].time) : '—'}</span>
        <span>Cache: {(metadata.source_cache_status || 'not reported').replace(/_/g, ' ')}</span>
        <span>History: {(metadata.quality?.history_completeness || 'not reported').replace(/_/g, ' ')}</span>
        {metadata.quality?.model_eligible_candle_count !== undefined
          ? <span>Forecast-eligible: <b>{Number(metadata.quality.model_eligible_candle_count).toLocaleString()}</b></span>
          : <span>Forecast eligibility: not certified by this provider path</span>}
      </div>
      {metadata.history_mode === 'component_history' && <p className="ec-warn">Historical component BID envelope: chart/reference only. It has no synchronized synthetic ASK history, is not compatible with live BiQuote updates, and currently contributes zero forecast-model observations.</p>}
      {metadata.source_semantics?.price && <p>{metadata.source_semantics.price}</p>}
      {metadata.source_semantics?.high_low_semantics && <p>{metadata.source_semantics.high_low_semantics}</p>}
      {metadata.price_basis && <p>Price basis: {metadata.price_basis.replace(/_/g, ' ')}</p>}
      {metadata.source_semantics?.volume && <p>{metadata.source_semantics.volume}</p>}
      {metadata.source_semantics?.source_independence && <p>{metadata.source_semantics.source_independence}</p>}
      {Number(metadata.quality?.requested_candle_count ?? 5000) > completed + 1 && <p className="ec-warn">This source returned {(completed + 1).toLocaleString()} completed candles, fewer than the requested history. The chart will not pad or invent missing bars.</p>}
    </div>}
    <div className="ec-bar" aria-label="Visible date window">
      <span className="ec-status">VISIBLE WINDOW</span>
      {(['1D', '1W', '1M', '3M', 'ALL'] as const).map((windowName) => chip(windowName, null, () => {
        if (windowName === 'ALL') setView(clampView(n + HORIZON[tf] + 2, n + HORIZON[tf] + 2));
        else {
          const days = { '1D': 1, '1W': 5, '1M': 22, '3M': 66 }[windowName];
          const barsPerDay = { M15: 96, H1: 24, H4: 6, D1: 1 }[tf];
          setView(clampView(n + 2, days * barsPerDay + 2));
        }
      }, n === 0))}
    </div>
    <div className="ec-bar" aria-label="Tools">
      {chip('Zoom in', null, () => zoom(0.7))}
      {chip('Zoom out', null, () => zoom(1.4))}
      {chip('Latest', null, () => setView(clampView(n + HORIZON[tf] + 2, view.bars)))}
      {chip('All history', null, () => setView(clampView(n + HORIZON[tf] + 2, n + HORIZON[tf] + 2)), n === 0)}
      {chip('Level', tool === 'hline', () => pick('hline'))}
      {chip('Trend line', tool === 'trend', () => pick('trend'))}
      {chip('Box', tool === 'box', () => pick('box'))}
      {chip('Measure', tool === 'measure', () => pick('measure'))}
      {chip('Undo', null, () => setDrawings((d) => d.slice(0, -1)), !drawings.length)}
      {chip('Clear', null, () => setDrawings([]), !drawings.length)}
      {chip(big ? 'Close big chart' : 'Big chart', big, () => setBig(!big))}
    </div>
    <div className="ec-bar" aria-label="Indicators">{(Object.keys(NAMES) as (keyof Toggles)[]).map((k) => { const available = k === 'ticks' ? hasTickCounts : k === 'bidask' ? hasBidAsk : k === 'vwap' ? hasVwap : k === 'sar' ? hasSar : k === 'adx' ? hasAdx : k === 'stochastic' ? hasStochastic : k === 'cci' ? hasCci : true; const label = !available ? NAMES[k] + (k === 'vwap' ? ' (no volume)' : ' (not supplied)') : NAMES[k]; return chip(label, on[k], () => toggle(k), !available); })}</div>

    <div className="ec-main">
      <section className="ec-card">
        <div className="ec-read">
          <CandleReadout bar={bar} loading={loading} error={error} when={when}/>
        </div>
        <div className="ec-stage">
          <canvas ref={canvas} className="ec-canvas" tabIndex={0} role="img" aria-label={`${brand} ${tf} candlestick chart`}
            onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={(e) => pointers.current.delete(e.pointerId)}
            onPointerLeave={(e) => { if (e.pointerType === 'mouse') setCross(null); }}
            onKeyDown={(e) => {
              if (e.key === 'ArrowLeft') setView(clampView(view.end - 5, view.bars));
              else if (e.key === 'ArrowRight') setView(clampView(view.end + 5, view.bars));
              else if (e.key === '+') zoom(0.8);
              else if (e.key === '-') zoom(1.25);
              else return;
              e.preventDefault();
            }}/>
          {error && <div className="ec-error" role="alert"><p>{error}</p>{chip('Try again', null, () => setReload((v) => v + 1))}</div>}
        </div>
        <div className="ec-replay">
          {chip('◀ Step', null, () => goReplay(origin - HORIZON[tf]), n <= MIN_HISTORY)}
          <input type="range" aria-label="Replay position" min={Math.min(MIN_HISTORY - 1, Math.max(0, n - 1))} max={Math.max(0, n - 1)} value={Math.max(0, origin)} disabled={n <= MIN_HISTORY} onChange={(e) => goReplay(Number(e.target.value))}/>
          {chip('Step ▶', null, () => goReplay(origin + HORIZON[tf]), replay === null)}
          {chip('Now', null, () => { setReplay(null); setView(clampView(n + HORIZON[tf] + 2, view.bars)); }, replay === null)}
        </div>
        <div className="ec-hint">{hint}</div>
      </section>

      <aside className="ec-side">
        <div className="ec-card ec-pad"><h3>Where price is likely to be</h3>
          {end ? <>
            <p><b>No-drift range.</b> The centre is the last completed candle close; the bands describe historical uncertainty around an unchanged-price centre. Target: <b>{when(end.time)}</b>.</p>
            <div className="ec-row"><span>50% range</span><span>{end.lower50.toFixed(5)} – {end.upper50.toFixed(5)}</span></div>
            <div className="ec-row"><span>90% range</span><span>{end.lower90.toFixed(5)} – {end.upper90.toFixed(5)}</span></div>
            <div className="ec-row"><span>No-drift centre</span><span>{end.median.toFixed(5)}</span></div>
            <p className="ec-muted">Saved at candle close {savedRange?.origin_candle_open_utc ? when(savedRange.origin_candle_open_utc) : ''}. Refreshes never rewrite this forecast.</p>
          </> : <p className="ec-muted">
            {!on.forecast ? 'Turn on Likely range.' :
              replay !== null ? 'The live saved range is hidden during historical replay.' :
              savedRange?.status === 'collecting_calibration' ? 'Collecting enough prior, source-specific calibration outcomes. No range is shown until it is supported.' :
              savedRange?.status === 'insufficient_history' ? 'At least 630 eligible completed H1 candles are required for 20 non-overlapping calibration windows.' :
              savedRange?.status === 'journal_unavailable' ? 'The backend range journal is temporarily unavailable; no browser-generated substitute is used.' :
              savedRange?.status === 'invalid_history' ? 'This source history failed range validation.' :
              'The backend has not saved a likely-range forecast for this closed candle yet.'}
          </p>}
          {server && replay === null && server.points.slice(-1).map((p) => <div className="ec-row" key="server"><span>{server.label}, separate model feed</span><span>{p.lower90.toFixed(5)} – {p.upper90.toFixed(5)}</span></div>)}
        </div>
        {events.length > 0 && <div className="ec-card ec-pad"><h3>Calendar</h3>{events.map((e) => <div className="ec-row" key={e.time + e.title}><span>{e.title}</span><span>{when(e.time)}</span></div>)}</div>}
      </aside>
    </div>

    <section className="ec-card ec-pad ec-track-record" aria-label="Likely range track record">
      <h3>Track record</h3>
      {savedRange?.track_record ? <>
        <p className={savedRange.track_record.status === 'provisional' ? 'ec-warn' : 'ec-up'}>
          {savedRange.track_record.status === 'provisional'
            ? `Provisional: fewer than ${savedRange.track_record.minimum_independent_outcomes ?? 30} independent outcomes.`
            : 'At least 30 independent outcomes are available for review.'}
        </p>
        <div className="ec-track-grid">
          <div><span>Forecasts scored</span><b>{savedRange.track_record.forecasts_scored ?? 0}</b></div>
          <div><span>Independent outcomes</span><b>{savedRange.track_record.forecasts_independent ?? 0}</b></div>
          <div><span>Overlapping forecasts</span><b>{savedRange.track_record.overlapping_forecasts ?? 0}</b></div>
          <div><span>50% range held</span><b>{savedRange.track_record.coverage_50 == null ? '—' : `${(savedRange.track_record.coverage_50 * 100).toFixed(1)}%`}</b></div>
          <div><span>90% range held</span><b>{savedRange.track_record.coverage_90 == null ? '—' : `${(savedRange.track_record.coverage_90 * 100).toFixed(1)}%`}</b></div>
          <div><span>Mean 50% interval score · lower is better</span><b>{savedRange.track_record.mean_interval_score_50_pips == null ? '—' : `${savedRange.track_record.mean_interval_score_50_pips.toFixed(1)} pips`}</b></div>
          <div><span>Mean 90% interval score · lower is better</span><b>{savedRange.track_record.mean_interval_score_90_pips == null ? '—' : `${savedRange.track_record.mean_interval_score_90_pips.toFixed(1)} pips`}</b></div>
        </div>
        {(savedRange.track_record.worst_misses?.length ?? 0) > 0 && <>
          <h4>Worst misses</h4>
          {savedRange.track_record.worst_misses!.map((miss, index) => <div className="ec-row" key={miss.issued_at ?? index}>
            <span>{miss.target_candle_open_utc ? when(miss.target_candle_open_utc) : miss.issued_at ? when(miss.issued_at) : 'Date unavailable'}</span>
            <span>{miss.interval_score_90_pips == null ? '—' : `90% score ${miss.interval_score_90_pips.toFixed(1)} pips`}{miss.outside_90 ? ' · outside 90%' : ''}</span>
          </div>)}
        </>}
      </> : <p className="ec-muted">No saved range outcomes have been scored for this exact source, route, history mode and timeframe yet.</p>}
    </section>

    {savedRange?.monthly_review && <section className="ec-card ec-pad ec-monthly-review" aria-label="Monthly range review">
      <h3>Monthly review</h3>
      <p className={savedRange.monthly_review.status === 'provisional' ? 'ec-warn' : 'ec-muted'}>
        {savedRange.monthly_review.status === 'provisional'
          ? 'Provisional: fewer than 30 independent outcomes in this review window.'
          : 'Reviewable evidence window. Suggestions are not applied automatically.'}
      </p>
      <p className="ec-muted">Volatility, trading session and EUR/USD news-day slices. Recommendations are review-only; automatic model or range changes are disabled.</p>
      {(savedRange.monthly_review.segments ?? []).map((segment) => <div className="ec-review-segment" key={segment.segment}>
        <b>{segment.segment.replace(/_/g, ' ')}</b>
        <div className="ec-row"><span>Independent outcomes / scored</span><span>{segment.forecasts_independent ?? 0} / {segment.forecasts_scored ?? 0}</span></div>
        <div className="ec-row"><span>50% / 90% coverage</span><span>{segment.coverage_50 == null ? '—' : `${(segment.coverage_50 * 100).toFixed(1)}%`} / {segment.coverage_90 == null ? '—' : `${(segment.coverage_90 * 100).toFixed(1)}%`}</span></div>
        <div className="ec-row"><span>90% interval score · lower is better</span><span>{segment.mean_interval_score_90_pips == null ? '—' : `${segment.mean_interval_score_90_pips.toFixed(1)} pips`}</span></div>
        {segment.proposal && <p className="ec-muted">{segment.proposal}</p>}
        <p className="ec-muted">Provisional: {(segment.forecasts_independent ?? 0) < (segment.minimum_independent_outcomes ?? 30) ? 'yes' : 'no'}. No automatic changes applied.</p>
      </div>)}
    </section>}
  </div>;
}
