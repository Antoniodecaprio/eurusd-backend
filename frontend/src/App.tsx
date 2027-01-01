import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  Activity, AlertTriangle, ArrowDownRight, ArrowUpRight, BarChart3,
  BrainCircuit, CandlestickChart, CheckCircle2, Clock3, Database, Download,
  ExternalLink, FlaskConical, Gauge, LayoutDashboard, RefreshCw,
  ShieldCheck, Wifi, WifiOff, Cpu, Globe2, Network, Workflow,
} from 'lucide-react';
import ExtendedWorkspace from './ExtendedWorkspace';
import { ChartAnalysisPanel, EurUsdChart, ForecastPathChart, createV6Adapter, type ChartSourceMetadata } from './eurusd-chart';

const chartAdapter = createV6Adapter();

type Tab = 'Overview' | 'Forecast' | 'Charts' | 'Intelligence' | 'Research' | 'Macro' | 'Synthetic' | 'Models' | 'Operations';
type Json = Record<string, any>;
type SafeResult = { data: Json | null; error: string | null };
type PromptEvent = Event & {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed'; platform: string }>;
};
type Candle = { time: string; open: number; high: number; low: number; close: number; is_forming?: boolean; is_complete?: boolean };
type IndicatorPoint = { time: string; [key: string]: string | number | null | undefined };
type ForecastPoint = { timestamp: string; median_price: number; lower_50?: number; upper_50?: number; lower_90?: number; upper_90?: number };

const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'https://eurusd-v6-staging-keiu.onrender.com').replace(/\/$/, '');
const CURRENCY_DERIVED_ROUTES: Record<string, string> = {
  GBP: 'EUR/GBP × GBP/USD',
  JPY: 'EUR/JPY ÷ USD/JPY',
  CHF: 'EUR/CHF ÷ USD/CHF',
};
const NAV: { name: Tab; label: string; icon: typeof LayoutDashboard; description: string }[] = [
  { name: 'Overview', label: 'Overview', icon: LayoutDashboard, description: 'System and market conditions' },
  { name: 'Forecast', label: 'Forecast', icon: Activity, description: 'Probabilistic price paths and decision evidence' },
  { name: 'Charts', label: 'Charts', icon: CandlestickChart, description: 'Switch between currency-derived, Twelve Data and Dukascopy EUR/USD candles' },
  { name: 'Intelligence', label: 'Intelligence', icon: BrainCircuit, description: 'Currency strength and autonomous model health' },
  { name: 'Research', label: 'Research', icon: FlaskConical, description: 'Forecast Arena, validation and model scores' },
  { name: 'Macro', label: 'Macro', icon: Globe2, description: 'Economic releases, rates and source-stamped macro context' },
  { name: 'Synthetic', label: 'Synthetic FX', icon: Network, description: 'Cross-rate reconstruction and synthetic market-data research' },
  { name: 'Models', label: 'Model Lab', icon: Cpu, description: 'Adaptive accuracy, mathematical benchmarks and validation' },
  { name: 'Operations', label: 'Operations', icon: Workflow, description: 'Runtime, schedulers, provider evidence and system architecture' },
];

function tabFromHash(): Tab {
  const candidate = window.location.hash.replace(/^#/, '').toLowerCase();
  return NAV.find((item) => item.name.toLowerCase() === candidate)?.name || 'Overview';
}

async function requestJson(path: string): Promise<Json> {
  const requestUrl = path.startsWith('/api/') ? path : API_BASE + path;
  const response = await fetch(requestUrl, { headers: { Accept: 'application/json' } });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = payload?.detail;
    const message = typeof detail === 'string' ? detail : detail ? JSON.stringify(detail) : 'HTTP ' + response.status;
    throw new Error(message);
  }
  return payload;
}

async function safeRequest(path: string): Promise<SafeResult> {
  try { return { data: await requestJson(path), error: null }; }
  catch (error) { return { data: null, error: error instanceof Error ? error.message : 'Request failed' }; }
}

function pct(value: unknown, digits = 1): string {
  if (value === null || value === undefined || value === '') return '—';
  const number = Number(value);
  return Number.isFinite(number) ? (number * 100).toFixed(digits) + '%' : '—';
}
function price(value: unknown): string {
  if (value === null || value === undefined || value === '') return '—';
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(5) : '—';
}
function numberText(value: unknown, digits = 1): string {
  if (value === null || value === undefined || value === '') return '—';
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : '—';
}
function pips(value: unknown): string {
  const number = Number(value);
  return Number.isFinite(number) ? (number > 0 ? '+' : '') + number.toFixed(1) + ' pips' : '—';
}
function ageText(value: unknown): string {
  const seconds = Number(value);
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  if (seconds < 90) return Math.round(seconds) + ' sec';
  if (seconds < 5400) return Math.round(seconds / 60) + ' min';
  return (seconds / 3600).toFixed(1) + ' hr';
}
function localTime(value: unknown): string {
  if (!value) return '—';
  const date = new Date(String(value));
  return Number.isNaN(date.getTime()) ? String(value) : new Intl.DateTimeFormat('en-UG', {
    timeZone: 'Africa/Kampala', dateStyle: 'medium', timeStyle: 'short',
  }).format(date) + ' EAT';
}
function labelize(value: unknown): string {
  return String(value ?? '—').replace(/_/g, ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
}
function metricCount(value: Json | null | undefined): string {
  if (!value) return '—';
  const count = value.effective_independent_count ?? value.independent_count ?? value.scored_count ?? value.n ?? value.count;
  return Number.isFinite(Number(count)) ? String(count) : '—';
}

function MetricCard({ label, value, note, tone = 'normal' }: { label: string; value: string; note?: string; tone?: 'normal' | 'good' | 'warn' | 'bad' }) {
  return <article className={'metric-card ' + tone}><span className="metric-label">{label}</span><strong>{value}</strong>{note && <small>{note}</small>}</article>;
}
function SectionHeading({ title, note, action }: { title: string; note?: string; action?: ReactNode }) {
  return <div className="section-heading"><div><h2>{title}</h2>{note && <p>{note}</p>}</div>{action}</div>;
}
function StatusTag({ value }: { value: unknown }) {
  const text = String(value ?? 'unknown').toLowerCase();
  const tone = ['ready', 'available', 'online', 'operational', 'success', 'healthy'].includes(text) ? 'good'
    : ['stale', 'degraded', 'partial', 'warming', 'market_closed', 'awaiting_data'].includes(text) ? 'warn'
    : ['failed', 'error', 'offline', 'unavailable', 'stalled'].includes(text) ? 'bad' : 'neutral';
  return <span className={'status-tag ' + tone}>{labelize(value)}</span>;
}
function Panel({ title, note, children, className = '' }: { title?: string; note?: string; children: ReactNode; className?: string }) {
  return <section className={'panel ' + className}>{(title || note) && <div className="panel-title"><div>{title && <h3>{title}</h3>}{note && <p>{note}</p>}</div></div>}{children}</section>;
}
function Problem({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return <div className="problem"><AlertTriangle size={18}/><div><strong>Data could not be loaded</strong><p>{message}</p><small>Check the V6 API connection and the Cloudflare site's allowed CORS origin.</small></div>{onRetry && <button className="button secondary" onClick={onRetry}>Retry</button>}</div>;
}
function Loading({ text = 'Loading live V6 data…' }: { text?: string }) {
  return <div className="loading-state"><span className="loader"/><span>{text}</span></div>;
}
function Empty({ title, body }: { title: string; body: string }) {
  return <div className="empty-state"><Gauge size={22}/><strong>{title}</strong><p>{body}</p></div>;
}
function JsonDetails({ title, value }: { title: string; value: unknown }) {
  if (value === undefined || value === null) return null;
  return <details className="json-details"><summary>{title}</summary><pre>{JSON.stringify(value, null, 2)}</pre></details>;
}




function App() {
  const [activeTab, setActiveTab] = useState<Tab>(() => tabFromHash());
  const [data, setData] = useState<Partial<Record<Tab, Json>>>({});
  const [chartRefreshSignal, setChartRefreshSignal] = useState(0);
  const [chartAnalysis, setChartAnalysis] = useState<ChartSourceMetadata | null>(null);
  const [errors, setErrors] = useState<Partial<Record<Tab, string>>>({});
  const [loadingTab, setLoadingTab] = useState<Tab | null>(null);
  const [updatedAt, setUpdatedAt] = useState<Partial<Record<Tab, Date>>>({});
  const handleChartAnalysis = useCallback((value: ChartSourceMetadata | null) => {
    setChartAnalysis(value);
    if (value) setUpdatedAt((previous) => ({ ...previous, Charts: new Date() }));
  }, []);
  const handleChartLoading = useCallback((loading: boolean) => {
    setLoadingTab(loading ? 'Charts' : null);
  }, []);
  const [forecastTf, setForecastTf] = useState('H1');
  const [forecastHorizon, setForecastHorizon] = useState('72');
  const [researchHorizon, setResearchHorizon] = useState<'24' | '72'>('72');
  const [chartTf, setChartTf] = useState('H1');
  const [chartProvider, setChartProvider] = useState('currency_derived');
  const [chartRoute, setChartRoute] = useState('GBP');
  const [chartRange, setChartRange] = useState('1W');
  const [showEma20, setShowEma20] = useState(true);
  const [showEma50, setShowEma50] = useState(true);
  const [showEma200, setShowEma200] = useState(false);
  const [showBollinger, setShowBollinger] = useState(false);
  const [showKeltner, setShowKeltner] = useState(false);
  const [showDonchian, setShowDonchian] = useState(false);
  const [showSar, setShowSar] = useState(false);
  const [showSma, setShowSma] = useState(false);
  const [showWma, setShowWma] = useState(false);
  const [showIchimoku, setShowIchimoku] = useState(false);
  const [showVwap, setShowVwap] = useState(false);
  const [validation, setValidation] = useState<Json | null>(null);
  const [validationError, setValidationError] = useState('');
  const [validationLoading, setValidationLoading] = useState(false);
  const [arimaValidation, setArimaValidation] = useState<Json | null>(null);
  const [arimaValidationError, setArimaValidationError] = useState('');
  const [arimaValidationLoading, setArimaValidationLoading] = useState(false);
  const [installPrompt, setInstallPrompt] = useState<PromptEvent | null>(null);
  const [installHint, setInstallHint] = useState(false);
  const [isStandalone, setIsStandalone] = useState(false);
  const [modelRuns, setModelRuns] = useState<Record<string, Json>>({});
  const [modelRunErrors, setModelRunErrors] = useState<Record<string, string>>({});
  const [modelRunLoading, setModelRunLoading] = useState('');

  async function loadTab(tab: Tab, force = false, researchHorizonOverride?: '24' | '72') {
    if (!force && data[tab]) return;
    setLoadingTab(tab);
    setErrors((previous) => ({ ...previous, [tab]: '' }));
    try {
      let result: Json = {};
      if (tab === 'Overview') {
        const [health, status, quality, aire, snapshot] = await Promise.all([
          safeRequest('/health'), safeRequest('/v6/status'),
          safeRequest('/v6/market-quality'), safeRequest('/v6/aire/health'),
          safeRequest('/v6/market-snapshot-lite?timeframes=H1&limit=2'),
        ]);
        result = { health: health.data, status: status.data, quality: quality.data, aire: aire.data, latestMarket: snapshot.data,
          errors: { health: health.error, status: status.error, quality: quality.error, aire: aire.error, latestMarket: snapshot.error } };
        if (![health, status, quality, aire, snapshot].some((item) => item.data)) throw new Error([health, status, quality, aire, snapshot].map((item) => item.error).filter(Boolean).join(' · ') || 'No V6 service response');
      } else if (tab === 'Forecast') {
        const path = '/v6/forecast-path?timeframe=' + encodeURIComponent(forecastTf) +
          '&horizon_bars=' + encodeURIComponent(forecastHorizon) + '&simulations=1000';
        const fetched = await safeRequest(path);
        if (!fetched.data) throw new Error(fetched.error || 'Forecast path unavailable');
        result = fetched.data;
      } else if (tab === 'Charts') {
        const query = '?provider=' + encodeURIComponent(chartProvider) + '&route=' + encodeURIComponent(chartRoute) + '&timeframe=' + encodeURIComponent(chartTf) + '&limit=5000';
        const fetched = await safeRequest('/api/v6/synthetic-fx/chart-analysis' + query);
        if (!fetched.data) throw new Error(fetched.error || labelize(chartProvider) + ' chart analysis unavailable');
        // Keep both slots on the same immutable response while the view uses its
        // candle and analysis subcontracts. This prevents a second provider fetch.
        result = { candles: fetched.data, analysis: fetched.data, errors: { candles: null, analysis: null } };
      } else if (tab === 'Intelligence') {
        const [currency, aire, memory, focus] = await Promise.all([
          safeRequest('/v6/research/currency-forecast?timeframe=H1&horizon_bars=72'),
          safeRequest('/v6/aire/health'),
          safeRequest('/v6/intelligence/memory'),
          safeRequest('/v6/intelligence/focus'),
        ]);
        result = { currency: currency.data, aire: aire.data, memory: memory.data, focus: focus.data, errors: { currency: currency.error, aire: aire.error, memory: memory.error, focus: focus.error } };
        if (![currency, aire, memory, focus].some((item) => item.data)) throw new Error([currency, aire, memory, focus].map((item) => item.error).filter(Boolean).join(' · ') || 'Intelligence data unavailable');
      } else if (tab === 'Research') {
        const horizon = researchHorizonOverride ?? researchHorizon;
        const [history, leaderboard] = await Promise.all([
          safeRequest('/v6/arena/history?days=56&limit=250&horizon_bars=' + horizon),
          safeRequest('/v6/arena/leaderboard?days=56&limit=1000&horizon_bars=' + horizon),
        ]);
        result = { history: history.data, leaderboard: leaderboard.data, errors: { history: history.error, leaderboard: leaderboard.error }, horizon_bars: Number(horizon) };
        if (!history.data && !leaderboard.data) throw new Error([history.error, leaderboard.error].filter(Boolean).join(' · ') || 'Research records unavailable');
      } else if (tab === 'Macro') {
        const [macro, market] = await Promise.all([safeRequest('/v6/macro-context?days=7'), safeRequest('/v6/market-snapshot-lite?timeframes=H1')]);
        result = { macro: macro.data, market: market.data, errors: { macro: macro.error, market: market.error } };
        if (!macro.data && !market.data) throw new Error([macro.error, market.error].filter(Boolean).join(' · ') || 'Macro context unavailable');
      } else if (tab === 'Synthetic') {
        const synthetic = await safeRequest('/v6/synthetic-fx/status');
        result = { synthetic: synthetic.data, errors: { synthetic: synthetic.error } };
        if (!synthetic.data) throw new Error(synthetic.error || 'Synthetic FX status unavailable');
      } else if (tab === 'Models') {
        const [status, aire] = await Promise.all([safeRequest('/v6/status'), safeRequest('/v6/aire/health')]);
        result = { status: status.data, aire: aire.data, errors: { status: status.error, aire: aire.error } };
        if (!status.data && !aire.data) throw new Error([status.error, aire.error].filter(Boolean).join(' · ') || 'Model registry unavailable');
      } else if (tab === 'Operations') {
        const [runtime, architecture, quality] = await Promise.all([safeRequest('/v6/ops/runtime'), safeRequest('/v6/aire/architecture'), safeRequest('/v6/market-quality')]);
        result = { runtime: runtime.data, architecture: architecture.data, quality: quality.data, errors: { runtime: runtime.error, architecture: architecture.error, quality: quality.error } };
        if (![runtime, architecture, quality].some((item) => item.data)) throw new Error([runtime, architecture, quality].map((item) => item.error).filter(Boolean).join(' · ') || 'Operations diagnostics unavailable');
      }
      setData((previous) => ({ ...previous, [tab]: result }));
      setUpdatedAt((previous) => ({ ...previous, [tab]: new Date() }));
    } catch (error) {
      setErrors((previous) => ({ ...previous, [tab]: error instanceof Error ? error.message : 'Request failed' }));
    } finally {
      setLoadingTab(null);
    }
  }

  function openTab(tab: Tab) {
    if (window.location.hash !== '#' + tab.toLowerCase()) {
      window.location.hash = tab.toLowerCase();
    }
    setActiveTab(tab);
  }
  function refreshActive() { if (activeTab === 'Charts') setChartRefreshSignal((v) => v + 1); else void loadTab(activeTab, true); }

  useEffect(() => {
    if (!window.location.hash) window.history.replaceState(null, '', '#overview');
    const syncTabFromUrl = () => setActiveTab(tabFromHash());
    window.addEventListener('hashchange', syncTabFromUrl);
    window.addEventListener('popstate', syncTabFromUrl);
    return () => {
      window.removeEventListener('hashchange', syncTabFromUrl);
      window.removeEventListener('popstate', syncTabFromUrl);
    };
  }, []);
  useEffect(() => {
    // The custom canvas component owns its source/timeframe loading lifecycle.
    if (activeTab !== 'Charts' && !data[activeTab]) void loadTab(activeTab);
  }, [activeTab]);
  useEffect(() => {
    const capture = (event: Event) => {
      event.preventDefault();
      setInstallPrompt(event as PromptEvent);
    };
    const installed = () => { setIsStandalone(true); setInstallPrompt(null); };
    setIsStandalone(window.matchMedia('(display-mode: standalone)').matches || (navigator as any).standalone === true);
    window.addEventListener('beforeinstallprompt', capture);
    window.addEventListener('appinstalled', installed);
    if ('serviceWorker' in navigator) {
      window.addEventListener('load', () => { void navigator.serviceWorker.register('/sw.js').catch(() => undefined); }, { once: true });
    }
    return () => {
      window.removeEventListener('beforeinstallprompt', capture);
      window.removeEventListener('appinstalled', installed);
    };
  }, []);

  async function installApp() {
    if (installPrompt) {
      await installPrompt.prompt();
      const choice = await installPrompt.userChoice;
      if (choice.outcome === 'accepted') setInstallPrompt(null);
      return;
    }
    setInstallHint((value) => !value);
  }

  async function runModelCheck(key: string, path: string) {
    setModelRunLoading(key);
    setModelRunErrors((previous) => ({ ...previous, [key]: '' }));
    try {
      let result = await requestJson(path);
      if (key === 'msm') {
        let attempts = 0;
        while (['queued', 'computing'].includes(String(result.status)) && attempts < 24) {
          attempts += 1;
          await new Promise((resolve) => window.setTimeout(resolve, 5000));
          result = await requestJson(path);
        }
        if (['queued', 'computing'].includes(String(result.status))) {
          setModelRunErrors((previous) => ({ ...previous, [key]: 'The background job is still ' + result.status + ' after two minutes. The latest queue status is preserved below; run again to refresh it.' }));
        }
      }
      setModelRuns((previous) => ({ ...previous, [key]: result }));
    } catch (error) {
      setModelRunErrors((previous) => ({ ...previous, [key]: error instanceof Error ? error.message : 'Research request failed' }));
    } finally {
      setModelRunLoading('');
    }
  }

  async function runValidation() {
    setValidationLoading(true);
    setValidationError('');
    try {
      const result = await requestJson('/v6/forecast-validation?timeframe=H1&max_origins=60');
      setValidation(result);
    } catch (error) {
      setValidationError(error instanceof Error ? error.message : 'Validation request failed');
    } finally {
      setValidationLoading(false);
    }
  }

  async function runArimaValidation() {
    setArimaValidationLoading(true);
    setArimaValidationError('');
    try {
      const result = await requestJson('/v6/research/arima-rolling-backtest?timeframe=H1&horizon_bars=72&origins=4');
      setArimaValidation(result);
    } catch (error) {
      setArimaValidationError(error instanceof Error ? error.message : 'ARIMA walk-forward request failed');
    } finally {
      setArimaValidationLoading(false);
    }
  }

  const overview = data.Overview;
  const forecast = data.Forecast;
  const chart = data.Charts;
  const intelligence = data.Intelligence;
  const research = data.Research;
  const apiHealth = overview?.health?.status;
  const apiTone = apiHealth === 'ok' || apiHealth === 'healthy' ? 'good' : errors.Overview ? 'bad' : 'neutral';
  const currentLabel = NAV.find((item) => item.name === activeTab)?.description || '';
  const lastUpdated = updatedAt[activeTab];
  const mobileIos = /iphone|ipad|ipod/i.test(navigator.userAgent) && !(window.matchMedia('(display-mode: standalone)').matches);

  const qualityRows = overview?.quality?.timeframes || {};
  const forecastRows: ForecastPoint[] = forecast?.forecast_path || [];
  const candles: Candle[] = chart?.candles?.candles || [];
  const analysis = chart?.analysis || {};
  const currency = intelligence?.currency || {};
  const aire = intelligence?.aire || overview?.aire || {};
  const ranking = research?.leaderboard?.ranking || [];
  const modelRows = aire?.model_health?.models || [];
  const analysisBars: Candle[] = candles;
  const indicatorRows: IndicatorPoint[] = useMemo(() => {
    const rows = Array.isArray(analysis.indicator_series) ? analysis.indicator_series : [];
    return rows.filter((point: any) => point && typeof point.time === 'string').map((point: any) => ({
      time: point.time,
      ema20: point.ema20, ema50: point.ema50, ema200: point.ema200,
      bbUpper: point.bollinger_upper, bbMiddle: point.bollinger_middle, bbLower: point.bollinger_lower,
      kelUpper: point.keltner_upper, kelMiddle: point.keltner_middle, kelLower: point.keltner_lower,
      donUpper: point.donchian_upper, donLower: point.donchian_lower, sar: point.parabolic_sar,
      sma20: point.sma20, sma50: point.sma50, wma20: point.wma20,
      tenkan: point.ichimoku_tenkan, kijun: point.ichimoku_kijun,
      spanA: point.ichimoku_span_a_unshifted, spanB: point.ichimoku_span_b_unshifted,
      stochasticK: point.stochastic_k14, stochasticD: point.stochastic_d3, cci20: point.cci20,
      rsi14: point.rsi14, macd: point.macd, macdSignal: point.macd_signal, macdHistogram: point.macd_histogram,
      adx14: point.adx14, plusDi14: point.plus_di14, minusDi14: point.minus_di14,
      atr14: point.atr14, rollingVwap24: point.rolling_vwap24,
    }));
  }, [analysis]);
  const latestStudies = analysis;
  const structureRows = analysis.structure?.support_resistance_levels || [];
  const structureLevels = useMemo(() => {
    const fallbackLevels = [
      ...(analysis.structure?.nearest_supports || []).map((item: any) => ({ ...item, position: 'support' })),
      ...(analysis.structure?.nearest_resistances || []).map((item: any) => ({ ...item, position: 'resistance' })),
    ];
    const availableLevels = structureRows.length ? structureRows : fallbackLevels;
    const supportResistance = availableLevels.slice(0, 6).map((item: any) => ({
      price: Number(item.price), title: item.position === 'resistance' ? 'Resistance' : item.position === 'support' ? 'Support' : 'Structure',
      color: item.position === 'resistance' ? '#b9787d' : '#4b9e8a',
    }));
    const pivots = Object.entries(analysis.structure?.previous_bar_pivots || {})
      .filter(([key]) => ['pivot', 'r1', 's1'].includes(key))
      .map(([key, value]) => ({ price: Number(value), title: 'Pivot ' + key.toUpperCase(), color: '#b18bcb' }));
    const fibonacci = (analysis.structure?.fibonacci?.retracements || [])
      .filter((item: any) => [0.382, 0.5, 0.618].includes(Number(item.ratio)))
      .map((item: any) => ({ price: Number(item.price), title: 'Fib ' + Number(item.ratio).toFixed(3), color: '#7e91c6' }));
    return [...supportResistance, ...pivots, ...fibonacci].filter((item: any) => Number.isFinite(item.price));
  }, [analysis]);
  const rsiStudy = useMemo(() => indicatorRows.map((row) => ({ time: row.time, value: row.rsi14 as number | null })), [indicatorRows]);
  const macdStudy = useMemo(() => indicatorRows.map((row) => ({ time: row.time, value: row.macdHistogram as number | null })), [indicatorRows]);
  const adxStudy = useMemo(() => indicatorRows.map((row) => ({ time: row.time, value: row.adx14 as number | null })), [indicatorRows]);
  const stochasticStudy = useMemo(() => indicatorRows.map((row) => ({ time: row.time, value: row.stochasticK as number | null })), [indicatorRows]);
  const cciStudy = useMemo(() => indicatorRows.map((row) => ({ time: row.time, value: row.cci20 as number | null })), [indicatorRows]);
  const barsPerTradingDay: Record<string, number> = { M15: 96, H1: 24, H4: 6, D1: 1 };
  const tradingDaysInRange: Record<string, number> = { '1D': 1, '1W': 5, '1M': 22, '3M': 66 };
  const chartVisibleBars = chartRange === 'ALL' ? null : (barsPerTradingDay[chartTf] || 24) * (tradingDaysInRange[chartRange] || 5);

  return <div className="app-frame">
    <header className="topbar">
      <a className="brand" href="#" onClick={(event) => { event.preventDefault(); openTab('Overview'); }}>
        <span className="brand-symbol">€</span>
        <span className="brand-copy"><strong>EUR/USD <b>V6</b></strong><small>QUANT RESEARCH TERMINAL</small></span>
      </a>
      <div className="header-center"><span className="pair-chip">EUR / USD</span><span className="environment-chip">STAGING · RESEARCH ONLY</span></div>
      <div className="header-actions">
        <span className={'api-indicator ' + apiTone}><i/>{apiTone === 'good' ? 'API ONLINE' : apiTone === 'bad' ? 'API ISSUE' : 'API CHECK'}</span>
        {!isStandalone && <button className="button install-button" onClick={() => void installApp()}><Download size={15}/><span>Install</span></button>}
        <button className="icon-button" onClick={refreshActive} disabled={loadingTab === activeTab} aria-label="Refresh current workspace"><RefreshCw size={17} className={loadingTab === activeTab ? 'spin' : ''}/></button>
      </div>
    </header>

    {installHint && <div className="install-hint"><div><strong>Install EUR/USD V6</strong><p>{mobileIos ? 'In Safari, tap Share, then Add to Home Screen.' : 'Use your browser menu and choose Install app or Add to Home Screen.'}</p></div><button className="icon-button" onClick={() => setInstallHint(false)} aria-label="Close install instructions">×</button></div>}

    <div className="app-layout">
      <aside className="desktop-sidebar">
        <div className="sidebar-kicker">WORKSPACE</div>
        <nav aria-label="Primary navigation">
          {NAV.map((item) => {
            const Icon = item.icon;
            return <button key={item.name} className={'side-link ' + (activeTab === item.name ? 'active' : '')} onClick={() => openTab(item.name)}>
              <Icon size={18}/><span>{item.label}</span>{activeTab === item.name && <i/>}
            </button>;
          })}
        </nav>
        <div className="sidebar-bottom">
          <div className="research-badge"><ShieldCheck size={16}/><span><strong>Research mode</strong><small>Broker execution disabled</small></span></div>
          <div className="sidebar-version">V6 WEB · BUILD 0.2</div>
        </div>
      </aside>

      <main className="main-content">
        {activeTab === 'Charts' && <section className="workspace-view charts-first">
          <EurUsdChart adapter={chartAdapter} brand="EUR/USD V6" refreshSignal={chartRefreshSignal} onAnalysis={handleChartAnalysis} onLoading={handleChartLoading}/>
          <ChartAnalysisPanel analysis={chartAnalysis}/>
        </section>}
        <div className="page-heading">
          <div><div className="breadcrumb">EUR/USD <span>/</span> V6 <span>/</span> {activeTab.toUpperCase()}</div><h1>{activeTab === 'Overview' ? 'Market overview' : activeTab}</h1><p>{currentLabel}</p></div>
          <div className="page-meta"><span><Clock3 size={14}/>{lastUpdated ? localTime(lastUpdated) : 'Not refreshed yet'}</span><button className="button secondary refresh-label" onClick={refreshActive} disabled={loadingTab === activeTab}><RefreshCw size={14}/>Refresh data</button></div>
        </div>

        {loadingTab === activeTab && <Loading text={activeTab === 'Forecast' ? 'Running the V6 path simulation…' : 'Retrieving V6 service data…'}/>}
        {errors[activeTab] && <Problem message={errors[activeTab] || ''} onRetry={refreshActive}/>}

        {activeTab === 'Overview' && <section className="workspace-view">
          <div className="intro-strip"><div className="intro-icon"><Activity size={19}/></div><div><strong>Decision workspace</strong><p>Market readiness, forecasts and model evidence are separated. A healthy API does not automatically mean a tradeable forecast.</p></div><StatusTag value={overview?.quality?.overall_status || 'awaiting data'}/></div>
          <SectionHeading title="System state" note="Live V6 backend checks"/>
          <div className="metric-grid four">
            <MetricCard label="API SERVICE" value={apiHealth ? labelize(apiHealth) : '—'} note={overview?.health?.version ? 'Version ' + overview.health.version : 'Awaiting health response'} tone={apiTone === 'good' ? 'good' : 'normal'}/>
            <MetricCard label="ENVIRONMENT" value={labelize(overview?.status?.environment)} note={labelize(overview?.status?.mode || '—')}/>
            <MetricCard label="FORECAST ARENA" value={overview?.status?.forecast_arena_enabled ? 'Enabled' : '—'} note={overview?.status?.aire_runtime_enabled ? 'AIRE runtime enabled' : 'Runtime status unavailable'}/>
            <MetricCard label="BROKER EXECUTION" value="Disabled" note="Research and manual review only" tone="warn"/>
          </div>
          <Panel title="Latest H1 research-feed observation" note="Completed provider candle close · not a broker bid/ask quote">
            {(() => {
              const snapshot = overview?.latestMarket || {};
              const item = snapshot.timeframes?.H1 || {};
              const metadata = item.metadata || {};
              const quality = metadata.quality || {};
              const rows = item.candles || [];
              const latest = rows.filter((candle: any) => candle && candle.time && Number.isFinite(Number(candle.close))).slice(-1)[0];
              const stale = Boolean(metadata.stale_cache_fallback || quality.stale || quality.source_cache_fallback);
              return latest ? <div className="latest-market-observation">
                <div className="latest-market-price"><span>EUR / USD</span><strong>{price(latest.close)}</strong><small>{labelize(item.status || 'unknown')} · H1 completed close</small></div>
                <div className="latest-market-meta">
                  <div><small>PROVIDER</small><b>{metadata.source || 'Unknown source'}</b></div>
                  <div><small>BAR TIME</small><b>{localTime(latest.time)}</b></div>
                  <div><small>BAR AGE</small><b>{ageText(quality.age_seconds)}</b></div>
                  <div><small>RETRIEVED</small><b>{localTime(metadata.retrieved_at_utc || snapshot.retrieved_at_utc)}</b></div>
                  <div><small>FEED QUALITY</small><StatusTag value={stale ? 'stale fallback' : quality.ready === true ? 'ready' : item.status || 'unknown'}/></div>
                  <div><small>LAST CANDLE RANGE</small><b>{price(latest.low)} – {price(latest.high)}</b></div>
                </div>
              </div> : <div className="empty-state"><Clock3 size={20}/><strong>H1 reference observation unavailable</strong><p>{item.error || overview?.errors?.latestMarket || 'No completed H1 research-feed candle was returned.'}</p></div>;
            })()}
          </Panel>
          <SectionHeading title="Market-data readiness" note="Four supported horizons, each reported independently" action={<span className="micro-label">SOURCE QUALITY ≠ FORECAST ACCURACY</span>}/>
          {overview?.quality && <div className="timeframe-grid">{['M15', 'H1', 'H4', 'D1'].map((tf) => {
            const item = qualityRows[tf] || {};
            return <article className="timeframe-card" key={tf}>
              <div className="timeframe-top"><strong>{tf}</strong><StatusTag value={item.status || 'unknown'}/></div>
              <div className="timeframe-price">{item.last_candle_close_utc ? localTime(item.last_candle_close_utc) : 'No completed bar'}</div>
              <div className="timeframe-details"><span>Source</span><b>{item.source || '—'}</b></div>
              <div className="timeframe-details"><span>Bar age</span><b>{ageText(item.age_seconds)}</b></div>
              <div className="timeframe-details"><span>Completed candles</span><b>{item.candle_count ?? '—'}</b></div>
              {item.stale_cache_fallback && <p className="warning-inline">Stale provider snapshot fallback</p>}
              {Array.isArray(item.reasons) && item.reasons.length > 0 && <p className="quality-reason">{item.reasons.slice(0, 2).join(' · ')}</p>}
            </article>;
          })}</div>}
          {!overview?.quality && !loadingTab && <Empty title="Market quality unavailable" body="The API did not return its per-timeframe diagnostics."/>}
          <div className="two-column">
            <Panel title="Data-source policy" note="Observed V6 configuration">
              <p className="body-copy">{overview?.status?.market_data_provider || 'Provider policy will appear when the backend responds.'}</p>
              <div className="source-list">
                {Object.entries(overview?.status?.market_data_sources || {}).slice(0, 4).map(([key, value]: [string, any]) =>
                  <div className="source-row" key={key}><span>{labelize(key)}</span><StatusTag value={value?.configured === true || value?.adapter_enabled === true ? 'available' : value?.configured === false ? 'not configured' : value?.role || 'configured'}/></div>)}
              </div>
            </Panel>
            <Panel title="Autonomous research health" note="AIRE scheduler and model telemetry">
              <div className="health-line"><span>Scheduler</span><StatusTag value={aire?.scheduler_status || 'not checked'}/></div>
              <div className="health-line"><span>Model registry</span><StatusTag value={aire?.model_health?.status || 'not checked'}/></div>
              <div className="health-line"><span>Latest Arena cycle</span><b>{localTime(aire?.scheduler_last_arena_cycle_issued_at)}</b></div>
              <div className="health-line"><span>Latest reflection</span><b>{localTime(aire?.scheduler_last_reflection_generated_at)}</b></div>
              {aire?.scheduler_reason && <p className="quality-reason">{aire.scheduler_reason}</p>}
              <button className="text-action" onClick={() => openTab('Intelligence')}>Open intelligence diagnostics <ExternalLink size={13}/></button>
            </Panel>
          </div>
          <div className="disclaimer"><ShieldCheck size={16}/><span>V6 is a research system. Market prices are research-feed references, not broker-executable bid/ask quotes. Forecast probabilities and technical indicators must not be treated as validated trading probabilities.</span></div>
        </section>}

        {activeTab === 'Forecast' && <section className="workspace-view">
          <div className="control-bar"><div className="control-group"><label htmlFor="forecast-tf">TIMEFRAME</label><select id="forecast-tf" value={forecastTf} onChange={(event) => setForecastTf(event.target.value)}><option>M15</option><option>H1</option><option>H4</option><option>D1</option></select></div><div className="control-group"><label htmlFor="forecast-horizon">HORIZON</label><select id="forecast-horizon" value={forecastHorizon} onChange={(event) => setForecastHorizon(event.target.value)}><option value="24">24 bars</option><option value="48">48 bars</option><option value="72">72 bars</option><option value="120">120 bars</option></select></div><button className="button primary" onClick={() => void loadTab('Forecast', true)} disabled={loadingTab === 'Forecast'}><Activity size={15}/>Generate forecast</button></div>
          {forecast && ['closed_weekend', 'closed_holiday'].includes(forecast.market_status?.session_status) && <div className="disclaimer market-closed-notice"><Clock3 size={16}/><span>{forecast.market_status?.message || 'FX market is closed. This research forecast uses the last completed candle.'} {forecast.market_status?.last_completed_candle ? 'Last completed candle: ' + localTime(forecast.market_status.last_completed_candle) + '.' : ''}</span></div>}
          {!forecast && !loadingTab && <Empty title="No forecast loaded" body="Generate a timestamped V6 path. It uses the latest completed research-feed close and a conditional simulation, not a live broker quote."/>}
          {forecast && <><div className="forecast-banner range-first-banner"><div><span className="eyebrow">CONDITIONAL DISTRIBUTION MODEL</span><strong>{labelize(forecast.selected_model || 'unknown')}</strong><small>{forecast.timeframe} · {forecast.simulation?.count || '—'} paths · Origin {localTime(forecast.forecast_origin)}</small></div><div className="direction-withheld"><span>DIRECTIONAL CALL</span><strong>WITHHELD</strong><small>Until out-of-sample evidence beats no-change and passes confirmatory validation.</small></div></div>
            <div className="metric-grid four">
              <MetricCard label="REFERENCE PRICE" value={price(forecast.reference_price)} note="Completed research-feed close"/>
              <MetricCard label="TERMINAL MEDIAN" value={price(forecastRows[forecastRows.length - 1]?.median_price)} note="Conditional median, not a direction call"/>
              <MetricCard label="50% SIMULATED RANGE" value={price(forecastRows[forecastRows.length - 1]?.lower_50) + ' – ' + price(forecastRows[forecastRows.length - 1]?.upper_50)} note="Nominal simulation quantiles · uncalibrated"/>
              <MetricCard label="90% SIMULATED RANGE" value={price(forecastRows[forecastRows.length - 1]?.lower_90) + ' – ' + price(forecastRows[forecastRows.length - 1]?.upper_90)} note="Nominal simulation quantiles · uncalibrated"/>
            </div>
            <Panel title="Forecast distribution fan" note="Median with 50% and 90% model-conditional simulated ranges">
              {forecastRows.length ? <ForecastPathChart referencePrice={Number(forecast.reference_price)} points={forecastRows.filter((r) => r.lower_90 != null && r.upper_90 != null).map((r) => ({ time: r.timestamp, median: r.median_price, lower50: r.lower_50 ?? undefined, upper50: r.upper_50 ?? undefined, lower90: r.lower_90!, upper90: r.upper_90! }))}/> : <Empty title="Forecast path missing" body="The API response did not contain timestamped path rows."/>}
              <div className="chart-legend"><span><i className="legend-median"/>Median simulated path</span><span><i className="legend-band range-90"/>90% outer range</span><span><i className="legend-band range-50"/>50% inner range</span><span><i className="legend-origin"/>Forecast origin</span></div>
              <p className="tiny-note">These are conditional simulation quantiles, not measured 50%/90% coverage guarantees. Walk-forward range calibration is pending.</p>
            </Panel>
            <div className="two-column">
              <Panel title="Range and directional validation" note="The primary output is a range; directional calls require independent evidence">
                <div className="health-line"><span>Directional gate</span><StatusTag value={forecast.decision_diagnostics?.directional_validation_gate?.status || 'not attached'}/></div>
                <div className="health-line"><span>Reference model</span><b>{labelize(forecast.decision_diagnostics?.directional_validation_gate?.reference_model || 'zero return / no change')}</b></div>
                <div className="health-line"><span>Directional call allowed</span><StatusTag value={forecast.decision_diagnostics?.directional_validation_gate?.directional_call_allowed ? 'allowed' : 'withheld'}/></div>
                <div className="health-line"><span>Range calibration</span><StatusTag value={forecast.range_calibration?.status || 'uncalibrated'}/></div>
                <div className="health-line"><span>50% empirical coverage</span><b>{pct(forecast.range_calibration?.empirical_50_coverage)}</b></div>
                <div className="health-line"><span>90% empirical coverage</span><b>{pct(forecast.range_calibration?.empirical_90_coverage)}</b></div>
                <div className="health-line"><span>Conditional P(UP)</span><b>{pct(forecast.terminal_directional_probability?.up)}</b></div>
                <div className="health-line"><span>Execution</span><StatusTag value="disabled"/></div>
                <div className="health-line"><span>Factor scenarios</span><StatusTag value={forecast.factor_forecast_status?.status || 'unavailable'}/></div>
                <p className="body-copy">P(UP) is conditional on the fitted model and is not an empirically validated probability of a profitable move. A directional view remains withheld until out-of-sample skill over no-change passes the statistical and confirmatory gates.</p>
                <JsonDetails title="Directional gate and raw simulation diagnostics" value={{ directional_validation_gate: forecast.decision_diagnostics?.directional_validation_gate, unvalidated_simulation_candidate: forecast.decision_diagnostics?.unvalidated_simulation_candidate, range_calibration: forecast.range_calibration, stage_timings_ms: forecast.stage_timings_ms }}/>
              </Panel>
              <Panel title="Technical context" note="Descriptive indicators, not probability votes">
                <div className="health-line"><span>Trend</span><b>{labelize(forecast.technical_context?.trend?.state)}</b></div>
                <div className="health-line"><span>ADX (14)</span><b>{numberText(forecast.technical_context?.trend?.adx_14)}</b></div>
                <div className="health-line"><span>RSI (14)</span><b>{numberText(forecast.technical_context?.momentum?.rsi_14)}</b></div>
                <div className="health-line"><span>ATR (14)</span><b>{numberText(forecast.technical_context?.volatility?.atr_14_pips)} pips</b></div>
                <div className="health-line"><span>Reversal risk</span><StatusTag value={forecast.technical_context?.reversal_risk_state || 'unavailable'}/></div>
              </Panel>
            </div>
            <div className="disclaimer"><AlertTriangle size={16}/><span>Calibration state: {labelize(forecast.calibration_status || 'unverified')}. This conditional simulation has not established that its probabilities are calibrated or profitable out of sample.</span></div>
            <JsonDetails title="Full forecast diagnostics and model-selection evidence" value={{ fit_diagnostics: forecast.fit_diagnostics, decision_diagnostics: forecast.decision_diagnostics, factor_forecast_status: forecast.factor_forecast_status, data: forecast.data, simulation: forecast.simulation }}/>
          </>}
        </section>}

        {activeTab === 'Intelligence' && <section className="workspace-view">
          <div className="intro-strip"><div className="intro-icon purple"><BrainCircuit size={19}/></div><div><strong>Currency intelligence and AIRE</strong><p>Cross-currency features, cached predictive output and model/scheduler telemetry.</p></div><StatusTag value={currency.status || aire?.status || 'awaiting data'}/></div>
          {!intelligence && !loadingTab && <Empty title="Intelligence data not loaded" body="Open or refresh this workspace to retrieve the persisted currency forecast and AIRE diagnostics."/>}
          {intelligence && <><SectionHeading title="Currency-derived forecast" note="Persisted forecast from the scheduled model fit"/>
            {currency.status === 'warming' || currency.forecast_available === false ? <div className="empty-state"><Clock3 size={22}/><strong>Forecast not available yet</strong><p>{currency.reason || 'No persisted currency forecast is currently available.'}</p></div> :
              currency.status === 'available' ? <><div className="metric-grid four">
                <MetricCard label="PROBABILITY UP" value={pct(currency.probability_up)} note="Model probability; calibration not confirmed"/>
                <MetricCard label="MEDIAN PRICE" value={price(currency.median)} note="Currency-derived model"/>
                <MetricCard label="90% INTERVAL" value={price(currency.interval_90?.lower) + ' – ' + price(currency.interval_90?.upper)} note="Predictive interval"/>
                <MetricCard label="REFERENCE PRICE" value={price(currency.reference_price)} note="Latest aligned market close"/>
              </div>
              <div className="two-column">
                <Panel title="Model validation evidence" note={labelize(currency.diagnostics?.model_family)}>
                  <div className="health-line"><span>Training observations</span><b>{currency.diagnostics?.training_observations ?? '—'}</b></div>
                  <div className="health-line"><span>Validation origins</span><b>{currency.diagnostics?.validation_origin_count ?? '—'}</b></div>
                  <div className="health-line"><span>Random-walk RMSE</span><b>{numberText(currency.diagnostics?.random_walk_baseline_rmse, 6)}</b></div>
                  <div className="health-line"><span>Ensemble promotion</span><StatusTag value={currency.diagnostics?.promotion_state || 'not reported'}/></div>
                  <div className="health-line"><span>Probability calibrated</span><StatusTag value={currency.diagnostics?.probability_calibrated ? 'yes' : 'no'}/></div>
                </Panel>
                <Panel title="Forecast provenance" note="Freshness and underlying data lineage">
                  <div className="health-line"><span>Issued at</span><b>{localTime(currency.issued_at || currency.as_of)}</b></div>
                  <div className="health-line"><span>Cache age</span><b>{ageText(currency.cache?.age_seconds)}</b></div>
                  <div className="health-line"><span>Stale flag</span><StatusTag value={currency.stale ? 'stale' : 'not stale'}/></div>
                  <div className="health-line"><span>Distribution method</span><b>{labelize(currency.diagnostics?.distribution_method)}</b></div>
                </Panel>
              </div></> : <div className="empty-state"><AlertTriangle size={22}/><strong>Currency forecast unavailable</strong><p>{currency.reason || intelligence.errors?.currency || 'No cached forecast was returned.'}</p></div>}
            <div className="two-column">
              <Panel title="Currency-model composition" note="Weights and predictive-distribution diagnostics">
                <div className="health-line"><span>Ensemble shrinkage</span><b>{numberText(currency.diagnostics?.ensemble_shrinkage, 3)}</b></div>
                <div className="health-line"><span>Distribution method</span><b>{labelize(currency.diagnostics?.distribution_method || 'not reported')}</b></div>
                <div className="health-line"><span>OOS residual count</span><b>{currency.diagnostics?.validation_residual_count ?? '—'}</b></div>
                <div className="health-line"><span>Empirical residuals used</span><StatusTag value={currency.diagnostics?.empirical_residual_distribution_used ? 'yes' : 'no'}/></div>
                <div className="health-line"><span>Slow macro vintage policy</span><StatusTag value={currency.diagnostics?.slow_reference_feature_policy?.status || 'not reported'}/></div>
                <div className="weight-list">{Object.entries(currency.diagnostics?.ensemble_weights || {}).map(([name, weight]: [string, any]) => <div className="weight-row" key={name}>
                  <span>{labelize(name)}</span><div className="weight-track"><i style={{ width: (Math.max(0, Math.min(1, Number(weight) || 0)) * 100) + '%' }}/></div><b>{pct(Number(weight))}</b>
                </div>)}</div>
                <p className="tiny-note">These weights describe this persisted fit, not global production weights or proof of predictive superiority.</p>
              </Panel>
              <Panel title="Feature importance" note="Importance within this fitted currency model">
                {(currency.diagnostics?.feature_importance || []).length > 0 ? <div className="importance-list">{currency.diagnostics.feature_importance.slice(0, 10).map((item: any, index: number) => <div className="importance-row" key={item.feature || index}>
                  <span>{labelize(item.feature || 'Feature')}</span><div className="weight-track"><i style={{ width: (Math.max(0, Math.min(1, Number(item.importance) || 0)) * 100) + '%' }}/></div><b>{numberText(item.importance, 3)}</b>
                </div>)}</div> : <p className="body-copy">No feature-importance values were returned for this fit.</p>}
                <p className="tiny-note">Feature importance is model-specific, not a causal effect or directional probability.</p>
              </Panel>
            </div>
            <SectionHeading title="Persistent intelligence memory" note="Provider snapshots and research attention history"/>
            <div className="two-column">
              <Panel title="Market-data snapshots" note={(intelligence.memory?.snapshots || []).length + ' recent records'}>
                {(intelligence.memory?.snapshots || []).length > 0 ? <div className="memory-list">{intelligence.memory.snapshots.slice(0, 8).map((item: any) => <article className="memory-row" key={item.snapshot_id}>
                  <div className="memory-row-head"><strong>{item.symbol || 'EUR/USD'} · {item.timeframe || '—'}</strong><StatusTag value={item.independence_status || 'lineage unknown'}/></div>
                  <div className="memory-row-meta"><span>{item.provider || item.provider_family || 'Unknown provider'}</span><span>{item.observation_count ?? '—'} observations</span><span>{localTime(item.retrieved_at)}</span></div>
                  <small>{item.quality?.ready === true ? 'Quality ready' : item.quality?.status || 'Quality status not reported'} · {item.quality?.stale ? 'stale snapshot' : 'freshness not guaranteed'}</small>
                </article>)}</div> : <div className="empty-state"><Database size={19}/><strong>No stored market snapshots returned</strong><p>Memory may be unavailable or no records are currently stored.</p></div>}
              </Panel>
              <Panel title="Auxiliary source-series snapshots" note={(intelligence.memory?.auxiliary_source_series || []).length + ' recent records'}>
                {(intelligence.memory?.auxiliary_source_series || []).length > 0 ? <div className="memory-list">{intelligence.memory.auxiliary_source_series.slice(0, 8).map((item: any) => <article className="memory-row" key={item.snapshot_id}>
                  <div className="memory-row-head"><strong>{item.series_id || 'Macro series'}</strong><StatusTag value={item.provider || 'unknown source'}/></div>
                  <div className="memory-row-meta"><span>{item.observation_count ?? '—'} observations</span><span>{localTime(item.retrieved_at)}</span></div>
                  <small>{item.first_observation_at || '—'} → {item.last_observation_at || '—'}</small>
                </article>)}</div> : <div className="empty-state"><Database size={19}/><strong>No auxiliary source series</strong><p>No persisted macro/source-series snapshots were returned.</p></div>}
              </Panel>
            </div>
            <div className="two-column">
              <Panel title="Intelligence focus decisions" note={(intelligence.focus?.decisions || []).length + ' recent decisions'}>
                {(intelligence.focus?.decisions || []).length > 0 ? <div className="focus-list">{intelligence.focus.decisions.slice(0, 6).map((decision: any) => <article className="focus-row" key={decision.decision_id}>
                  <div className="memory-row-head"><strong>{labelize(decision.priority || 'unknown priority')} · {labelize(decision.compute_profile || 'standard')}</strong><b>{pct(Number(decision.focus_score))}</b></div>
                  <div className="focus-areas">{(decision.attention_areas || []).map((area: any, index: number) => <span className="focus-chip" key={index}>{labelize(area.area)} · {labelize(area.priority)}</span>)}</div>
                  <small>{localTime(decision.generated_at)} · snapshot {String(decision.snapshot_id || '').slice(0, 12) || '—'}</small>
                </article>)}</div> : <div className="empty-state"><Activity size={19}/><strong>No focus decisions returned</strong><p>The focus engine has no persisted history in this response.</p></div>}
                <div className="governance-strip">
                  <StatusTag value={intelligence.focus?.governance?.forecast_weights_mutable ? 'weights mutable' : 'cannot change weights'}/>
                  <StatusTag value={intelligence.focus?.governance?.standalone_models_can_be_blocked ? 'models can be blocked' : 'cannot block models'}/>
                  <StatusTag value={intelligence.focus?.governance?.trading_enabled ? 'execution enabled' : 'execution disabled'}/>
                </div>
              </Panel>
              <Panel title="Latest AIRE reflection" note="Append-only review of matured Arena evidence">
                {aire?.latest_reflection ? <>
                  <div className="health-line"><span>Generated</span><b>{localTime(aire.latest_reflection.generated_at)}</b></div>
                  <div className="health-line"><span>Matured records</span><b>{aire.latest_reflection.matured_forecast_count ?? aire.latest_reflection.evidence_count ?? '—'}</b></div>
                  <div className="health-line"><span>Production mutation</span><StatusTag value={aire.latest_reflection.can_mutate_production ? 'possible' : 'not permitted'}/></div>
                  <JsonDetails title="Reflection findings, proposals and limitations" value={{ findings: aire.latest_reflection.findings, proposals: aire.latest_reflection.proposals, limitations: aire.latest_reflection.limitations }}/>
                </> : <div className="empty-state"><Clock3 size={19}/><strong>No persisted AIRE reflection</strong><p>The reflection scheduler may not have written a report yet.</p></div>}
              </Panel>
            </div>
            <SectionHeading title="AIRE operations" note="Observed model registry and scheduler evidence"/>
            <div className="metric-grid four">
              <MetricCard label="SCHEDULER" value={labelize(aire?.scheduler_status)} note={aire?.autonomous_scheduler_enabled ? 'Operational evidence present' : 'Not certified operational'} tone={aire?.scheduler_status === 'operational' ? 'good' : 'warn'}/>
              <MetricCard label="MODEL REGISTRY" value={labelize(aire?.model_health?.status)} note={(aire?.model_health?.model_count ?? '—') + ' registered models'}/>
              <MetricCard label="DEGRADED MODELS" value={String(aire?.model_health?.degraded_count ?? '—')} note="Reported by AIRE"/>
              <MetricCard label="AWAITING DATA" value={String(aire?.model_health?.awaiting_data_count ?? '—')} note="Reported by AIRE"/>
            </div>
            {modelRows.length > 0 && <Panel title="Registered model health" note="Model-level telemetry from the latest observed cycle">
              <div className="model-list">{modelRows.map((row: any, index: number) => <div className="model-row" key={row.model_id || row.name || index}><div><strong>{labelize(row.name || row.model_id || row.model)}</strong><small>{row.latest?.cycle_id ? 'Cycle ' + row.latest.cycle_id : row.reason || 'No latest cycle information'}</small></div><StatusTag value={row.health || row.status || 'unknown'}/></div>)}</div>
            </Panel>}
            {aire?.scheduler_reason && <div className="inline-warning"><AlertTriangle size={15}/>{aire.scheduler_reason}</div>}
            <JsonDetails title="Currency strength, pair-source lineage and ablation diagnostics" value={{ currency_strength: currency.diagnostics?.currency_strength, pair_sources: currency.diagnostics?.pair_sources, slow_reference_context: currency.diagnostics?.slow_reference_context, slow_reference_feature_policy: currency.diagnostics?.slow_reference_feature_policy, fractional_feature_ablation: currency.diagnostics?.fractional_feature_ablation, rate_spread_feature_ablation: currency.diagnostics?.rate_spread_feature_ablation }}/>
            <JsonDetails title="AIRE scheduler and model-health diagnostics" value={aire}/>
          </>}
          <div className="disclaimer"><AlertTriangle size={16}/><span>The currency model reports that its probability is not calibrated. Cross-pair returns are correlated exposures, not independent votes. Macroeconomic series are not automatically treated as point-in-time data.</span></div>
        </section>}

        {activeTab === 'Research' && <section className="workspace-view">
          <div className="intro-strip"><div className="intro-icon amber"><FlaskConical size={19}/></div><div><strong>Forecast Arena</strong><p>Model rankings are separated by forecast horizon. Overlapping outcomes are not counted as independent evidence.</p></div><StatusTag value={research?.leaderboard?.champion_status || 'not loaded'}/></div>
          <div className="control-bar arena-horizon-control">
            <div className="control-group"><label htmlFor="arena-horizon">H1 FORECAST HORIZON</label><select id="arena-horizon" value={researchHorizon} onChange={(event) => {
              const horizon = event.target.value as '24' | '72';
              setResearchHorizon(horizon);
              void loadTab('Research', true, horizon);
            }}><option value="24">24 completed H1 bars</option><option value="72">72 completed H1 bars</option></select></div>
            <span className="tiny-note">Each horizon has its own forecast records, calibration history and model weights.</span>
          </div>
          {!research && !loadingTab && <Empty title="Research records not loaded" body="Load the Forecast Arena history and leaderboard to compare scored model forecasts."/>}
          {research && <><SectionHeading title={`Model leaderboard · ${researchHorizon}-bar H1`} note={'Window: ' + (research.leaderboard?.window_days ?? '—') + ' days · Records: ' + (research.leaderboard?.records_in_window ?? research.history?.count ?? '—')}/>
            {ranking.length > 0 ? <div className="ranking-list">{ranking.map((row: any, index: number) => <article className="ranking-row" key={row.model || index}>
              <div className="rank-number">{row.rank || index + 1}</div><div className="rank-name"><strong>{labelize(row.model)}</strong><small>{row.status || 'Scored candidate'} · n={metricCount(row)}</small></div>
              <div className="rank-score"><span>Brier score</span><b>{numberText(row.brier_score, 4)}</b></div><div className="rank-score"><span>MAE pips</span><b>{numberText(row.mae_pips, 1)}</b></div><StatusTag value={row.status || 'reported'}/>
            </article>)}</div> : <Empty title="No ranked specialist models yet" body="The Arena may have no matured outcomes in this window. Insufficient evidence is not a model failure and must not be presented as a winner."/>}
            <div className="two-column">
              <Panel title="Reference benchmarks" note="Benchmarks are kept separate from specialist model rankings">
                {Object.entries(research.leaderboard?.benchmark_leaderboard || {}).length ? Object.entries(research.leaderboard.benchmark_leaderboard).map(([key, value]: [string, any]) => <div className="health-line" key={key}><span>{labelize(key)} · Brier</span><b>{numberText(value?.brier_score, 4)}</b></div>) : <p className="body-copy">Benchmark metrics are not available in this result window.</p>}
                <p className="tiny-note">{research.leaderboard?.benchmark_policy || 'Reference models are not a promotion gate.'}</p>
              </Panel>
              <Panel title="Promotion standard" note="Evidence required before calling a champion">
                <div className="promotion-number">30+</div><p className="body-copy">Effectively independent matured outcomes are required before declaring a champion. Brier score is primary; MAE, QLIKE, calibration and interval coverage are safeguards.</p>
                <StatusTag value={research.leaderboard?.champion_status || 'provisional'}/>
              </Panel>
            </div>
            <SectionHeading title="Chronological validation" note="Explicitly requested on-demand test against the baseline" action={<button className="button secondary" onClick={() => void runValidation()} disabled={validationLoading}><RefreshCw size={14} className={validationLoading ? 'spin' : ''}/>Run H1 validation</button>}/>
            {validationLoading && <Loading text="Running chronological walk-forward validation…"/>}
            {validationError && <Problem message={validationError} onRetry={() => void runValidation()}/>}
            {validation && <JsonDetails title="Walk-forward validation result" value={validation}/>}
            <SectionHeading title="ARIMA vs random-walk test" note="Four chronological, non-overlapping 72-bar H1 forecast origins; each model sees only data available at its origin." action={<button className="button secondary" onClick={() => void runArimaValidation()} disabled={arimaValidationLoading}><RefreshCw size={14} className={arimaValidationLoading ? 'spin' : ''}/>Run ARIMA test</button>}/>
            {arimaValidationLoading && <Loading text="Fitting ARIMA at four historical forecast origins on Render…"/>}
            {arimaValidationError && <Problem message={arimaValidationError} onRetry={() => void runArimaValidation()}/>}
            {arimaValidation && <>
              <div className="intro-strip"><div className="intro-icon amber"><Activity size={18}/></div><div><strong>{arimaValidation.successful_origins ?? 0} of {arimaValidation.requested_origins ?? 0} origins scored</strong><p>{arimaValidation.data?.source || 'Provider source not reported'} · {arimaValidation.data?.timeframe || 'H1'} · target: {arimaValidation.target || '72 bars ahead'} · data through {localTime(arimaValidation.data?.last_completed_candle)}</p></div><StatusTag value={arimaValidation.status || 'unknown'}/></div>
              <div className="metric-grid four">
                <MetricCard label="ARIMA MAE" value={numberText(arimaValidation.arima?.mae_pips, 1) + ' pips'} note="Point forecast error"/>
                <MetricCard label="RANDOM-WALK MAE" value={numberText(arimaValidation.random_walk_baseline?.mae_pips, 1) + ' pips'} note="Zero-drift spot forecast"/>
                <MetricCard label="MAE SKILL VS RW" value={pct(arimaValidation.arima_mae_skill_vs_random_walk)} note="Positive means ARIMA lower MAE" tone={Number(arimaValidation.arima_mae_skill_vs_random_walk) > 0 ? 'good' : 'warn'}/>
                <MetricCard label="ARIMA RMSE" value={numberText(Number(arimaValidation.arima?.rmse) * 10000, 1) + ' pips'} note={'Random walk: ' + numberText(Number(arimaValidation.random_walk_baseline?.rmse) * 10000, 1) + ' pips'}/>
                <MetricCard label="DIRECTIONAL ACCURACY" value={pct(arimaValidation.arima?.directional_accuracy)} note="Median direction vs realized move"/>
                <MetricCard label="DIRECTION BIAS" value={pct(arimaValidation.arima?.directional_bias)} note="Predicted-up rate minus observed-up rate"/>
                <MetricCard label="BALANCED ACCURACY" value={pct(arimaValidation.arima?.balanced_directional_accuracy)} note="Average up/down recall"/>
                <MetricCard label="BRIER SCORE" value={numberText(arimaValidation.arima?.brier_score, 4)} note={'Random-walk 50% baseline: ' + numberText(arimaValidation.random_walk_baseline?.brier_score, 4)}/>
                <MetricCard label="LOG LOSS" value={numberText(arimaValidation.arima?.log_loss, 4)} note={'Random-walk baseline: ' + numberText(arimaValidation.random_walk_baseline?.log_loss, 4)}/>
                <MetricCard label="90% COVERAGE" value={pct(arimaValidation.arima?.interval_90_coverage)} note="Target nominal coverage 90%"/>
                <MetricCard label="90% INTERVAL SCORE" value={numberText(arimaValidation.arima?.interval_90_mean_score_pips, 1) + ' pips'} note="Lower is better; penalizes misses"/>
                <MetricCard label="MEAN SIGNED ERROR" value={numberText(arimaValidation.arima?.mean_signed_error_pips, 1) + ' pips'} note="Positive = forecast too high"/>
                <MetricCard label="BRIER SKILL VS RW" value={pct(arimaValidation.arima_brier_skill_vs_random_walk)} note="Positive means better probability score" tone={Number(arimaValidation.arima_brier_skill_vs_random_walk) > 0 ? 'good' : 'warn'}/>
                <MetricCard label="LOG-LOSS SKILL VS RW" value={pct(arimaValidation.arima_log_loss_skill_vs_random_walk)} note="Positive means better probability score" tone={Number(arimaValidation.arima_log_loss_skill_vs_random_walk) > 0 ? 'good' : 'warn'}/>
              </div>
              <Panel title="Chronological origin results" note="Each row is one forecast origin and its later realized target; prices are research-feed closes, not executable quotes.">
                {(arimaValidation.observations || []).length > 0 ? <div className="history-list">{arimaValidation.observations.map((row: any, index: number) => <div className="history-row" key={row.origin_index ?? index}>
                  <div><strong>{localTime(row.origin_time)}</strong><small>Target {localTime(row.target_time)} · training n={row.training_observations}</small></div>
                  <StatusTag value={row.arima_direction_correct ? 'direction correct' : 'direction wrong'}/>
                  <span>p(up) {pct(row.arima_probability_up)} · ARIMA {price(row.arima_median)} · RW {price(row.random_walk_forecast)} · actual {price(row.actual_price)}</span>
                </div>)}</div> : <Empty title="No scored origins" body="The endpoint returned no successful ARIMA fits."/>}
              </Panel>
              <JsonDetails title="Full ARIMA validation diagnostics and origin-level scores" value={arimaValidation}/>
              <div className="disclaimer"><ShieldCheck size={16}/><span>Direction bias is predicted-up frequency minus observed-up frequency: positive values indicate bullish over-calling. Random walk is scored as a 50% directional probability for Brier/log loss and is not assigned a fake directional hit rate. Four origins are an initial diagnostic sample, not enough to certify predictive superiority or calibrate a production trading signal.</span></div>
            </>}
            <SectionHeading title="Recent forecast vintages" note="Immutable issued records and matured scoring state"/>
            {(research.history?.records || []).length > 0 ? <div className="history-list">{research.history.records.slice(0, 12).map((record: any, index: number) => <div className="history-row" key={record.id || record.cycle_id || index}>
              <div><strong>{localTime(record.issued_at || record.created_at)}</strong><small>{record.cycle_id || record.id || 'Forecast vintage'} · {record.horizon_bars || record.payload?.target_horizon_bars || 72} H1 bars</small></div><StatusTag value={record.outcome_status || record.status || (record.matured ? 'matured' : 'pending')}/><span>{record.payload?.selected_model || record.forecast?.selected_model || 'Arena forecast'}</span>
            </div>)}</div> : <Empty title="No Arena vintages returned" body={research.errors?.history || 'There are no records in this query window, or persistence is unavailable.'}/>}
          </>}
          <div className="disclaimer"><ShieldCheck size={16}/><span>Six-hour forecast vintages overlap. The 24- and 72-bar horizons use separate records and weights; independent outcomes are selected within each exact target horizon. A lower score alone does not establish statistical significance or future profitability.</span></div>
        </section>}

        {(['Macro', 'Synthetic', 'Models', 'Operations'] as Tab[]).includes(activeTab) && <ExtendedWorkspace tab={activeTab as 'Macro' | 'Synthetic' | 'Models' | 'Operations'} data={data[activeTab] || {}} runs={modelRuns} runErrors={modelRunErrors} loadingKey={modelRunLoading} onRun={runModelCheck}/>}

        <footer className="app-footer"><span>EUR/USD V6 · CLOUDFLARE FRONTEND</span><span>{API_BASE}</span><span>Prices in research-feed terms · Kampala time (EAT)</span></footer>
      </main>
    </div>

    <nav className="mobile-nav" aria-label="Primary navigation">
      {NAV.map((item) => {
        const Icon = item.icon;
        return <button key={item.name} className={'mobile-nav-item ' + (activeTab === item.name ? 'active' : '')} onClick={() => openTab(item.name)} aria-current={activeTab === item.name ? 'page' : undefined}>
          <Icon size={19}/><span>{item.label}</span>
        </button>;
      })}
    </nav>
  </div>;
}

function InfoIcon() { return <ShieldCheck size={15} aria-hidden="true"/>; }

export default App;
