import { useCallback, useEffect, useState } from 'react';
import { Activity, AlertTriangle, BarChart3, BrainCircuit, CandlestickChart, Clock3, RefreshCw, ShieldCheck } from 'lucide-react';

type Json = Record<string, any>;
type ApiState = 'loading' | 'online' | 'degraded' | 'offline';
const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'https://eurusd-v6-staging-keiu.onrender.com').replace(/\\/$/, '');

async function getJson(path: string): Promise<Json> {
  const response = await fetch(`${API_BASE}${path}`, { headers: { Accept: 'application/json' } });
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

function Metric({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return <div className="metric"><span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}</div>;
}

export default function App() {
  const [api, setApi] = useState<ApiState>('loading');
  const [health, setHealth] = useState<Json | null>(null);
  const [status, setStatus] = useState<Json | null>(null);
  const [quality, setQuality] = useState<Json | null>(null);
  const [error, setError] = useState('');
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null);
  const [busy, setBusy] = useState(false);
  const [tab, setTab] = useState('Overview');

  const refresh = useCallback(async () => {
    setBusy(true); setError('');
    try {
      const [h, s, q] = await Promise.all([
        getJson('/health'), getJson('/v6/status'), getJson('/v6/market-quality'),
      ]);
      setHealth(h); setStatus(s); setQuality(q); setApi(q.overall_status === 'ready' ? 'online' : 'degraded');
      setUpdatedAt(new Date());
    } catch (e) {
      setApi('offline'); setError(e instanceof Error ? e.message : 'API request failed');
    } finally { setBusy(false); }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  const timeframes = quality?.timeframes || {};
  const nav = [
    { name: 'Overview', icon: BarChart3 }, { name: 'Forecast', icon: Activity },
    { name: 'Chart', icon: CandlestickChart }, { name: 'Intelligence', icon: BrainCircuit },
    { name: 'Research', icon: ShieldCheck },
  ];

  return <main className="shell">
    <header className="topbar">
      <a className="brand" href="#"><span className="brand-mark">€</span><span>EUR/USD <b>V6</b><small>RESEARCH TERMINAL</small></span></a>
      <div className="top-actions"><span className={`status-pill ${api}`}><i />{api === 'online' ? 'API ONLINE' : api === 'loading' ? 'CONNECTING' : api === 'degraded' ? 'DATA DEGRADED' : 'API OFFLINE'}</span><button className="icon-button" onClick={() => void refresh()} disabled={busy} aria-label="Refresh data"><RefreshCw size={16} className={busy ? 'spin' : ''} /></button></div>
    </header>
    <div className="workspace">
      <aside className="sidebar"><div className="side-label">WORKSPACE</div>{nav.map(item => <button key={item.name} className={`nav-item ${tab === item.name ? 'selected' : ''}`} onClick={() => setTab(item.name)}><item.icon size={17}/>{item.name}{item.name !== 'Overview' && <span className="soon">MODULE</span>}</button>)}<div className="sidebar-foot"><span className="live-dot"/> Research mode only<br/><small>Broker execution disabled</small></div></aside>
      <section className="content">
        <div className="page-heading"><div><div className="eyebrow">EUR/USD / V6 / {tab.toUpperCase()}</div><h1>{tab === 'Overview' ? 'Market overview' : tab}</h1><p>Forecast research, market-data quality and model intelligence.</p></div><div className="asof"><Clock3 size={14}/>{updatedAt ? `Updated ${updatedAt.toLocaleTimeString()}` : 'Awaiting data'}</div></div>
        {tab !== 'Overview' && <div className="notice"><AlertTriangle size={17}/><span>This module is being connected to the V6 API. The current release exposes live API and market-data diagnostics without inventing forecast values.</span></div>}
        {error && <div className="error-banner"><AlertTriangle size={17}/><span>Could not refresh V6 data: {error}. The backend may be waking up or the Cloudflare Pages origin may not yet be allowlisted in Render CORS_ORIGINS.</span><button onClick={() => void refresh()}>Retry</button></div>}
        <div className="section-title"><h2>System status</h2><span>LIVE API CHECKS</span></div>
        <div className="metrics-grid"><Metric label="API SERVICE" value={health?.status?.toUpperCase() || '—'} detail={health?.version || 'Waiting for response'}/><Metric label="ENVIRONMENT" value={status?.environment?.toUpperCase() || '—'} detail={status?.mode || '—'}/><Metric label="TRADING EXECUTION" value={status?.live_trading_enabled === false ? 'DISABLED' : '—'} detail="Research-only safeguards"/><Metric label="FORECAST ARENA" value={status?.forecast_arena_enabled ? 'ENABLED' : '—'} detail={status?.forecast_arena_horizon_hours ? `${status.forecast_arena_horizon_hours}h horizon` : '—'}/></div>
        <div className="section-title"><h2>Market-data quality</h2><span>{quality?.overall_status?.toUpperCase() || 'WAITING'}</span></div>
        <div className="table-wrap"><table><thead><tr><th>TIMEFRAME</th><th>STATUS</th><th>PROVIDER</th><th>LAST COMPLETED BAR</th><th>AGE</th><th>QUALITY</th></tr></thead><tbody>{['M15','H1','H4','D1'].map(tf => { const item = timeframes[tf] || {}; const q = item.ready === true && item.stale === false ? 'READY' : item.stale ? 'STALE' : item.ready === false ? 'CHECK' : '—'; return <tr key={tf}><td className="tf">{tf}</td><td><span className={`table-status ${item.status || 'unknown'}`}>{item.status || '—'}</span></td><td>{item.source || '—'}</td><td>{item.last_candle_close_utc ? new Date(item.last_candle_close_utc).toLocaleString() : '—'}</td><td>{Number.isFinite(item.age_seconds) ? `${Math.round(item.age_seconds / 60)}m` : '—'}</td><td><span className={`quality ${q.toLowerCase()}`}>{q}</span></td></tr>; })}</tbody></table></div>
        <div className="bottom-grid"><div className="panel"><div className="panel-head"><h3>Data-source policy</h3><span className="tag">V6 CONFIG</span></div><p>Twelve Data is preferred when configured. Dukascopy supplies historical M15/H1 fallback data; H4 can be derived from H1. Yahoo Finance and certified synthetic-cross routes are conditional fallbacks.</p><small>Provider availability and freshness are reported by the API; this interface does not label stale snapshots as live.</small></div><div className="panel"><div className="panel-head"><h3>Research safeguards</h3><ShieldCheck size={17}/></div><ul><li>Broker execution is disabled.</li><li>Forecast outputs are research candidates, not trade instructions.</li><li>Market-data readiness is shown separately from model availability.</li></ul></div></div>
        <footer><span>EUR/USD V6 · STAGING</span><span>{API_BASE}</span></footer>
      </section>
    </div>
  </main>;
}
