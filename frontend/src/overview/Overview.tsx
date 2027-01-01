import { useEffect, useState } from 'react';
import { Clock3, ShieldCheck } from 'lucide-react';
import { API_BASE, Panel, SectionHeading, StatusTag, ageText, labelize, localTime, price } from '../ui';
import { MINIMUM_SCORED, forecastView, latestByHorizon, liveQuotes, sessionLabel, trackRecord, type Json } from './data';
import { useLive, type Live } from './useLive';

const MINUTE = 60_000;

function useNow(): number {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const t = window.setInterval(() => setNow(Date.now()), 1000); return () => window.clearInterval(t); }, []);
  return now;
}

function Checked({ feed, now }: { feed: Live; now: number }) {
  return <small className={'checked-line' + (feed.error ? ' failed' : '')}>
    {feed.at ? 'Checked ' + ageText((now - feed.at) / 1000) + ' ago' : 'Checking…'}
    {feed.error ? ' · last attempt failed: ' + feed.error : ''}
  </small>;
}

function Sparkline({ values }: { values: number[] }) {
  if (values.length < 2) return null;
  const low = Math.min(...values), span = Math.max(...values) - low || 1;
  const points = values.map((v, i) => (i / (values.length - 1)) * 300 + ',' + (46 - ((v - low) / span) * 42)).join(' ');
  return <svg className="sparkline" viewBox="0 0 300 50" preserveAspectRatio="none" role="img" aria-label="Recent completed H1 closes"><polyline points={points}/></svg>;
}

function ForecastCard({ horizon, record, live }: { horizon: number; record: Json | null; live: number | null }) {
  if (!record) return <article className="timeframe-card"><div className="timeframe-top"><strong>{horizon} hours</strong><StatusTag value="unavailable"/></div><p className="quality-reason">No saved forecast in the last 7 days.</p></article>;
  const f = forecastView(record);
  const inside = live !== null && f.lower !== null && f.upper !== null ? live >= f.lower && live <= f.upper : null;
  return <article className="timeframe-card">
    <div className="timeframe-top"><strong>Next {horizon} H1 candles</strong><StatusTag value={f.scored ? 'scored' : 'awaiting outcome'}/></div>
    {f.oldData && <p className="warning-inline">{f.marketClosed ? 'Made while the market was closed' : 'Made from old data'} · treat with caution</p>}
    <div className="forecast-median">{price(f.median)}<small>combined model middle estimate</small></div>
    <div className="timeframe-details"><span>9 in 10 range</span><b>{price(f.lower)} – {price(f.upper)}</b></div>
    <div className="timeframe-details"><span>Chance above start price</span><b>{f.probabilityUp === null ? '—' : Math.round(f.probabilityUp * 100) + '% (not yet calibrated)'}</b></div>
    <div className="timeframe-details"><span>Start price</span><b>{price(f.spot)}</b></div>
    <div className="timeframe-details"><span>Last candle used</span><b>{localTime(f.originAt)}</b></div>
    <div className="timeframe-details"><span>Issued</span><b>{localTime(f.issuedAt)}</b></div>
    {inside !== null && <div className="timeframe-details"><span>Live price now</span><b>{inside ? 'Inside the range' : 'Outside the range'}</b></div>}
  </article>;
}

function Record({ horizon, feed }: { horizon: number; feed: Live }) {
  const r = trackRecord(feed.data);
  return <div className="health-line"><span>{horizon}-candle record</span><b>
    {!feed.data ? (feed.error ? 'Unavailable' : 'Loading…')
      : r.error === null ? 'No scored forecasts yet'
      : `Typical miss ${r.error.toFixed(1)} pips (no-change guess ${r.noChangeError === null ? '—' : r.noChangeError.toFixed(1)}) · ${r.n} scored${r.enough ? '' : `, need ${MINIMUM_SCORED} to judge`}`}
  </b></div>;
}

export default function Overview({ refreshSignal, onHealth, onOpen }: {
  refreshSignal: number;
  onHealth: (ok: boolean | null, at: number | null) => void;
  onOpen: (tab: 'Intelligence' | 'Research') => void;
}) {
  const now = useNow();
  const health = useLive(API_BASE + '/health', MINUTE, refreshSignal);
  const quote = useLive('/api/v6/synthetic-fx/live', 5_000, refreshSignal);
  // Market data is cached by the server; five minutes keeps provider credit use low.
  const quality = useLive(API_BASE + '/v6/market-quality', 5 * MINUTE, refreshSignal);
  const snapshot = useLive(API_BASE + '/v6/market-snapshot-lite?timeframes=H1&limit=48', 5 * MINUTE, refreshSignal);
  const aireFeed = useLive(API_BASE + '/v6/aire/health', 5 * MINUTE, refreshSignal);
  const history = useLive(API_BASE + '/v6/arena/history?days=7&limit=8', 5 * MINUTE, refreshSignal);
  const board24 = useLive(API_BASE + '/v6/arena/leaderboard?days=56&limit=250&horizon_bars=24', 30 * MINUTE, refreshSignal);
  const board72 = useLive(API_BASE + '/v6/arena/leaderboard?days=56&limit=250&horizon_bars=72', 30 * MINUTE, refreshSignal);

  useEffect(() => {
    onHealth(health.error ? false : health.data ? health.data.status === 'ok' : null, health.at);
  }, [health.data, health.error, health.at, onHealth]);

  const quotes = quote.error ? [] : liveQuotes(quote.data, now);
  const lead = quotes[0] || null;
  const spreadOfRoutes = quotes.length > 1 ? (Math.max(...quotes.map((q) => q.mid)) - Math.min(...quotes.map((q) => q.mid))) * 10000 : null;

  const h1 = snapshot.data?.timeframes?.H1 || {};
  const bars = (h1.candles || []).filter((c: any) => c?.time && Number.isFinite(Number(c.close)));
  const lastBar = bars[bars.length - 1];
  const session = sessionLabel(quality.data?.timeframes?.H1?.market_session_status);
  const rows = quality.data?.timeframes || {};
  const aire = aireFeed.data || {};

  return <section className="workspace-view">
    <div className="intro-strip live-strip">
      <div>
        <span className="live-label">{lead && !session.closed ? <><i className="live-dot"/>LIVE EUR/USD</> : 'EUR/USD · LAST COMPLETED H1 CLOSE'}</span>
        <div className="live-price">{price(lead && !session.closed ? lead.mid : lastBar?.close)}</div>
        <small>{lead && !session.closed
          ? `Bid ${price(lead.bid)} · Ask ${price(lead.ask)} · spread ${lead.spreadPips.toFixed(1)} pips · built from ${lead.route} cross rates · ${ageText(lead.ageSeconds)} old`
          : `${lastBar ? 'Candle opened ' + localTime(lastBar.time) + ' · ' + (h1.metadata?.source || 'source unknown') : 'No completed candle returned'}`}</small>
        {!lead && !session.closed && <p className="warning-inline">No fresh live quote{quote.error ? ': ' + quote.error : ''}</p>}
        {spreadOfRoutes !== null && !session.closed && <small className="checked-line">{quotes.length} cross routes agree within {spreadOfRoutes.toFixed(1)} pips (same upstream feed)</small>}
      </div>
      <StatusTag value={session.closed ? 'market_closed' : lead ? 'live' : 'delayed'}/>
      <div className="live-chart"><Sparkline values={bars.map((c: any) => Number(c.close))}/><small>{session.text} · last {bars.length} completed H1 closes</small><Checked feed={snapshot} now={now}/></div>
    </div>

    <SectionHeading title="Latest saved forecasts" note="Read from the permanent forecast record; never recalculated on this screen" action={<button className="text-action" onClick={() => onOpen('Research')}>Full record</button>}/>
    <div className="two-column">
      {[24, 72].map((h) => <ForecastCard key={h} horizon={h} record={latestByHorizon(history.data?.records, h)} live={session.closed ? null : lead?.mid ?? null}/>)}
    </div>
    <Checked feed={history} now={now}/>

    <Panel title="How accurate has it been?" note="Only forecasts whose target candle has arrived, counted without overlap">
      <Record horizon={24} feed={board24}/>
      <Record horizon={72} feed={board72}/>
    </Panel>

    <SectionHeading title="Market data by timeframe" note="Measured by the server on its last check" action={<Checked feed={quality} now={now}/>}/>
    <div className="timeframe-grid">{['M15', 'H1', 'H4', 'D1'].map((tf) => {
      const item = rows[tf] || {};
      const closed = sessionLabel(item.market_session_status).closed;
      return <article className="timeframe-card" key={tf}>
        <div className="timeframe-top"><strong>{tf}</strong><StatusTag value={closed ? 'market_closed' : item.status || 'unknown'}/></div>
        <div className="timeframe-price">{item.last_candle_close_utc ? localTime(item.last_candle_close_utc) : 'No completed bar'}</div>
        <div className="timeframe-details"><span>Source</span><b>{item.source || '—'}</b></div>
        <div className="timeframe-details"><span>Age at check</span><b>{ageText(item.age_seconds)}</b></div>
        <div className="timeframe-details"><span>Candles</span><b>{item.candle_count ?? '—'}</b></div>
        {item.stale_cache_fallback && <p className="warning-inline">Saved copy: provider unavailable</p>}
        {!closed && Array.isArray(item.reasons) && item.reasons.length > 0 && <p className="quality-reason">{item.reasons.slice(0, 2).map(labelize).join(' · ')}</p>}
      </article>;
    })}</div>

    <Panel title="Is the system running?" note="Observed from stored results, not from settings">
      <div className="health-line"><span>Web server</span><StatusTag value={health.error ? 'offline' : health.data ? 'online' : 'checking'}/></div>
      <div className="health-line"><span>Forecast schedule</span><StatusTag value={aire.scheduler_status || 'not checked'}/></div>
      <div className="health-line"><span>Latest forecast saved</span><b>{localTime(aire.scheduler_last_arena_cycle_issued_at)}</b></div>
      <div className="health-line"><span>Models</span><StatusTag value={aire.model_health?.status || 'not checked'}/></div>
      <div className="health-line"><span>Latest self-review</span><b>{localTime(aire.scheduler_last_reflection_generated_at)}</b></div>
      {aire.scheduler_reason && <p className="quality-reason">{labelize(aire.scheduler_reason)}</p>}
      <Checked feed={aireFeed} now={now}/>
      <button className="text-action" onClick={() => onOpen('Intelligence')}>Open model diagnostics</button>
    </Panel>
    <div className="disclaimer"><ShieldCheck size={16}/><span>Research only, no broker orders. Prices are research-feed references, not broker quotes. <Clock3 size={12}/> Times are East Africa Time.</span></div>
  </section>;
}
