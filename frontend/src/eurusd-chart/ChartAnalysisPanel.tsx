import type { ReactNode } from 'react';
import type { ChartSourceMetadata, ChartStructureLevel } from './types';

function number(value: unknown, digits = 2): string {
  if (value === null || value === undefined || value === '') return '—';
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : '—';
}
function price(value: unknown): string {
  if (value === null || value === undefined || value === '') return '—';
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(5) : '—';
}
function title(value: unknown): string {
  return String(value ?? 'unavailable').replace(/_/g, ' ').replace(/\b\w/g, (x) => x.toUpperCase());
}
function Detail({ name, value }: { name: string; value: unknown }) {
  if (value === undefined || value === null) return null;
  return <details className="json-details"><summary>{name}</summary><pre>{JSON.stringify(value, null, 2)}</pre></details>;
}
function Panel({ name, note, children }: { name: string; note?: string; children: ReactNode }) {
  return <section className="panel"><div className="panel-title"><div><h3>{name}</h3>{note && <p>{note}</p>}</div></div>{children}</section>;
}
function Metric({ name, value, note }: { name: string; value: string; note?: string }) {
  return <article className="metric-card"><span className="metric-label">{name}</span><strong>{value}</strong>{note && <small>{note}</small>}</article>;
}
function Health({ name, value }: { name: string; value: string }) {
  return <div className="health-line"><span>{name}</span><b>{value}</b></div>;
}

export default function ChartAnalysisPanel({ analysis }: { analysis: ChartSourceMetadata | null | undefined }) {
  if (!analysis) return null;
  const trend = analysis.trend ?? {};
  const momentum = analysis.momentum ?? {};
  const trendStrength = analysis.trend_strength ?? {};
  const volatility = analysis.volatility ?? {};
  const atr = analysis.atr_levels ?? {};
  const structure = analysis.structure ?? {};
  const levels: ChartStructureLevel[] = structure.support_resistance_levels?.length
    ? structure.support_resistance_levels
    : [...(structure.nearest_supports ?? []), ...(structure.nearest_resistances ?? [])];
  const pivots = structure.previous_bar_pivots ?? {};
  const pivotKeys = ['pivot', 'r1', 'r2', 's1', 's2'];
  const vwapNote = analysis.volume_semantics || (analysis.indicators_latest?.volume_semantics as string | undefined)
    || 'Provider volume/recorded activity was not supplied; VWAP is unavailable.';
  const atrPips = volatility.atr14_pips ?? (Number(volatility.atr14) * 10000);

  return <section className="chart-analysis-context">
    <div className="section-heading">
      <div><h2>Technical analysis</h2><p>Canonical V6 completed-candle indicators and confirmed market structure. Descriptive context, not calibrated probability votes.</p></div>
    </div>
    <div className="metric-grid four">
      <Metric name="Directional bias" value={title(analysis.directional_bias)} note={'EMA alignment: ' + title(trend.ema_alignment)}/>
      <Metric name="RSI (14)" value={number(momentum.rsi14)} note="Momentum oscillator"/>
      <Metric name="ADX (14)" value={number(trendStrength.adx14)} note={title(trendStrength.classification)}/>
      <Metric name="ATR (14)" value={number(atrPips, 1) + ' pips'} note="Volatility range measure"/>
    </div>
    <div className="two-column">
      <Panel name="Trend and momentum" note="Latest completed candle">
        <Health name="EMA 20" value={price(trend.ema20)}/>
        <Health name="EMA 50" value={price(trend.ema50)}/>
        <Health name="EMA 200" value={price(trend.ema200)}/>
        <Health name="MACD line" value={number(momentum.macd, 6)}/>
        <Health name="MACD signal" value={number(momentum.macd_signal, 6)}/>
        <Health name="MACD histogram" value={number(momentum.macd_histogram, 6)}/>
        <Health name="+DI / −DI" value={number(trendStrength.plus_di14) + ' / ' + number(trendStrength.minus_di14)}/>
        <Health name="ATR stop reference" value={price(atr.stop_loss_reference)}/>
        <Health name="ATR target reference" value={price(atr.take_profit_reference)}/>
        <small className="muted">ATR levels are research references from the last completed close. Spread, slippage, commission and execution costs are excluded.</small>
      </Panel>
      <Panel name="Market structure" note="Canonical, confirmed swing levels">
        <div className="level-group">
          <strong>Confirmed support / resistance clusters</strong>
          <div>{levels.length ? levels.slice(0, 8).map((item, i) => <span key={i} className="level-chip">{title(item.position || item.kind || item.type)}: {price(item.price)} · {item.touch_count ?? '—'} touches</span>) : <span className="muted">No confirmed levels returned</span>}</div>
        </div>
        <div className="level-group">
          <strong>Previous completed-bar pivots</strong>
          <div>{pivotKeys.filter((key) => pivots[key] !== undefined && pivots[key] !== null).map((key) => <span key={key} className="level-chip">{key.toUpperCase()} {price(pivots[key])}</span>)}</div>
        </div>
        <small className="muted">{structure.confirmation_policy || 'Pivot confirmation policy not supplied.'}</small>
      </Panel>
    </div>
    <div className="source-note"><span>{analysis.source_semantics?.price || 'Provider-defined OHLC data.'}</span> <span>{vwapNote}</span></div>
    <Detail name="Fibonacci projections and confirmed swing history" value={{ fibonacci: structure.fibonacci, confirmed_swings: structure.confirmed_swings, market_structure: structure.market_structure }}/>
    <Detail name="Latest canonical indicator values and volume semantics" value={analysis.indicators_latest}/>
    <Detail name="Provider volume profile (source-dependent, not consolidated spot-FX volume)" value={{ volume_semantics: vwapNote, volume_profile_24_bins: analysis.indicators_latest?.volume_profile_24_bins }}/>
    <Detail name="Full chart-analysis contract" value={analysis}/>
  </section>;
}
