import {
  Activity, AlertTriangle, BarChart3, Clock3, Cpu, Database, Globe2, Network, Play, Workflow,
} from 'lucide-react';

type WorkspaceTab = 'Macro' | 'Synthetic' | 'Models' | 'Operations';
type Props = {
  tab: WorkspaceTab;
  data: Record<string, any>;
  runs: Record<string, any>;
  runErrors: Record<string, string>;
  loadingKey: string;
  onRun: (key: string, path: string) => void;
};

function Panel({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return <section className="panel extended-panel"><div className="panel-title"><div><h3>{title}</h3>{note && <p>{note}</p>}</div></div>{children}</section>;
}
function Metric({ label, value, note, tone = 'normal' }: { label: string; value: unknown; note?: string; tone?: string }) {
  return <article className={'metric-card ' + tone}><span className="metric-label">{label}</span><strong>{value === null || value === undefined || value === '' ? '—' : String(value)}</strong>{note && <small>{note}</small>}</article>;
}
function Tag({ value }: { value: unknown }) {
  const text = String(value ?? 'unknown').replace(/_/g, ' ');
  const low = text.toLowerCase();
  const tone = ['available', 'ready', 'healthy', 'operational', 'ok'].includes(low) ? 'good' : ['partial', 'warming', 'stale', 'unknown'].includes(low) ? 'warn' : 'bad';
  return <span className={'status-tag ' + tone}>{text}</span>;
}
function Details({ title, value }: { title: string; value: unknown }) {
  if (value === null || value === undefined) return null;
  return <details className="json-details"><summary>{title}</summary><pre>{JSON.stringify(value, null, 2)}</pre></details>;
}
function fmt(value: unknown, digits = 1) {
  if (value === null || value === undefined || value === '') return '—';
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : '—';
}
function SourceRows({ value }: { value: Record<string, any> }) {
  const rows = Object.entries(value || {});
  if (!rows.length) return <p className="body-copy">No source-level status was returned.</p>;
  return <div className="source-list">{rows.map(([name, status]) => <div className="source-row" key={name}><span>{name.replace(/_/g, ' ')}</span><Tag value={status}/></div>)}</div>;
}


type ScoreEntry = { name: string; metrics: Record<string, any>; sample?: number; status?: string };
function readMetric(metrics: Record<string, any>, keys: string[], scale = 1) {
  for (const key of keys) {
    const value = metrics?.[key];
    if (value !== undefined && value !== null && Number.isFinite(Number(value))) return Number(value) * scale;
  }
  return null;
}
function pctText(value: number | null) {
  return value === null ? '—' : (value * 100).toFixed(1) + '%';
}
function ScoreTable({ entries, priceScale = 1 }: { entries: ScoreEntry[]; priceScale?: number }) {
  if (!entries.length) return <p className="tiny-note">No scored model rows were returned.</p>;
  return <div className="result-table-wrap"><table className="result-table">
    <thead><tr><th>Model</th><th>n</th><th>MAE (pips)</th><th>RMSE (pips)</th><th>Brier</th><th>Log loss</th><th>90% cover</th><th>90% width (pips)</th><th>Pinball (pips)</th><th>Direction</th></tr></thead>
    <tbody>{entries.map((entry) => {
      const m = entry.metrics || {};
      const mae = readMetric(m, ['mae_pips', 'mae_return_pips']) ?? readMetric(m, ['mae'], priceScale);
      const rmse = readMetric(m, ['rmse_pips', 'rmse_return_pips']) ?? readMetric(m, ['rmse'], priceScale);
      const coverage = readMetric(m, ['coverage_90', 'interval_90_coverage']);
      const width = readMetric(m, ['mean_interval_90_width_pips', 'interval_90_mean_width_pips']);
      const pinballObject = m.quantile_pinball_loss || {};
      const pinballValues = Object.values(pinballObject).map((value: any) => Number(value?.mean_loss_pips)).filter((value: number) => Number.isFinite(value));
      const pinball = pinballValues.length ? pinballValues.reduce((sum: number, value: number) => sum + value, 0) / pinballValues.length : readMetric(m, ['mean_pinball_loss_pips']);
      const direction = readMetric(m, ['directional_accuracy']);
      const sample = entry.sample ?? m.n ?? m.scored_count ?? m.effective_independent_count ?? m.evaluated_origins ?? '—';
      return <tr key={entry.name}>
        <td><strong>{entry.name.replace(/_/g, ' ')}</strong>{entry.status && <small>{entry.status.replace(/_/g, ' ')}</small>}</td>
        <td>{sample}</td><td>{fmt(mae, 2)}</td><td>{fmt(rmse, 2)}</td>
        <td>{fmt(readMetric(m, ['brier_score']), 4)}</td><td>{fmt(readMetric(m, ['log_loss']), 4)}</td>
        <td>{pctText(coverage)}</td><td>{fmt(width, 1)}</td><td>{fmt(pinball, 2)}</td><td>{pctText(direction)}</td>
      </tr>;
    })}</tbody>
  </table></div>;
}
function ReliabilityTable({ bins }: { bins: any[] }) {
  if (!Array.isArray(bins) || !bins.length) return null;
  return <div className="reliability-table"><strong>Probability reliability by bin</strong>
    <div className="result-table-wrap"><table className="result-table compact">
      <thead><tr><th>Forecast bin</th><th>Mean probability</th><th>Observed frequency</th><th>n</th></tr></thead>
      <tbody>{bins.map((bin, index) => <tr key={index}>
        <td>{fmt(bin.lower * 100, 0)}–{fmt(bin.upper * 100, 0)}%</td>
        <td>{pctText(Number.isFinite(Number(bin.mean_probability)) ? Number(bin.mean_probability) : null)}</td>
        <td>{pctText(Number.isFinite(Number(bin.observed_frequency)) ? Number(bin.observed_frequency) : null)}</td>
        <td>{bin.n ?? '—'}</td>
      </tr>)}</tbody>
    </table></div>
  </div>;
}
function RangeCalibrationTable({ value }: { value: Record<string, any> }) {
  const levels = value?.levels || {};
  const keys = ['50', '90'];
  const rows = keys.filter((key) => levels[key]).map((key) => {
    const item = levels[key];
    const raw = item.raw_simulation || {};
    const baseline = item.zero_return_no_change_range || {};
    const adjusted = item.prequential_aci || {};
    const pinball = [adjusted.mean_lower_pinball_pips, adjusted.mean_upper_pinball_pips]
      .map(Number).filter((n) => Number.isFinite(n));
    return {
      level: key + '%',
      nominal: Number(item.nominal_coverage),
      rawN: raw.n ?? '—',
      rawCoverage: raw.coverage !== null && raw.coverage !== undefined && Number.isFinite(Number(raw.coverage)) ? pctText(Number(raw.coverage)) : '—',
      rawWidth: raw.mean_width_pips !== null && raw.mean_width_pips !== undefined && Number.isFinite(Number(raw.mean_width_pips)) ? fmt(raw.mean_width_pips, 1) : '—',
      baselineCoverage: baseline.coverage !== null && baseline.coverage !== undefined && Number.isFinite(Number(baseline.coverage)) ? pctText(Number(baseline.coverage)) : '—',
      baselineWidth: baseline.mean_width_pips !== null && baseline.mean_width_pips !== undefined && Number.isFinite(Number(baseline.mean_width_pips)) ? fmt(baseline.mean_width_pips, 1) : '—',
      adjustedN: adjusted.n ?? 0,
      adjustedCoverage: adjusted.coverage !== null && adjusted.coverage !== undefined && Number.isFinite(Number(adjusted.coverage)) ? pctText(Number(adjusted.coverage)) : '—',
      adjustedWidth: adjusted.mean_width_pips !== null && adjusted.mean_width_pips !== undefined && Number.isFinite(Number(adjusted.mean_width_pips)) ? fmt(adjusted.mean_width_pips, 1) : '—',
      adjustedPinball: pinball.length ? fmt(pinball.reduce((sum, n) => sum + n, 0) / pinball.length, 2) : '—',
      status: adjusted.status || 'unavailable',
    };
  });
  if (!rows.length) return null;
  return <div className="range-validation-block">
    <div className="result-section-head"><strong>Range calibration · chronological outer forecasts</strong><span>Minimum matured residuals: {value.minimum_matured_residuals ?? 30} · learning rate: {fmt(value.learning_rate, 3)}</span></div>
    <div className="result-table-wrap"><table className="result-table range-table">
      <thead><tr><th>Range</th><th>Raw coverage</th><th>Raw width (pips)</th><th>No-change coverage</th><th>No-change width (pips)</th><th>ACI n</th><th>ACI coverage</th><th>ACI width (pips)</th><th>Pinball (pips)</th></tr></thead>
      <tbody>{rows.map((row) => <tr key={row.level}>
        <td><strong>{row.level}</strong><small>Target {pctText(row.nominal)} · raw n={row.rawN}</small></td>
        <td>{row.rawCoverage}</td><td>{row.rawWidth}</td>
        <td>{row.baselineCoverage}</td><td>{row.baselineWidth}</td>
        <td>{row.adjustedN}</td><td>{row.adjustedCoverage}</td><td>{row.adjustedWidth}</td><td>{row.adjustedPinball}</td>
      </tr>)}</tbody>
    </table></div>
    <p className="tiny-note">Prequential ACI coverage is an empirical long-run marginal diagnostic under time variation, not a pointwise conditional guarantee. Adjusted rows are withheld until at least 30 prior non-overlapping forecast errors have matured.</p>
    <Details title="Adaptive alpha history and calibration diagnostics" value={value}/>
  </div>;
}
function ResearchResults({ kind, result }: { kind: string; result: Record<string, any> }) {
  if (!result) return null;
  if (['queued', 'computing'].includes(String(result.status))) return <div className="inline-warning">Research job {result.status}. {result.reason || 'The V6 queue is still processing this request.'} <Details title="Queue state and workload" value={{ job: result.job, queue: result.queue, workload: result.workload }}/></div>;
  if (kind === 'outcomes') {
    const p = result.probabilities || {};
    const values = [
      { name: 'BUY first passage', value: Number(p.buy), tone: 'buy' },
      { name: 'SELL first passage', value: Number(p.sell), tone: 'sell' },
      { name: 'HOLD / neither barrier', value: Number(p.hold), tone: 'hold' },
    ];
    return <div className="research-result">
      <div className="probability-result-grid">{values.map((item) => <div className={'probability-result ' + item.tone} key={item.name}>
        <span>{item.name}</span><strong>{Number.isFinite(item.value) ? pctText(item.value) : '—'}</strong>
        <div className="probability-track"><i style={{ width: (Number.isFinite(item.value) ? Math.max(0, Math.min(1, item.value)) * 100 : 0) + '%' }}/></div>
      </div>)}</div>
      <p className="tiny-note">{result.calibration_status || 'Model-conditional'} · {result.simulations ?? '—'} simulations. Sampling error excludes model and parameter uncertainty.</p>
      <Details title="Barrier definitions, standard errors and limitations" value={{ event_definition: result.event_definition, monte_carlo_sampling_error: result.monte_carlo_sampling_error, limitations: result.limitations }}/>
    </div>;
  }
  if (kind === 'adaptive') {
    const horizons = result.horizons || {};
    return <div className="research-result">
      {Object.entries(horizons).map(([horizon, raw]: [string, any]) => {
        const adaptive = raw.adaptive_model || {};
        const baseline = raw.random_walk_baseline || {};
        const entries = [
          { name: 'Adaptive · ' + horizon + ' bars', metrics: adaptive },
          { name: 'Zero-return random walk · ' + horizon + ' bars', metrics: baseline },
        ];
        const skill = raw.skill_vs_random_walk || {};
        return <section className="result-section" key={horizon}>
          <div className="result-section-head"><strong>Horizon: {horizon} bars</strong><span>{raw.outer_origins_scored ?? adaptive.n ?? '—'} scored outer origins · {raw.tuning_failures ?? 0} tuning failures</span></div>
          <ScoreTable entries={entries}/>
          <div className="skill-row"><span>MAE skill {pctText(skill.mae_skill)}</span><span>RMSE skill {pctText(skill.rmse_skill)}</span><span>Brier skill {pctText(skill.brier_skill)}</span></div>
          <RangeCalibrationTable value={raw.range_calibration || {}}/>
          <ReliabilityTable bins={raw.probability_calibration?.reliability_bins}/>
          <Details title="Configuration selection and calibration methods" value={{ selected_configuration_counts: raw.selected_configuration_counts, calibration: raw.probability_calibration }}/>
        </section>;
      })}
      <Details title="Validation design, source and timings" value={{ validation_design: result.validation_design, training_policy: result.training_policy, candidate_grid: result.candidate_grid, data: result.data, timings_ms: result.timings_ms }}/>
    </div>;
  }
  if (kind === 'benchmarks') {
    const models = result.models || {};
    const entries = [
      { name: 'ZERO RETURN EWMA · reference', metrics: result.zero_return_baseline?.metrics || {}, status: 'no-change reference' },
      { name: 'PAST PREVALENCE · reference', metrics: result.historical_prevalence_baseline?.metrics || {}, status: 'training-only prevalence reference' },
      ...Object.entries(models).map(([name, raw]: [string, any]) => ({
        name,
        metrics: raw.metrics || raw.versus_zero_return_ewma?.candidate || {},
        sample: raw.metrics?.n,
        status: raw.versus_zero_return_ewma?.promotion_eligible === true ? 'promotion gate passed' : 'research only',
      })),
    ];
    return <div className="research-result">
      <div className="result-section-head"><strong>H1 · {result.horizon_bars ?? 72}-bar mathematical benchmark</strong><span>{result.origin_count_available ?? '—'} origins available</span></div>
      <ScoreTable entries={entries}/>
      <div className="skill-row"><span>Training candles: {result.origins?.minimum_training_candles ?? '—'}</span><span>Final holdout released: {result.origins?.final_holdout_released ? 'yes' : 'no'}</span><span>Overlap: {result.origins?.target_windows_overlap ? 'yes' : 'no'}</span></div>
      <Details title="Zero-return and historical-prevalence reference metrics" value={{ zero_return_baseline: result.zero_return_baseline, historical_prevalence_baseline: result.historical_prevalence_baseline }}/>
      <Details title="Bootstrap, promotion gates and holdout policy" value={result.methodology}/>
    </div>;
  }
  if (kind === 'walkforward') {
    const horizons = result.horizons || {};
    return <div className="research-result">
      {Object.entries(horizons).map(([horizon, raw]: [string, any]) => {
        const models = raw.models || {};
        const entries = Object.entries(models).map(([name, metrics]: [string, any]) => ({ name, metrics: metrics || {} }));
        return <section className="result-section" key={horizon}>
          <div className="result-section-head"><strong>{horizon}-bar walk-forward</strong><span>{raw.origins_attempted ?? '—'} origins attempted</span></div>
          <ScoreTable entries={entries}/>
          <div className="skill-row"><span>OU availability: {pctText(raw.ou_operational_availability?.availability_rate)}</span><span>OU common origins: {raw.ou_vs_random_walk_common_origins?.common_origin_count ?? '—'}</span><span>OU rejections: {Object.values(raw.ou_rejections || {}).reduce((sum: number, value: any) => sum + Number(value || 0), 0)}</span></div>
          <Details title="Volatility forecast QLIKE and paired OU/RW comparison" value={{ volatility_validation: raw.volatility_validation, drift_vs_random_walk_common_origins: raw.drift_vs_random_walk_common_origins, ou_vs_random_walk_common_origins: raw.ou_vs_random_walk_common_origins, ou_rejections: raw.ou_rejections }}/>
        </section>;
      })}
      <Details title="Walk-forward methodology and data source" value={{ validation_method: result.validation_method, training_window: result.training_window, first_timestamp: result.first_timestamp, last_timestamp: result.last_timestamp, data: result.data, limitations: result.limitations }}/>
    </div>;
  }
  if (kind === 'arima') {
    const entries = [
      { name: 'ARIMA', metrics: result.arima || {}, sample: result.successful_origins },
      { name: 'Random walk', metrics: result.random_walk_baseline || {}, sample: result.successful_origins },
    ];
    return <div className="research-result">
      <div className="result-section-head"><strong>{result.horizon_bars ?? '—'}-bar ARIMA comparison</strong><span>{result.successful_origins ?? 0}/{result.requested_origins ?? 0} origins scored</span></div>
      <ScoreTable entries={entries} priceScale={10000}/>
      <div className="skill-row"><span>ARIMA MAE skill vs RW: {pctText(result.arima_mae_skill_vs_random_walk)}</span><span>90% interval width: {fmt(result.arima?.interval_90_mean_width_pips, 1)} pips</span><span>Failed origins: {result.failed_origins ?? '—'}</span></div>
      <Details title="Interval and volatility challenger" value={{ garch_volatility_challenger: result.garch_volatility_challenger, failures: result.failures, interpretation: result.interpretation }}/>
    </div>;
  }
  if (kind === 'msm') {
    const entries = [
      { name: 'Markov switching', metrics: result.msm || {}, sample: result.successful_origins },
      { name: 'Random walk', metrics: result.random_walk_baseline || {}, sample: result.successful_origins },
    ];
    return <div className="research-result">
      <div className="result-section-head"><strong>{result.horizon_bars ?? '—'}-bar regime-switching comparison</strong><span>{result.successful_origins ?? 0}/{result.requested_origins ?? 0} origins scored</span></div>
      <ScoreTable entries={entries} priceScale={10000}/>
      <div className="skill-row"><span>MSM MAE skill vs RW: {pctText(result.msm_mae_skill_vs_random_walk)}</span><span>90% interval coverage: {pctText(result.msm?.interval_90_coverage)}</span><span>Failed origins: {result.failed_origins ?? '—'}</span></div>
      <Details title="Regime stability and fitting runtime" value={{ regime_stability: result.regime_stability, runtime: result.runtime, workload: result.workload, failures: result.failures }}/>
    </div>;
  }
  return <div className="research-result"><div className="result-section-head"><strong>{result.status || 'Research result'}</strong><span>{result.successful_origins ?? result.origins_scored ?? result.n ?? '—'} scored observations</span></div><Details title="Full result and diagnostics" value={result}/></div>;
}

export default function ExtendedWorkspace({ tab, data, runs, runErrors, loadingKey, onRun }: Props) {
  if (tab === 'Macro') {
    const macro = data.macro || {};
    const market = data.market || {};
    const sourceHealth = macro.source_health || {};
    const calendar = macro.calendar || {};
    const events = calendar.events || [];
    const fred = macro.fred || {};
    const cpi = macro.cpi || {};
    const headline = cpi.headline || {};
    const core = cpi.core || {};
    const latestRelease = cpi.latest_release || {};
    const derivedFactors = fred.derived_factors || {};
    return <section className="workspace-view extended-workspace">
      <div className="intro-strip"><div className="intro-icon"><Globe2 size={19}/></div><div><strong>Macro &amp; event intelligence</strong><p>Source-stamped economic context. Macro availability is separate from demonstrated predictive value.</p></div><Tag value={macro.status || 'awaiting source data'}/></div>
      <div className="metric-grid four">
        <Metric label="CALENDAR EVENT RISK" value={calendar.event_risk || 'UNKNOWN'} note={(calendar.upcoming_high_impact_count ?? 0) + ' high · ' + (calendar.upcoming_medium_impact_count ?? 0) + ' medium impact'}/>
        <Metric label="OFFICIAL CPI" value={cpi.status || sourceHealth.official_cpi || '—'} note="US Bureau of Labor Statistics"/>
        <Metric label="FRED CONTEXT" value={fred.status || sourceHealth.fred || '—'} note="Federal Reserve Bank of St. Louis"/>
        <Metric label="FORECAST INTEGRATION" value={macro.forecast_integration?.status || '—'} note="Not a validated forecasting input"/>
      </div>
      <div className="two-column">
        <Panel title="Economic calendar" note="Upcoming and recent events returned by the connected calendar source">
          {Array.isArray(events) && events.length ? <div className="extended-event-list">{events.slice(0, 12).map((event: any, index: number) => <article className="extended-event" key={event.id || event.timestamp || index}><div><strong>{event.title || event.name || event.event || 'Economic release'}</strong><small>{event.datetime_utc || event.datetime || event.date || event.time || event.release_time || 'Time not supplied by source'}</small></div><Tag value={event.impact || event.importance || event.status || 'scheduled'}/></article>)}</div> : <div className="empty-state"><Clock3 size={21}/><strong>No calendar events in the returned payload</strong><p>The source may be unavailable or expose a different event schema. Inspect the response below.</p></div>}
        </Panel>
        <Panel title="Macro source health" note="Each provider is evaluated independently"><SourceRows value={sourceHealth}/><p className="tiny-note">Unavailable inputs are not silently replaced with invented values.</p></Panel>
      </div>
      <div className="two-column">
        <Panel title="Official inflation data" note="BLS release and observation metadata">
          <div className="health-line"><span>Source status</span><Tag value={cpi.status || 'not returned'}/></div>
          <div className="health-line"><span>Latest CPI period</span><b>{headline.latest_period || latestRelease.reference_period || '—'}</b></div>
          <div className="health-line"><span>Headline MoM / YoY</span><b>{fmt(headline.mom_percent, 2)}% / {fmt(headline.yoy_percent, 2)}%</b></div>
          <div className="health-line"><span>Core MoM / YoY</span><b>{fmt(core.mom_percent, 2)}% / {fmt(core.yoy_percent, 2)}%</b></div>
          <div className="health-line"><span>Official release time</span><b>{latestRelease.release_timestamp_local || 'Not matched to official release schedule'}</b></div>
          <div className="health-line"><span>Consensus / surprise</span><Tag value={latestRelease.reliable_surprise ? 'verified' : 'unavailable'}/></div>
          <p className="tiny-note">V6 does not claim a reliable CPI surprise without point-in-time consensus and original first-release actual vintages.</p>
          <Details title="BLS release schedule, revision policy and calendar reconciliation" value={cpi}/>
        </Panel>
        <Panel title="FRED and other macro inputs" note="Series, timestamps and source diagnostics">
          <div className="health-line"><span>FRED status</span><Tag value={fred.status || 'not returned'}/></div>
          {Object.entries(derivedFactors).map(([name, factor]: [string, any]) => <div className="health-line" key={name}><span>{name.replace(/_/g, ' ')}</span><b>{factor.spread_percentage_points !== undefined && factor.spread_percentage_points !== null ? fmt(factor.spread_percentage_points, 2) + ' pp' : factor.status || '—'}</b></div>)}
          <Details title="FRED series, observation windows and provenance" value={fred}/><Details title="Other runtime macro inputs" value={macro.other_macro_inputs}/>
        </Panel>
      </div>
      <Panel title="Event coverage and market context" note="Market observations are kept separate from scheduled macro events">
        <div className="health-line"><span>Calendar coverage verified</span><Tag value={calendar.coverage_verified ? 'verified' : 'not verified'}/></div>
        <div className="health-line"><span>Coverage window</span><b>{calendar.coverage_start_utc || '—'} to {calendar.coverage_end_utc || '—'}</b></div>
        <div className="health-line"><span>Macro forecast role</span><Tag value={macro.forecast_integration?.status || 'context only'}/></div>
        <Details title="H1 market snapshot and provenance" value={market}/><Details title="Complete macro response and limitations" value={macro}/>
      </Panel>
    </section>;
  }

  if (tab === 'Synthetic') {
    const synthetic = data.synthetic || {};
    const architecture = synthetic.architecture || {};
    const routes = architecture.routes || {};
    const capture = synthetic.capture || {};
    return <section className="workspace-view extended-workspace">
      <div className="intro-strip"><div className="intro-icon purple"><Network size={19}/></div><div><strong>Synthetic FX research fabric</strong><p>Cross-rate reconstructions and direct reference paths remain distinct from primary spot data. This is research infrastructure, not a broker quote.</p></div><Tag value={synthetic.status || 'unavailable'}/></div>
      <div className="metric-grid four">
        <Metric label="CAPTURE SERVICE" value={capture.status || capture.state || '—'} note="BiQuote stream capture"/>
        <Metric label="TIMEFRAMES" value={(architecture.timeframes || []).join(' · ') || '—'} note="Configured archive intervals"/>
        <Metric label="FORECAST INTEGRATION" value="Restricted" note={architecture.forecast_integration || 'No public integration status'}/>
        <Metric label="EXECUTION" value="Disabled" note="Synthetic data is not broker-executable" tone="warn"/>
      </div>
      <div className="two-column">
        <Panel title="Cross-rate construction" note="Route formulas returned by V6">{Object.entries(routes).map(([route, formula]) => <div className="extended-route" key={route}><span>{route}</span><strong>{String(formula)}</strong></div>)}</Panel>
        <Panel title="Data integrity constraints" note="Lineage and eligibility controls">
          <div className="health-line"><span>Source independence</span><Tag value={architecture.source_independence || 'not verified'}/></div>
          <div className="health-line"><span>Direct reference candles</span><b>{architecture.direct_reference_candles || '—'}</b></div>
          <div className="health-line"><span>Source</span><b>{architecture.source || '—'}</b></div>
          <p className="warning-inline">Detailed synthetic candles, comparisons and challenger results require a server-side research key. The browser must not contain that key; a safe redacted backend read interface is required before public exposure.</p>
        </Panel>
      </div>
      <Panel title="Capture service diagnostics" note="Read-only status without exposing protected research credentials"><Details title="Capture status" value={capture}/><Details title="Synthetic FX architecture" value={architecture}/></Panel>
    </section>;
  }

  if (tab === 'Models') {
    const status = data.status || {};
    const aire = data.aire || {};
    const checks = [
      { key: 'adaptive', title: 'Adaptive accuracy validation', note: 'Nested rolling validation on completed H1 candles', path: '/v6/adaptive-accuracy?timeframe=H1&minimum_training_candles=400&max_origins=20' },
      { key: 'benchmarks', title: 'Mathematical benchmark suite', note: '72-bar point, probability and volatility benchmark; GARCH disabled for this interactive run', path: '/v6/research/mathematical-benchmarks?minimum_training_candles=800&max_origins=30&origin_step_bars=12&include_garch=false' },
      { key: 'walkforward', title: 'Walk-forward model validation', note: 'Random walk, drift and OU on matched chronological origins', path: '/v6/walk-forward-model-validation?timeframe=H1&minimum_training_candles=300&max_origins=30' },
      { key: 'tar', title: 'TAR / SETAR challenger validation', note: 'Threshold autoregression against random walk, MSM and ARIMA', path: '/v6/walk-forward-tar-validation?timeframe=H1&horizon_bars=24&minimum_training_candles=600&max_origins=8&origin_step_bars=24&simulation_count=1000&bootstrap_replicates=500' },
      { key: 'arima', title: 'ARIMA rolling-origin backtest', note: 'ARIMA compared with the random-walk baseline; two origins', path: '/v6/research/arima-rolling-backtest?timeframe=H1&horizon_bars=24&origins=2' },
      { key: 'msm', title: 'Markov-switching rolling backtest', note: 'Full asynchronous workload; two 24-bar origins', path: '/v6/research/msm-rolling-backtest?horizon_bars=24&origins=2' },
      { key: 'outcomes', title: 'First-passage outcome probabilities', note: 'Selected-model conditional target-before-adverse probabilities', path: '/v6/outcome-probabilities?timeframe=H1&horizon_bars=24&target_pips=10&adverse_pips=10&simulations=2000' },
      { key: 'pathbacktest', title: 'Timestamped path backtest', note: 'Historical path and OHLC trade-plan evaluation with explicit round-trip cost', path: '/v6/walk-forward-path-backtest?timeframe=H1&horizon_bars=24&simulations=100&minimum_training_candles=240&max_origins=10&round_trip_cost_pips=1.2' },
    ];
    return <section className="workspace-view extended-workspace">
      <div className="intro-strip"><div className="intro-icon amber"><Cpu size={19}/></div><div><strong>V6 Model Lab</strong><p>Run evidence-generating tests on demand. A model is not promoted merely because it returns a result or beats one metric.</p></div><Tag value={aire.model_health?.status || 'registry not checked'}/></div>
      <div className="metric-grid four">
        <Metric label="REGISTERED MODELS" value={aire.model_health?.model_count ?? '—'} note="AIRE registry"/>
        <Metric label="DEGRADED MODELS" value={aire.model_health?.degraded_count ?? '—'} note="Reported by model health"/>
        <Metric label="AWAITING DATA" value={aire.model_health?.awaiting_data_count ?? '—'} note="No fresh evidence yet"/>
        <Metric label="ARENA STATUS" value={status.forecast_arena_enabled ? 'Enabled' : 'Not confirmed'} note={status.mode || 'V6 runtime'}/>
      </div>
      <Panel title="Research runs" note="User-triggered checks; duration depends on provider freshness and available compute">
        <div className="extended-run-grid">{checks.map((check) => <article className="extended-run" key={check.key}>
          <div className="extended-run-icon"><BarChart3 size={17}/></div><div className="extended-run-copy"><strong>{check.title}</strong><p>{check.note}</p></div>
          <button className="button primary" disabled={loadingKey !== ''} onClick={() => onRun(check.key, check.path)}><Play size={14}/>{loadingKey === check.key ? 'Running…' : loadingKey ? 'Wait for current run' : 'Run test'}</button>
          {runErrors[check.key] && <div className="inline-warning"><AlertTriangle size={14}/>{runErrors[check.key]}</div>}
          {runs[check.key] && <ResearchResults kind={check.key} result={runs[check.key]}/>}
          {runs[check.key] && <Details title="Raw API response and full diagnostics" value={runs[check.key]}/>}
        </article>)}</div>
      </Panel>
      <div className="two-column">
        <Panel title="Promotion governance" note="Current V6 safeguards">
          <div className="health-line"><span>Automatic promotion</span><Tag value={aire.automatic_model_promotion === true ? 'enabled' : 'disabled'}/></div>
          <div className="health-line"><span>Trading enabled</span><Tag value={status.live_trading_enabled === true ? 'enabled' : 'disabled'}/></div>
          <div className="health-line"><span>Execution mode</span><b>{status.mode || 'research'}</b></div><p className="tiny-note">Validation results remain research evidence. They do not authorize automatic promotion or live execution.</p>
        </Panel>
        <Panel title="AIRE model health" note="Model registry snapshot"><Details title="Model health payload" value={aire.model_health}/><Details title="V6 status payload" value={status}/></Panel>
      </div>
    </section>;
  }

  const runtime = data.runtime || {};
  const process = runtime.process || {};
  const architecture = data.architecture || {};
  const schedulers = runtime.schedulers || {};
  const schedulerRows = Array.isArray(schedulers) ? schedulers : Object.entries(schedulers).map(([name, value]) => ({ name, ...(value as any) }));
  return <section className="workspace-view extended-workspace">
    <div className="intro-strip"><div className="intro-icon"><Workflow size={19}/></div><div><strong>V6 operations console</strong><p>Process resources, workload gates, scheduler state and service architecture. Diagnostics are read-only.</p></div><Tag value={runtime.service || architecture.status || 'awaiting runtime'}/></div>
    <div className="metric-grid four">
      <Metric label="PROCESS UPTIME" value={process.uptime_seconds === undefined ? '—' : fmt(Number(process.uptime_seconds) / 3600) + ' hr'} note={process.started_at_utc || 'Process start not reported'}/>
      <Metric label="MEMORY RSS" value={process.rss_mb === undefined || process.rss_mb === null ? '—' : fmt(process.rss_mb) + ' MB'} note={'Limit ' + (process.memory_limit_mb ?? '—') + ' MB'}/>
      <Metric label="HEAVY WORK" value={runtime.heavy_work?.active_count ?? runtime.heavy_work?.active ?? '—'} note="Current reserved workloads"/>
      <Metric label="SCHEDULERS" value={schedulerRows.length || '—'} note="Runtime scheduler snapshots"/>
    </div>
    <div className="two-column">
      <Panel title="Scheduler status" note="Observed scheduler snapshots from the running Render process">
        {schedulerRows.length ? schedulerRows.map((row: any, index: number) => <div className="health-line" key={row.name || row.scheduler || index}><span>{row.name || row.scheduler || 'Scheduler'}</span><Tag value={row.status || row.state || 'unknown'}/></div>) : <div className="empty-state"><Clock3 size={20}/><strong>No scheduler snapshots returned</strong><p>The process may not have initialized its scheduler registry yet.</p></div>}
      </Panel>
      <Panel title="Runtime workload gate" note="Memory-aware concurrency and active jobs">
        <Details title="Heavy-work reservations" value={runtime.heavy_work}/>
        <div className="health-line"><span>Memory limit source</span><b>{process.memory_limit_source || '—'}</b></div><div className="health-line"><span>Service uptime</span><b>{fmt(process.uptime_seconds, 0)} sec</b></div>
      </Panel>
    </div>
    <Panel title="Live diagnostics on demand" note="Read-only evidence calls; these query upstream market providers">
      <div className="extended-run-grid">
        <article className="extended-run">
          <div className="extended-run-icon"><Database size={17}/></div>
          <div className="extended-run-copy"><strong>Provider evidence comparison</strong><p>Compare source-stamped provider observations and timings for H1.</p></div>
          <button className="button primary" disabled={loadingKey !== ''} onClick={() => onRun('providerEvidence', '/v6/provider-evidence?timeframe=H1')}>
            {loadingKey === 'providerEvidence' ? 'Loading…' : 'Fetch evidence'}
          </button>
          {runs.providerEvidence && <div className="health-line">
            <span>Provider response state</span>
            <b>{loadingKey === 'providerEvidence'
              ? 'REFRESH IN PROGRESS · PREVIOUS RESPONSE RETAINED'
              : runErrors.providerEvidence
                ? 'STALE · LAST REFRESH FAILED'
                : runs.providerEvidence.retrieval_state === 'complete'
                  ? 'FRESH · COMPLETE PROVIDER RETRIEVAL'
                  : runs.providerEvidence.retrieval_state === 'partial'
                    ? 'FRESH · PARTIAL PROVIDER RETRIEVAL'
                    : runs.providerEvidence.retrieval_state === 'unavailable'
                      ? 'FRESH RETRIEVAL · NO REQUIRED SOURCE AVAILABLE'
                      : 'FRESH RESPONSE · RETRIEVAL STATE NOT REPORTED'}</b>
          </div>}
          {runs.providerEvidence && loadingKey === 'providerEvidence' && <div className="inline-warning">
            <AlertTriangle size={14}/> Refresh is still running. The previous successful provider response from {runs.providerEvidence.retrieved_at_utc || 'an unknown time'} remains visible; do not treat it as a live refresh.
          </div>}
          {runs.providerEvidence && runErrors.providerEvidence && <div className="inline-warning">
            <AlertTriangle size={14}/> STALE RETAINED DATA — NOT A FRESH RETRIEVAL. Last successful response: {runs.providerEvidence.retrieved_at_utc || 'timestamp unavailable'}. Latest refresh failed: {runErrors.providerEvidence}
          </div>}
          {runs.providerEvidence && !loadingKey && !runErrors.providerEvidence && runs.providerEvidence.retrieval_state === 'partial' && <div className="inline-warning">
            <AlertTriangle size={14}/> FRESH PARTIAL PROVIDER DATA — the request completed, but one or more required providers were unavailable or timed out. Available provider observations are retained; this is not a complete source set.
          </div>}
          {runs.providerEvidence && !loadingKey && !runErrors.providerEvidence && runs.providerEvidence.retrieval_state === 'unavailable' && <div className="inline-warning">
            <AlertTriangle size={14}/> FRESH RETRIEVAL, NO USABLE REQUIRED PROVIDER DATA — inspect provider-level failure details below.
          </div>}
          {runs.providerEvidence && !loadingKey && !runErrors.providerEvidence && Object.values(runs.providerEvidence.providers || {}).some((provider: any) => provider?.stale_cache_fallback || ['stale', 'stale_cache'].includes(provider?.freshness_status)) && <div className="inline-warning">
            <AlertTriangle size={14}/> PROVIDER-LEVEL STALE CACHE INCLUDED — the endpoint responded, but at least one provider observation came from a stale fallback cache. Inspect each provider's freshness metadata before using it.
          </div>}
          {!runs.providerEvidence && runErrors.providerEvidence && <div className="inline-warning">
            <AlertTriangle size={14}/>{runErrors.providerEvidence}
          </div>}
          {runs.providerEvidence && <Details title="Provider evidence result" value={runs.providerEvidence}/>}
        </article>
        <article className="extended-run"><div className="extended-run-icon"><Activity size={17}/></div><div className="extended-run-copy"><strong>Full H1 market snapshot</strong><p>Completed OHLC, provider quality and freshness metadata.</p></div><button className="button primary" disabled={loadingKey !== ''} onClick={() => onRun('marketSnapshot', '/v6/market-snapshot?timeframe=H1')}>{loadingKey === 'marketSnapshot' ? 'Loading…' : 'Fetch snapshot'}</button>{runErrors.marketSnapshot && <div className="inline-warning">{runErrors.marketSnapshot}</div>}{runs.marketSnapshot && <Details title="Market snapshot result" value={runs.marketSnapshot}/>}</article>
      </div>
    </Panel>
    <Panel title="AIRE architecture and governance" note="Registered subsystems and operational constraints">
      <div className="health-line"><span>Scheduler state</span><Tag value={architecture.scheduler_status || architecture.scheduler_state || 'unknown'}/></div>
      <div className="health-line"><span>Scheduler cadence</span><b>{architecture.scheduler_cadence || architecture.cadence?.description || '—'}</b></div>
      <div className="health-line"><span>Reflection mode</span><b>{architecture.reflection_mode || '—'}</b></div>
      <div className="health-line"><span>Automatic promotion</span><Tag value={architecture.automatic_model_promotion ? 'enabled' : 'disabled'}/></div>
      <Details title="Full AIRE architecture" value={architecture}/><Details title="Full runtime diagnostics" value={runtime}/><Details title="Backend market-quality response" value={data.quality}/>
    </Panel>
  </section>;
}
