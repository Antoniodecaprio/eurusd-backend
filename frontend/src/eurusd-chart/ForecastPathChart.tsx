import { useState } from 'react';
import { formatTime } from './render';
import type { ForecastPoint } from './types';
import './eurusd-chart.css';

/** Median path with its 90% band, for the existing Forecast screen. Plain SVG. */
export default function ForecastPathChart({ points, referencePrice, timeZone = 'Africa/Kampala', timeZoneLabel = 'EAT' }: { points: ForecastPoint[]; referencePrice?: number; timeZone?: string; timeZoneLabel?: string }) {
  const [hover, setHover] = useState<number | null>(null);
  if (points.length < 2) return <div className="ec ec-muted">No forecast path.</div>;
  const W = 800, H = 320, AXIS = 70, n = points.length;
  const lows = points.map((p) => p.lower90), highs = points.map((p) => p.upper90);
  const reference = Number.isFinite(referencePrice) && Number(referencePrice) > 0 ? Number(referencePrice) : undefined;
  const spread = Math.max(...highs) - Math.min(...lows);
  const pad = spread * 0.08 || 0.0005;
  const min = Math.min(...lows, ...(reference !== undefined ? [reference] : [])) - pad, max = Math.max(...highs, ...(reference !== undefined ? [reference] : [])) + pad;
  const x = (i: number) => (i / (n - 1)) * (W - AXIS), y = (v: number) => ((max - v) / (max - min)) * H;
  const path = (get: (p: ForecastPoint) => number) => points.map((p, i) => `${i ? 'L' : 'M'}${x(i)},${y(get(p))}`).join('');
  const band90 = path((p) => p.upper90) + [...points.keys()].reverse().map((i) => `L${x(i)},${y(points[i].lower90)}`).join('') + 'Z';
  const has50 = points.every((p) => Number.isFinite(p.lower50) && Number.isFinite(p.upper50));
  const band50 = has50 ? path((p) => p.upper50!) + [...points.keys()].reverse().map((i) => `L${x(i)},${y(points[i].lower50!)}`).join('') + 'Z' : null;
  const at = points[hover ?? n - 1];
  return <div className="ec">
    <div className="ec-read"><b className="ec-when">{formatTime(Date.parse(at.time), timeZone, 'full')} {timeZoneLabel}</b>
      <span>Median <b>{at.median.toFixed(5)}</b></span>{at.lower50 != null && at.upper50 != null && <span>50% range <b>{at.lower50.toFixed(5)} – {at.upper50.toFixed(5)}</b></span>}<span>90% range <b>{at.lower90.toFixed(5)} – {at.upper90.toFixed(5)}</b></span></div>
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', touchAction: 'pan-y' }} role="img" aria-label="Forecast path"
      onPointerMove={(e) => { const r = e.currentTarget.getBoundingClientRect(); setHover(Math.max(0, Math.min(n - 1, Math.round((((e.clientX - r.left) / r.width) * W / (W - AXIS)) * (n - 1))))); }}
      onPointerLeave={() => setHover(null)}>
      {[0.1, 0.35, 0.6, 0.85].map((f) => { const v = max - f * (max - min); return <g key={f}><line x1={0} x2={W - AXIS} y1={y(v)} y2={y(v)} stroke="var(--ec-line)"/><text x={W - AXIS + 6} y={y(v) + 4} fill="var(--ec-muted)" fontSize="13">{v.toFixed(5)}</text></g>; })}
      {reference !== undefined && <g><line x1={0} x2={W - AXIS} y1={y(reference)} y2={y(reference)} stroke="var(--ec-muted)" strokeDasharray="6 4" strokeWidth="1.5"/><text x={8} y={y(reference) - 8} fill="var(--ec-muted)" fontSize="12">Forecast origin {reference.toFixed(5)}</text></g>}
      <path d={band90} fill="var(--ec-forecast)" opacity="0.14"/>
      {band50 && <path d={band50} fill="var(--ec-forecast)" opacity="0.30"/>}
      <path d={path((p) => p.median)} fill="none" stroke="var(--ec-forecast)" strokeWidth="2.5"/>
      {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={0} y2={H} stroke="var(--ec-muted)" strokeDasharray="4 4"/>}
    </svg>
  </div>;
}
