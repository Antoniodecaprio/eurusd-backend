import type { ReactNode } from 'react';

export const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'https://eurusd-v6-staging-keiu.onrender.com').replace(/\/$/, '');

export function price(value: unknown): string {
  if (value === null || value === undefined || value === '') return '—';
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(5) : '—';
}
export function ageText(value: unknown): string {
  const seconds = Number(value);
  if (value === null || value === undefined || !Number.isFinite(seconds) || seconds < 0) return '—';
  if (seconds < 90) return Math.round(seconds) + ' sec';
  if (seconds < 5400) return Math.round(seconds / 60) + ' min';
  return (seconds / 3600).toFixed(1) + ' hr';
}
export function localTime(value: unknown): string {
  if (!value) return '—';
  const date = new Date(String(value));
  return Number.isNaN(date.getTime()) ? String(value) : new Intl.DateTimeFormat('en-UG', {
    timeZone: 'Africa/Kampala', dateStyle: 'medium', timeStyle: 'short',
  }).format(date) + ' EAT';
}
export function labelize(value: unknown): string {
  return String(value ?? '—').replace(/_/g, ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
}
export function SectionHeading({ title, note, action }: { title: string; note?: string; action?: ReactNode }) {
  return <div className="section-heading"><div><h2>{title}</h2>{note && <p>{note}</p>}</div>{action}</div>;
}
export function StatusTag({ value }: { value: unknown }) {
  const text = String(value ?? 'unknown').toLowerCase();
  const tone = ['ready', 'available', 'online', 'operational', 'success', 'healthy', 'live', 'open'].includes(text) ? 'good'
    : ['stale', 'degraded', 'partial', 'warming', 'market_closed', 'awaiting_data', 'delayed', 'provisional'].includes(text) ? 'warn'
    : ['failed', 'error', 'offline', 'unavailable', 'stalled'].includes(text) ? 'bad' : 'neutral';
  return <span className={'status-tag ' + tone}>{labelize(value)}</span>;
}
export function Panel({ title, note, children, className = '' }: { title?: string; note?: string; children: ReactNode; className?: string }) {
  return <section className={'panel ' + className}>{(title || note) && <div className="panel-title"><div>{title && <h3>{title}</h3>}{note && <p>{note}</p>}</div></div>}{children}</section>;
}
