// Pure helpers for the Overview screen. No React here so they can be tested directly.
export type Json = Record<string, any>;

export const LIVE_MAX_AGE_SECONDS = 15;
export const MINIMUM_SCORED = 30;

export type RouteQuote = { route: string; bid: number; ask: number; mid: number; spreadPips: number; time: string; ageSeconds: number };

/** Fresh cross-rate quotes only; anything old or incomplete is dropped rather than shown as live. */
export function liveQuotes(body: Json | null | undefined, now: number): RouteQuote[] {
  return ['GBP', 'JPY', 'CHF'].flatMap((route) => {
    const q = body?.synthetic_routes?.[route];
    const time = Date.parse(q?.event_timestamp_utc);
    const ageSeconds = Math.max(0, (now - time) / 1000);
    if (q?.status !== 'available' || !(Number(q.mid) > 0) || !Number.isFinite(time) || ageSeconds > LIVE_MAX_AGE_SECONDS) return [];
    return [{ route, bid: Number(q.bid), ask: Number(q.ask), mid: Number(q.mid), spreadPips: Number(q.spread_pips), time: q.event_timestamp_utc, ageSeconds }];
  });
}

export function sessionLabel(status: unknown): { closed: boolean; text: string } {
  const value = String(status ?? '').toLowerCase();
  if (!value) return { closed: false, text: 'Session unknown' };
  if (value.startsWith('closed')) return { closed: true, text: value.includes('holiday') ? 'Closed for holiday' : 'Closed for weekend' };
  return { closed: false, text: 'Market open' };
}

export function latestByHorizon(records: Json[] | undefined, horizon: number): Json | null {
  const matches = (records || []).filter((record) => Number(record?.horizon_bars ?? record?.payload?.horizon_bars) === horizon);
  matches.sort((a, b) => Date.parse(b.issued_at) - Date.parse(a.issued_at));
  return matches[0] || null;
}

export function forecastView(record: Json) {
  const payload = record.payload || {};
  const model = payload.supplementary_models?.BMA;
  const quality = payload.data?.quality || {};
  const usable = model?.status === 'available' && Number(model.median) > 0;
  return {
    issuedAt: record.issued_at as string,
    originAt: (record.origin_candle_open_utc || payload.origin_candle_open_utc) as string,
    spot: Number(record.spot),
    median: usable ? Number(model.median) : null,
    lower: usable ? Number(model.interval_90?.lower) : null,
    upper: usable ? Number(model.interval_90?.upper) : null,
    probabilityUp: usable ? Number(model.probability_up) : null,
    oldData: Boolean(quality.stale) || quality.ready === false,
    marketClosed: Array.isArray(quality.reasons) && quality.reasons.includes('fx_market_closed'),
    scored: Boolean(record.scored_at),
  };
}

export function trackRecord(leaderboard: Json | null | undefined) {
  const model = leaderboard?.leaderboard?.BMA;
  const benchmark = leaderboard?.benchmark_leaderboard?.RANDOM_WALK;
  const n = Number(model?.n ?? 0);
  const error = Number(model?.mae_pips);
  const noChange = Number(benchmark?.mae_pips);
  return {
    n,
    error: n > 0 && Number.isFinite(error) ? error : null,
    noChangeError: n > 0 && Number.isFinite(noChange) ? noChange : null,
    enough: n >= MINIMUM_SCORED,
  };
}
