// Input schema. Times are ISO-8601 strings in UTC. Prices are plain numbers.
export type Timeframe = 'M15' | 'H1' | 'H4' | 'D1';

export interface CandleOHLC { open: number; high: number; low: number; close: number }
export interface Candle {
  time: string;            // bucket start, e.g. "<YYYY-MM-DD>T<HH:mm>:00Z"
  open: number; high: number; low: number; close: number;
  /** Synthetic cross BID/ASK OHLC only when the selected source actually supplies them. */
  bid?: CandleOHLC;
  ask?: CandleOHLC;
  spreadOHLC?: CandleOHLC;
  ticks?: number;          // provider-supplied quote/observation update count; not consolidated trade ticks
  spread?: number;         // ask - bid at close, in price units
  complete?: boolean;      // false while the candle is still forming
  partialSince?: string;   // set when the live stream joined after the candle opened
  continuity?: string;     // interrupted, reconnect-partial or late-join provenance
}
export interface Tick {
  time: string; mid: number; bid?: number; ask?: number;
  providerFamily?: string;
  route?: string;
  priceBasis?: string;
  /** Server-built forming candle per timeframe, covering prices from before this page opened. */
  candles?: Partial<Record<Timeframe, {
    time: string; open: number; high: number; low: number; close: number;
    partial_since?: string; continuity?: string;
    previous_partial?: { time: string; partial_since: string; continuity: string };
  }>>;
}
export interface ForecastPoint { time: string; median: number; lower50?: number; upper50?: number; lower90: number; upper90: number }
export interface Forecast { label: string; points: ForecastPoint[] }
export interface ChartEvent { time: string; title: string }
export interface Source { id: string; label: string; note?: string }

/** Implement this to connect any backend. Only `sources` and `getCandles` are required. */
export interface ChartDataAdapter {
  /** Three source types are shown in the selector; routes is a subordinate currency-cross selector. */
  sources: Source[];
  routes?: Source[];
  getCandles(source: string, tf: Timeframe, signal: AbortSignal, route?: string, historyMode?: string): Promise<Candle[]>;
  /** Call onTick for each fresh quote. Return a function that stops it. */
  subscribeTicks?(source: string, onTick: (t: Tick) => void, onStatus: (s: string) => void, route?: string, metadata?: ChartSourceMetadata): () => void;
  getForecast?(source: string, tf: Timeframe, signal: AbortSignal): Promise<Forecast | null>;
  getEvents?(signal: AbortSignal): Promise<ChartEvent[]>;
}


export interface ChartIndicatorPoint {
  time: string;
  [key: string]: string | number | null | undefined;
}
export interface ChartStructureLevel {
  price?: number;
  type?: string;
  position?: string;
  kind?: string;
  touch_count?: number;
  [key: string]: unknown;
}

export interface ChartRangePoint {
  time: string;
  lower90: number;
  lower50: number;
  median: number;
  upper50: number;
  upper90: number;
}

export interface ChartRangeWorstMiss {
  issued_at?: string;
  target_candle_open_utc?: string;
  interval_score_90_pips?: number | null;
  outside_90?: boolean;
}

export interface ChartRangeTrackRecord {
  status?: 'provisional' | 'evaluated' | string;
  forecasts_scored?: number;
  forecasts_independent?: number;
  overlapping_forecasts?: number;
  coverage_50?: number | null;
  coverage_90?: number | null;
  mean_interval_score_50_pips?: number | null;
  mean_interval_score_90_pips?: number | null;
  worst_misses?: ChartRangeWorstMiss[];
  minimum_independent_outcomes?: number;
}

export interface ChartRangeReviewSegment extends ChartRangeTrackRecord {
  segment: string;
  proposal?: string | null;
  automatic_changes_applied?: false;
}

export interface ChartRangeMonthlyReview {
  status?: 'provisional' | 'reviewable' | string;
  window_days?: number;
  window_start?: string;
  window_end?: string;
  segments?: ChartRangeReviewSegment[];
  automatic_changes_applied?: false;
  minimum_independent_outcomes?: number;
}

export interface ChartRangeForecast {
  status?: string;
  range_type?: 'no_drift' | string;
  centre_method?: string;
  origin_candle_open_utc?: string;
  target_candle_open_utc?: string;
  horizon_bars?: number;
  points?: ChartRangePoint[];
  terminal?: ChartRangePoint;
  record_immutable?: boolean;
  reason?: string;
  completed_candles?: number;
  scored_now?: number;
  track_record?: ChartRangeTrackRecord;
  monthly_review?: ChartRangeMonthlyReview;
  trading_enabled?: false;
}

/** Source lineage and coverage reported by the V6 chart endpoint. */
export interface ChartSourceMetadata {
  provider?: string;
  provider_family?: string;
  provider_selection?: string;
  history_mode?: string | null;
  route?: string | null;
  route_formula?: string | null;
  timeframe?: Timeframe;
  candle_count?: number;
  completed_candle_count?: number;
  latest_candle_time?: string | null;
  oldest_candle_time?: string | null;
  retrieved_at_utc?: string;
  source_fetched_at_utc?: string | null;
  source_cache_status?: string | null;
  source_cache_age_seconds?: number | null;
  price_basis?: string | null;
  source_independence_status?: string | null;
  source_semantics?: {
    price?: string;
    high_low_semantics?: string;
    price_basis?: string;
    volume?: string;
    source_independence?: string;
    forecast_eligibility?: string;
    [key: string]: unknown;
  };
  indicator_schema_version?: string;
  indicator_series?: ChartIndicatorPoint[];
  indicators_latest?: Record<string, unknown>;
  directional_bias?: string;
  momentum?: Record<string, unknown>;
  trend?: Record<string, unknown>;
  trend_strength?: Record<string, unknown>;
  volatility?: Record<string, unknown>;
  atr_levels?: Record<string, unknown> | null;
  structure?: {
    support_resistance_levels?: ChartStructureLevel[];
    nearest_supports?: ChartStructureLevel[];
    nearest_resistances?: ChartStructureLevel[];
    previous_bar_pivots?: Record<string, unknown>;
    confirmed_swings?: Array<Record<string, unknown>>;
    fibonacci?: Record<string, unknown> | null;
    market_structure?: string;
    confirmation_policy?: string;
    [key: string]: unknown;
  };
  volume_semantics?: string;
  data_quality?: Record<string, unknown>;
  chart_range_forecast?: ChartRangeForecast;
  data?: Record<string, unknown>;
  quality?: {
    requested_candle_count?: number;
    completed_candle_count?: number;
    history_completeness?: string;
    history_depth_source?: string;
    lookback_days?: number;
    [key: string]: unknown;
  };
}

/** Metadata is attached to the fetched array once, then retained in component state. */
export type CandleSeries = Candle[] & { metadata?: ChartSourceMetadata };
