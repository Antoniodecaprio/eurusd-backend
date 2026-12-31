// Input schema. Times are ISO-8601 strings in UTC. Prices are plain numbers.
export type Timeframe = 'M15' | 'H1' | 'H4' | 'D1';

export interface Candle {
  time: string;            // bucket start, e.g. "<YYYY-MM-DD>T<HH:mm>:00Z"
  open: number; high: number; low: number; close: number;
  ticks?: number;          // quote updates inside the candle
  spread?: number;         // ask - bid at close, in price units
  complete?: boolean;      // false while the candle is still forming
}
export interface Tick { time: string; mid: number; bid?: number; ask?: number }
export interface ForecastPoint { time: string; median: number; lower90: number; upper90: number }
export interface Forecast { label: string; points: ForecastPoint[] }
export interface ChartEvent { time: string; title: string }
export interface Source { id: string; label: string; note?: string }

/** Implement this to connect any backend. Only `sources` and `getCandles` are required. */
export interface ChartDataAdapter {
  /** Exactly three V6 provider choices: currency-derived, Twelve Data and Dukascopy. */
  sources: Source[];
  /** Secondary route selector used only when source === 'currency_derived'. */
  routes?: Source[];
  getCandles(source: string, tf: Timeframe, signal: AbortSignal, route?: string): Promise<Candle[]>;
  /** Call onTick for each fresh quote. Return a function that stops it. */
  subscribeTicks?(source: string, onTick: (t: Tick) => void, onStatus: (s: string) => void, route?: string): () => void;
  getForecast?(source: string, tf: Timeframe, signal: AbortSignal): Promise<Forecast | null>;
  getEvents?(signal: AbortSignal): Promise<ChartEvent[]>;
}
