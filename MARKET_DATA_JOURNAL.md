# Durable market candle journal

This is separate from `forecast_journal`:
- `forecast_journal`: prediction snapshots (probability, signal, levels, regime).
- `market_candles`: provider-stamped completed OHLC candles used as historical market data.

## One-time Supabase setup

Run `supabase/migrations/20261202_market_candles.sql` in the Supabase SQL Editor.

Configure the backend's existing `SUPABASE_URL` and `SUPABASE_KEY` environment variables. The key must be a backend secret/service-role key because the table has RLS enabled and intentionally has no public/anon policies. Never expose this key in FlutterFlow or a client app.

## Current ingestion behavior

The short-term endpoint still validates the live Twelve Data EUR/USD feed (or the existing Yahoo EUR/USD fallback) before accepting a request. It then upserts those completed candles and loads the durable history, merging by UTC candle timestamp. DXY is handled separately and is stored only when Yahoo supplies it. The current provider freshness checks remain in force; stored history cannot make a stale live feed appear fresh.

The unique key is (symbol, interval, provider, candle_timestamp), so retries are idempotent and a provider can revise its own candle without creating duplicates. Twelve Data remains preferred over Yahoo for EUR/USD at the same timestamp. BiQuote is not written into this OHLC table: it remains an indicative live bid/ask snapshot, not historical candle truth or verified Headway execution data.

## Important current limitation

This first increment persists the full validated provider response on each request and reads up to 10,000 stored rows. It creates the durable history foundation, but it does not yet eliminate the provider history download or move model fitting out of the request path. The next increment should implement bounded incremental provider fetches, background ingestion/training, and a validated model artifact cache, with measured cold/warm/new-candle latency before switching serving behavior.
