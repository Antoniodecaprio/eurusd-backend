# Offline EUR/USD historical forecast reconstruction

This is a research job, not an API route. It is intentionally separate from POST /backtest: a historical forecast origin rebuilds the training sample and runs the V4.4 probability engine, so hundreds of origins can take substantial CPU time. The web request remains a small replay of saved journal forecasts.

## 1. Download and cache hourly prices once

Set the Twelve Data key in your local shell (never commit it):

    export TWELVE_DATA_KEY="your-key"
    python scripts/reconstruct_historical_forecasts.py --download --start "2018-01-01 00:00:00" --end "2026-12-17 23:00:00"

The default cache is data/eurusd_h1_twelvedata.csv. Every completed chunk is written immediately. If the provider rate-limits or the process stops, run the same command again; the downloader resumes after the last saved H1 bar. A refresh must be explicit with --refresh. The provider may restrict available history by account plan; the script reports provider errors rather than silently shortening the requested period. A locally obtained multi-year H1 OHLC CSV can also be supplied with --data path/to/file.csv and the four columns timestamp, Open, High, Low, Close.

## 2. Run the reconstruction from the saved file

    python scripts/reconstruct_historical_forecasts.py --data data/eurusd_h1_twelvedata.csv --spread-pips 1.5

The origin step defaults to 72 hours, so forecast labels do not overlap. For each historical origin, a training row is eligible only when its full 72-hour target ended strictly before that origin. Purged five-fold chronological validation is rebuilt at every origin. The earliest 70% of forecast origins is the development period; ATR stop/target multipliers are selected there by the model's expectancy advantage over the better of always-BUY and always-SELL. The later 30% is untouched until the final evaluation.

The output is saved under artifacts/historical_reconstruction/:
- reconstructed_forecasts.csv: one row per reconstructed origin.
- evaluation.json: multiplier selection, assumptions, matched baselines, strength groups, and untouched later holdout results.

## 3. Costs and research limits

--spread-pips creates indicative historical Bid/Ask from the H1 mid close. It is an explicit constant-spread approximation, not an archived broker quote. Bid/Ask entry and exit prices already account for spread; the simulator does not subtract spread again.

Net results are calculated only when all three inputs are supplied: --commission-round-turn-pips, --buy-swap-pips-per-24h, and --sell-swap-pips-per-24h. Swap values are signed costs/credits in pips per 24 hours and are prorated by each trade's actual holding time. This is an approximation: it does not model the broker's exact rollover clock, weekend rollovers, or triple-swap day. Omit any input and results remain gross-only; net P&L is deliberately reported as unavailable rather than assumed to be zero. Use values converted from the account's applicable contract specification and position sizing, not generic broker marketing figures.

This first reconstruction uses the production probability engine with causal price/technical/range features. It deliberately excludes historical DXY data, point-in-time FRED/macro vintages, and historical broker Bid/Ask quotes because those aligned archives are not part of the cached price file. Do not describe these results as a full historical replay of every live production input. It is a research comparison, not proof of profitability or an automated-trading instruction.
