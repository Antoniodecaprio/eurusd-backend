"""Conditional short-horizon price fan from regime-matched historical H1 paths.

The terminal distribution is supplied by the separately evaluated quantile model.
Historical blocks provide only the within-horizon path shape. A linear bridge
reconciles each simulated terminal return to the quantile model's terminal
distribution. This is a candidate path construction, not a calibrated interval.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILE_LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)
QUANTILE_KEYS = ("0.05", "0.25", "0.5", "0.75", "0.95")


def _finite_returns(values):
    series = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan)
    return series.dropna().to_numpy(dtype=float)


def build_conditional_fan_path(
    close,
    current_price,
    terminal_quantiles,
    expected_signed_return,
    horizon_bars=72,
    simulations=1000,
    block_length=6,
    seed=20261215,
):
    """Return a regime-matched block-bootstrap fan anchored to terminal quantiles."""
    if not isinstance(close, (pd.Series, pd.DataFrame)):
        raise TypeError("close must be a pandas Series or DataFrame")
    if isinstance(close, pd.DataFrame):
        if "Close" not in close:
            raise ValueError("close DataFrame must contain a Close column")
        close = close["Close"]
    prices = pd.to_numeric(close, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Hourly close prices require a UTC DatetimeIndex.")
    prices.index = pd.to_datetime(prices.index, utc=True, errors="coerce")
    prices = prices.loc[~prices.index.isna()]
    prices = prices[~prices.index.duplicated(keep="last")].sort_index()
    prices = prices[prices > 0].dropna()
    if len(prices) < max(160, horizon_bars + block_length + 24):
        raise ValueError("Insufficient completed hourly prices for conditional path simulation.")
    if not np.isfinite(float(current_price)) or float(current_price) <= 0:
        raise ValueError("current_price must be finite and positive.")
    if not isinstance(terminal_quantiles, dict):
        raise ValueError("Terminal quantiles are required to anchor the fan.")
    try:
        q_values = np.asarray([terminal_quantiles[key] for key in QUANTILE_KEYS], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("All five terminal quantiles are required.") from exc
    if not np.isfinite(q_values).all():
        raise ValueError("Terminal quantiles must be finite.")
    q_values = np.sort(q_values)
    if horizon_bars < 1 or simulations < 100 or block_length < 1:
        raise ValueError("Invalid simulation horizon, count, or block length.")
    if len(prices) <= horizon_bars + block_length:
        raise ValueError("Historical path length is shorter than the requested horizon.")

    log_returns = np.log(prices).diff()
    # Never treat a multi-hour data gap as a single hourly return. Keeping the
    # original hourly index also prevents blocks from bridging missing candles.
    hourly_steps = prices.index.to_series().diff()
    log_returns = log_returns.where(hourly_steps.eq(pd.Timedelta(hours=1)))
    return_series = pd.Series(log_returns.to_numpy(dtype=float), index=prices.index)
    returns = return_series.to_numpy(dtype=float)
    finite_returns = returns[np.isfinite(returns)]
    if len(finite_returns) < horizon_bars + block_length:
        raise ValueError("Insufficient consecutive finite hourly returns for block bootstrap.")

    # Match candidate blocks to the latest completed 24-bar volatility state.
    rolling_vol = return_series.rolling(24, min_periods=24).std()
    current_vol = float(rolling_vol.iloc[-1]) if pd.notna(rolling_vol.iloc[-1]) else float("nan")
    if not np.isfinite(current_vol) or current_vol <= 0:
        raise ValueError("Latest 24-hour volatility estimate is unavailable.")
    vol_values = rolling_vol.to_numpy(dtype=float)
    candidate_starts = []
    last_start = len(return_series) - block_length
    for start in range(max(24, len(return_series) - 1000), last_start + 1):
        value = vol_values[start]
        block = returns[start:start + block_length]
        if (np.isfinite(value) and value > 0 and len(block) == block_length
                and np.isfinite(block).all()):
            candidate_starts.append((start, abs(np.log(value / current_vol))))
    if not candidate_starts:
        raise ValueError("No historical blocks have valid volatility context.")
    candidate_starts.sort(key=lambda item: item[1])
    # Use the nearest 40% of eligible volatility states, with a minimum pool.
    keep = max(24, int(np.ceil(len(candidate_starts) * 0.40)))
    eligible = np.asarray([item[0] for item in candidate_starts[:keep]], dtype=int)

    rng = np.random.default_rng(int(seed) % (2**32))
    n_blocks = int(np.ceil(horizon_bars / block_length))
    offsets = np.arange(block_length, dtype=int)
    chosen = rng.choice(eligible, size=(simulations, n_blocks), replace=True)
    indices = (chosen[:, :, None] + offsets[None, None, :]).reshape(
        simulations, n_blocks * block_length
    )[:, :horizon_bars]
    sampled = returns[indices]
    # Remove historical unconditional drift; the live sign/magnitude engine
    # supplies the conditional drift forecast for the selected horizon.
    historical_mean = float(np.mean(finite_returns[-min(500, len(finite_returns)):]))
    residual_paths = sampled - historical_mean
    drift = float(expected_signed_return)
    if not np.isfinite(drift):
        raise ValueError("Expected signed return must be finite.")
    simulated_increments = residual_paths + drift / float(horizon_bars)
    raw_paths = np.cumsum(simulated_increments, axis=1)
    raw_terminal = raw_paths[:, -1]

    # Quantile-map terminal outcomes to the conditional return distribution.
    order = np.argsort(raw_terminal, kind="mergesort")
    ranks = np.empty(simulations, dtype=float)
    ranks[order] = (np.arange(simulations, dtype=float) + 0.5) / simulations
    mapped_terminal = np.interp(
        ranks,
        np.asarray(QUANTILE_LEVELS, dtype=float),
        q_values,
        left=q_values[0],
        right=q_values[-1],
    )
    bridge = (mapped_terminal - raw_terminal)[:, None] * (
        np.arange(1, horizon_bars + 1, dtype=float)[None, :] / float(horizon_bars)
    )
    reconciled_paths = raw_paths + bridge
    price_paths = float(current_price) * np.exp(reconciled_paths)
    if not np.isfinite(price_paths).all():
        raise ValueError("Conditional fan simulation produced non-finite prices.")

    quantile_paths = np.quantile(
        price_paths, np.asarray(QUANTILE_LEVELS, dtype=float), axis=0
    )
    path = []
    for hour in range(horizon_bars):
        path.append({
            "bars_ahead": int(hour + 1),
            "q05": float(quantile_paths[0, hour]),
            "q25": float(quantile_paths[1, hour]),
            "q50": float(quantile_paths[2, hour]),
            "q75": float(quantile_paths[3, hour]),
            "q95": float(quantile_paths[4, hour]),
        })
    return {
        "status": "candidate_not_independently_calibrated",
        "method": "volatility_matched_moving_block_bootstrap_with_terminal_quantile_bridge",
        "horizon_bars": int(horizon_bars),
        "simulation_count": int(simulations),
        "block_length_bars": int(block_length),
        "volatility_matching": {
            "reference_window_bars": 24,
            "latest_realized_volatility_per_bar": current_vol,
            "eligible_block_count": int(len(eligible)),
            "selection": "nearest_40_percent_of_historical_24h_volatility_states",
        },
        "terminal_anchor": {
            key: float(value) for key, value in zip(QUANTILE_KEYS, q_values)
        },
        "path": path,
        "limitations": [
            "Historical blocks approximate within-horizon path dependence.",
            "A linear bridge reconciles simulated endpoints to the terminal quantile model.",
            "Fan calibration depends on independent terminal quantile validation.",
            "The path is a price distribution, not a trade-entry or execution forecast.",
        ],
    }
