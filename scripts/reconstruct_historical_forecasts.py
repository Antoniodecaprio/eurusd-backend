#!/usr/bin/env python3
"""Offline, point-in-time EUR/USD H1 forecast reconstruction.

This script is deliberately not imported by FastAPI and is never called from
POST /backtest. It downloads price history in resumable chunks, saves it locally,
builds causal price/range features once, and then reconstructs each forecast
using only observations whose 72-hour targets had matured before that origin.

Scope: price + screened OHLC features only. Historical point-in-time DXY,
macro vintages, and archived live quote history are not available in the price
file; the output records this limitation instead of silently backfilling
today's macro data into earlier dates.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as live  # noqa: E402
from trade_risk import backtest_atr_forecasts, daily_atr_from_hourly, directional_lean_fields  # noqa: E402


DEFAULT_DATA = ROOT / "data" / "eurusd_h1_twelvedata.csv"
DEFAULT_OUTPUT = ROOT / "artifacts" / "historical_reconstruction"
HORIZON_HOURS = 72
PIP = 0.0001


def _utc_timestamp(value: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def download_twelvedata_history(path: Path, start: str, end: str,
                                api_key: str, chunk_days: int = 160) -> pd.DataFrame:
    """Download resumable UTC H1 chunks once; retain CSV locally between runs."""
    start_ts, end_ts = _utc_timestamp(start), _utc_timestamp(end)
    if end_ts <= start_ts:
        raise ValueError("--end must be later than --start")
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_ohlc(path, minimum_rows=1) if path.exists() else pd.DataFrame()
    pieces = [existing] if not existing.empty else []
    cursor = start_ts
    if not existing.empty and existing.index.min() <= start_ts and existing.index.max() >= start_ts:
        cursor = max(start_ts, existing.index.max() + pd.Timedelta(hours=1))
    session = requests.Session()
    while cursor < end_ts:
        chunk_end = min(cursor + pd.Timedelta(days=chunk_days), end_ts)
        params = {
            "symbol": "EUR/USD", "interval": "1h", "timezone": "UTC",
            "outputsize": "5000", "order": "ASC",
            "start_date": cursor.strftime("%Y-%m-%d %H:%M:%S"),
            "end_date": chunk_end.strftime("%Y-%m-%d %H:%M:%S"),
            "apikey": api_key,
        }
        response = session.get(
            "https://api.twelvedata.com/time_series", params=params, timeout=45
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") == "error" or not payload.get("values"):
            raise RuntimeError(
                f"Twelve Data returned no H1 values for {cursor}–{chunk_end}: "
                f"{payload.get('message', 'empty response')}"
            )
        chunk = pd.DataFrame(payload["values"])
        chunk = chunk.rename(columns={"datetime": "timestamp"})
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], utc=True, errors="coerce")
        for column in ("open", "high", "low", "close"):
            chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
        chunk = chunk.dropna(subset=["timestamp", "open", "high", "low", "close"])
        chunk = chunk.rename(columns={
            "open": "Open", "high": "High", "low": "Low", "close": "Close"
        }).set_index("timestamp")
        chunk = chunk[["Open", "High", "Low", "Close"]]
        chunk = chunk.loc[(chunk.index >= cursor) & (chunk.index <= chunk_end)]
        if not chunk.empty:
            pieces.append(chunk)
            combined = pd.concat(pieces).sort_index()
            combined = combined.loc[~combined.index.duplicated(keep="last")]
            combined.to_csv(path, index_label="timestamp")
            pieces = [combined]
            print(f"Saved through {combined.index.max().isoformat()} ({len(combined)} bars)")
        if chunk_end <= cursor:
            raise RuntimeError("History downloader did not advance its date cursor.")
        cursor = chunk_end + pd.Timedelta(hours=1)
        time.sleep(0.15)
    if not path.exists():
        raise RuntimeError("No price history was saved.")
    saved = load_ohlc(path)
    return saved.loc[(saved.index >= start_ts) & (saved.index <= end_ts)]


def load_ohlc(path: Path, minimum_rows: int = 2500) -> pd.DataFrame:
    frame = pd.read_csv(path)
    time_col = "timestamp" if "timestamp" in frame.columns else "datetime"
    if time_col not in frame.columns:
        raise ValueError("Input CSV must have a timestamp or datetime column.")
    frame[time_col] = pd.to_datetime(frame[time_col], utc=True, errors="coerce")
    frame = frame.set_index(time_col)
    required = ["Open", "High", "Low", "Close"]
    if any(column not in frame.columns for column in required):
        # Accept standard lowercase provider columns.
        mapping = {column.lower(): column for column in required}
        frame = frame.rename(columns=mapping)
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=required).sort_index()
    frame = frame.loc[~frame.index.duplicated(keep="last")]
    valid = (
        (frame[required] > 0).all(axis=1)
        & (frame["High"] >= frame[["Open", "Low", "Close"]].max(axis=1))
        & (frame["Low"] <= frame[["Open", "High", "Close"]].min(axis=1))
    )
    frame = frame.loc[valid]
    if len(frame) < minimum_rows:
        raise ValueError(
            f"Only {len(frame)} valid H1 bars found. The reconstruction needs "
            "a multi-year history with enough matured training observations."
        )
    return frame[required]


def build_price_only_feature_frame(ohlc: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Mirror the live causal price feature set; deliberately omit non-PIT feeds."""
    frame = ohlc.copy()
    frame["Clean_Close"] = frame["Close"].ewm(span=10, adjust=False).mean()
    frame["ret_1h"] = frame["Clean_Close"].pct_change(1)
    frame["ret_24h"] = frame["Clean_Close"].pct_change(24)
    frame["sma_50"] = frame["Clean_Close"].rolling(window=50).mean()
    frame["dist_sma"] = (frame["Clean_Close"] - frame["sma_50"]) / frame["sma_50"]
    frame["trend_direction"] = np.where(
        frame["sma_50"].notna(),
        np.where(frame["Clean_Close"] > frame["sma_50"], 1.0, -1.0),
        np.nan,
    )
    frame["std_50"] = frame["Clean_Close"].rolling(window=50).std()
    frame["z_score"] = (frame["Clean_Close"] - frame["sma_50"]) / (frame["std_50"] + 1e-9)
    frame["rsi"] = live.calculate_wilder_rsi(frame["Close"], period=14)
    frame["rsi_extreme_low"] = (frame["rsi"] <= 5).astype(float).where(frame["rsi"].notna(), np.nan)
    frame["rsi_extreme_high"] = (frame["rsi"] >= 95).astype(float).where(frame["rsi"].notna(), np.nan)
    frame["atr"] = live.calculate_true_wilder_atr(frame, window=14)
    frame["adx"], frame["plus_di"], frame["minus_di"], frame["adx_rising"] = live.calculate_true_wilder_adx(frame)
    frame["atr_pct"] = frame["atr"] / frame["Close"].replace(0, np.nan)
    frame["di_spread"] = (frame["plus_di"] - frame["minus_di"]) / 100.0
    ema12 = frame["Close"].ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = frame["Close"].ewm(span=26, adjust=False, min_periods=26).mean()
    frame["macd_pct"] = (ema12 - ema26) / frame["Close"].replace(0, np.nan)
    frame["realized_vol_24"] = np.log(frame["Close"]).diff().rolling(24, min_periods=24).std()
    frame["range_size"] = frame["High"] - frame["Low"]
    frame["range_mean"] = frame["range_size"].rolling(window=24).mean()
    frame["range_spike"] = np.where(
        frame["range_mean"].notna(),
        (frame["range_size"] > frame["range_mean"] * 1.5).astype(float),
        np.nan,
    )
    frame["prev_high"] = frame["High"].shift(1)
    frame["prev_low"] = frame["Low"].shift(1)
    frame["bearish_sweep"] = np.where(
        frame["prev_high"].notna() & frame["range_spike"].notna(),
        np.where(
            (frame["High"] > frame["prev_high"])
            & (frame["Close"] < frame["prev_high"])
            & (frame["range_spike"] == 1), -1.0, 0.0
        ), np.nan,
    )
    frame["bullish_sweep"] = np.where(
        frame["prev_low"].notna() & frame["range_spike"].notna(),
        np.where(
            (frame["Low"] < frame["prev_low"])
            & (frame["Close"] > frame["prev_low"])
            & (frame["range_spike"] == 1), 1.0, 0.0
        ), np.nan,
    )
    frame["net_sweep"] = frame["bullish_sweep"] + frame["bearish_sweep"]
    frame = live._add_prior_swing_proximity_features(frame, window=5)
    frame = live.build_short_term_features(frame)

    features = (
        live.short_term_feature_columns(dxy_available=False, macro_features=[])
        + list(live.SCREENED_FEATURE_COLUMNS)
    )
    # Fixed feature list prevents data-dependent feature selection from looking
    # into later periods. Missingness flags are also defined consistently.
    features = [name for name in features if name in frame.columns]
    for name in features:
        frame[name] = pd.to_numeric(frame[name], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        missing_name = f"{name}__missing"
        frame[missing_name] = frame[name].isna().astype(float)
    features += [f"{name}__missing" for name in features]
    return frame, features


def add_historical_targets(frame: pd.DataFrame, horizon_hours: int = HORIZON_HOURS) -> pd.DataFrame:
    """Attach forward labels; these labels are never used before target_end_time."""
    data = frame.copy()
    # H1 provider timestamps label candle opens; its Close is known at open + 1h.
    data["target_end_time"] = (
        pd.Series(data.index, index=data.index).shift(-horizon_hours)
        + pd.Timedelta(hours=1)
    )
    future_close = data["Close"].shift(-horizon_hours)
    data["target"] = np.where(
        future_close.notna(), (future_close > data["Close"]).astype(float), np.nan
    )
    data["target_log_return"] = np.log(future_close / data["Close"])
    return data


def matured_training_rows(data: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Return only rows whose complete forward outcome ended before the origin."""
    return data.loc[data["target_end_time"] < origin].dropna(subset=["target"]).copy()


def chronological_split(records: list[dict], development_fraction: float = 0.70):
    """Split sorted forecast origins; future holdout rows never enter tuning."""
    ordered = sorted(records, key=lambda row: str(row["timestamp"]))
    split = int(len(ordered) * development_fraction)
    return ordered[:split], ordered[split:]


def point_in_time_records(frame: pd.DataFrame, features: list[str],
                          spread_pips: float, step_hours: int,
                          max_origins: int | None = None) -> list[dict]:
    """Reconstruct each origin; every training target must have matured earlier."""
    if not np.isfinite(spread_pips) or spread_pips <= 0:
        raise ValueError("Assumed spread must be a positive number of pips.")
    horizon = HORIZON_HOURS
    data = add_historical_targets(frame, horizon)
    earliest = max(1100, 350 + 5 * 100 + horizon + 72)
    candidates = data.index[earliest:len(data) - horizon]
    if step_hours < horizon:
        raise ValueError("Origin step must be at least 72 hours to avoid overlapping targets.")
    selected = candidates[::step_hours]
    if max_origins is not None:
        selected = selected[:max_origins]
    records: list[dict] = []
    for number, origin in enumerate(selected, start=1):
        # Features use the completed candle close, so the true decision origin
        # is the candle close timestamp, not the provider's candle-open label.
        decision_time = origin + pd.Timedelta(hours=1)
        train = matured_training_rows(data, decision_time)
        # The date filter above is the key point-in-time guard: even though
        # features/targets were vectorized once, no immature outcome enters fit.
        if len(train) < 900 or train["target"].nunique() < 2:
            continue
        x_live = data.loc[[origin], features].copy()
        if not np.isfinite(x_live.to_numpy(dtype=float)).any():
            continue
        folds = live.purged_walk_forward_folds(
            train, n_folds=5, min_train=350, min_test=100
        )
        if len(folds) != 5:
            continue
        try:
            metrics, _cache_hit = live.run_probability_engine_cached(
                df_train=train, features=features, x_live=x_live,
                outer_folds=folds, forecast_days=3,
            )
            probability = float(metrics["probability_up"])
            paired = metrics.get("model_comparison", {}).get(
                "paired_block_bootstrap_brier_difference", {}
            )
            validation_pass = bool(
                metrics.get("brier_skill_score") is not None
                and metrics["brier_skill_score"] > 0
                and metrics.get("validation_sample_count", 0) >= 100
                and metrics.get("validation_folds_bss_mean") is not None
                and metrics["validation_folds_bss_mean"] > 0
                and metrics.get("model_comparison", {}).get("log_loss_improvement", 0) > 0
                and metrics.get("validation_complete", False)
                and metrics.get("validation_fold_count") == metrics.get("validation_expected_fold_count")
                and metrics.get("model_comparison", {}).get("architecture_consistent", False)
                and metrics.get("magnitude_skill_score", 0) > 0
                and metrics.get("signed_return_skill_score", 0) > 0
                and paired.get("low") is not None and paired["low"] > 0
            )
            lean = directional_lean_fields(probability, validation_pass)
            atr = daily_atr_from_hourly(data.loc[:origin, ["Open", "High", "Low", "Close"]],
                                        as_of=decision_time)["value"]
            mid = float(data.loc[origin, "Close"])
            half_spread = spread_pips * PIP / 2.0
            record = {
                "timestamp": decision_time.isoformat(),
                "prob_up": probability,
                "directional_lean": lean["directional_lean"],
                "lean_strength": lean["lean_strength"],
                "lean_confidence": lean["lean_confidence"],
                "lean_validation_status": lean["lean_validation_status"],
                "daily_atr_14": atr,
                "quote_bid": mid - half_spread,
                "quote_ask": mid + half_spread,
                "probability_validation_pass": validation_pass,
                "validation_brier_score": metrics.get("validation_brier_score"),
                "validation_sample_count": metrics.get("validation_sample_count"),
                "origin_price": mid,
                "historical_quote_type": "synthetic_from_mid_with_user_assumed_constant_spread",
            }
            records.append(record)
        except Exception as exc:
            print(f"Skipped {origin.isoformat()}: {type(exc).__name__}: {exc}")
        if number % 10 == 0:
            print(f"Reconstructed {number}/{len(selected)} candidate origins; valid={len(records)}")
    return records


def tune_on_development(records: list[dict], prices: pd.DataFrame,
                        commission: float | None, buy_swap_per_24h: float | None,
                        sell_swap_per_24h: float | None) -> tuple[float, float, dict]:
    development, holdout = chronological_split(records, 0.70)
    if len(development) < 30 or len(holdout) < 10:
        raise RuntimeError(
            f"Need at least 30 development and 10 later holdout origins; "
            f"got {len(development)} and {len(holdout)}."
        )
    grid = [(stop, target) for stop in (0.75, 1.0, 1.25, 1.5)
            for target in (1.0, 1.5, 2.0, 2.5) if target > stop]
    best: tuple[float, float, float] | None = None
    development_scores = []
    for stop, target in grid:
        result = backtest_atr_forecasts(
            development, prices, stop_atr=stop, target_atr=target,
            commission_round_turn_pips=commission,
            buy_swap_pips_per_24h=buy_swap_per_24h, sell_swap_pips_per_24h=sell_swap_per_24h,
        )
        model_metrics = result["metrics_model_lean"]["all"]
        buy_metrics = result["metrics_always_buy"]["all"]
        sell_metrics = result["metrics_always_sell"]["all"]
        score_basis = "net_pips" if model_metrics["expectancy_net_pips"] is not None else "gross_pips"
        model_score = model_metrics["expectancy_net_pips"] if score_basis == "net_pips" else model_metrics["expectancy_gross_pips"]
        buy_score = buy_metrics["expectancy_net_pips"] if score_basis == "net_pips" else buy_metrics["expectancy_gross_pips"]
        sell_score = sell_metrics["expectancy_net_pips"] if score_basis == "net_pips" else sell_metrics["expectancy_gross_pips"]
        best_baseline = max(value for value in (buy_score, sell_score) if value is not None) if buy_score is not None or sell_score is not None else None
        relative_edge = float(model_score - best_baseline) if model_score is not None and best_baseline is not None else None
        development_scores.append({
            "stop_atr": stop, "target_atr": target,
            "model_expectancy_pips_per_trade": model_score,
            "best_baseline_expectancy_pips_per_trade": best_baseline,
            "model_minus_best_baseline_pips_per_trade": relative_edge,
            "score_basis": score_basis,
            "trades": model_metrics["trade_count"],
        })
        if relative_edge is not None and model_metrics["trade_count"] >= 20:
            if best is None or relative_edge > best[2]:
                best = (stop, target, float(relative_edge))
    if best is None:
        raise RuntimeError("No ATR multiplier pair had 20 development model trades.")
    return best[0], best[1], {
        "development_origin_count": len(development),
        "holdout_origin_count": len(holdout),
        "development_fraction": 0.70,
        "selected_stop_atr": best[0], "selected_target_atr": best[1],
        "selection_objective": "maximize_model_expectancy_minus_best_of_always_buy_or_always_sell_on_development_period",
        "selection_score_pips_per_trade": best[2], "grid_scores": development_scores,
        "holdout_rule": "The later chronological 30% is not used in multiplier selection.",
    }


def main_cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--download", action="store_true",
                        help="Download price history once using TWELVE_DATA_KEY; chunks are saved and resumable.")
    parser.add_argument("--refresh", action="store_true",
                        help="Replace local downloaded history with a fresh download.")
    parser.add_argument("--start", default="2018-01-01 00:00:00")
    parser.add_argument("--end", default=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S"))
    parser.add_argument("--spread-pips", type=float, default=1.5,
                        help="Explicit constant spread assumption for historical mid-price quotes.")
    parser.add_argument("--step-hours", type=int, default=72)
    parser.add_argument("--max-origins", type=int, default=None,
                        help="Optional development cap; omit for full history.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--commission-round-turn-pips", type=float, default=None)
    parser.add_argument("--buy-swap-pips-per-24h", type=float, default=None,
                        help="Signed BUY swap cost/credit in pips per 24 hours; prorated by holding time.")
    parser.add_argument("--sell-swap-pips-per-24h", type=float, default=None,
                        help="Signed SELL swap cost/credit in pips per 24 hours; prorated by holding time.")
    args = parser.parse_args()

    if args.download:
        if args.refresh and args.data.exists():
            args.data.unlink()
        key = os.getenv("TWELVE_DATA_KEY")
        if not key:
            raise RuntimeError("Set TWELVE_DATA_KEY before using --download.")
        prices = download_twelvedata_history(args.data, args.start, args.end, key)
    else:
        if not args.data.exists():
            raise FileNotFoundError(
                f"Price cache not found: {args.data}. Run with --download first."
            )
        prices = load_ohlc(args.data)

    frame, features = build_price_only_feature_frame(prices)
    records = point_in_time_records(
        frame, features, args.spread_pips, args.step_hours, args.max_origins
    )
    if len(records) < 40:
        raise RuntimeError(
            f"Only {len(records)} forecasts reconstructed. Need more historical H1 data "
            "or remove --max-origins to obtain a multi-year sample."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output / "reconstructed_forecasts.csv", index=False)

    costs = (
        args.commission_round_turn_pips,
        args.buy_swap_pips_per_24h,
        args.sell_swap_pips_per_24h,
    )
    costs_complete = all(value is not None for value in costs)
    stop, target, tuning = tune_on_development(
        records, prices,
        args.commission_round_turn_pips if costs_complete else None,
        args.buy_swap_pips_per_24h if costs_complete else None,
        args.sell_swap_pips_per_24h if costs_complete else None,
    )
    _development_records, holdout_records = chronological_split(records, 0.70)
    holdout = backtest_atr_forecasts(
        holdout_records, prices, stop_atr=stop, target_atr=target,
        commission_round_turn_pips=args.commission_round_turn_pips if costs_complete else None,
        buy_swap_pips_per_24h=args.buy_swap_pips_per_24h if costs_complete else None,
        sell_swap_pips_per_24h=args.sell_swap_pips_per_24h if costs_complete else None,
    )
    paired_ci = holdout.get("paired_edge_confidence_intervals", {})
    ci_vs_buy = paired_ci.get("model_minus_always_buy", {})
    ci_vs_sell = paired_ci.get("model_minus_always_sell", {})
    model_net_expectancy = holdout["metrics_model_lean"]["all"]["expectancy_net_pips"]
    acceptance_criteria = {
        "at_least_100_later_holdout_origins": len(holdout_records) >= 100,
        "net_costs_complete": bool(costs_complete),
        "model_net_expectancy_positive": (
            model_net_expectancy is not None and model_net_expectancy > 0.0
        ),
        "model_edge_95ci_lower_above_zero_vs_always_buy": (
            ci_vs_buy.get("lower") is not None and ci_vs_buy["lower"] > 0.0
        ),
        "model_edge_95ci_lower_above_zero_vs_always_sell": (
            ci_vs_sell.get("lower") is not None and ci_vs_sell["lower"] > 0.0
        ),
        "all_three_strategies_share_complete_paired_timestamps": (
            paired_ci.get("same_complete_timestamps") is True
            and paired_ci.get("paired_timestamp_count") == holdout.get("origin_count")
        ),
    }
    holdout_acceptance = {
        "passed": all(acceptance_criteria.values()),
        "criteria": acceptance_criteria,
        "rule": (
            "Pass only with >=100 later holdout origins, complete net costs, "
            "positive model net expectancy, and paired moving-block-bootstrap "
            "95% CI lower bounds >0 for model edge over both always-BUY and "
            "always-SELL on identical complete timestamps."
        ),
        "confidence_interval_method": (
            "Paired moving-block bootstrap of per-origin net-pip differences; "
            "block length 5 non-overlapping 72h origins; 10,000 resamples; "
            "deterministic seeds 42 and 43."
        ),
    }

    result = {
        "status": "completed",
        "holdout_acceptance": holdout_acceptance,
        "price_file": str(args.data),
        "price_rows": len(prices),
        "price_start_utc": prices.index.min().isoformat(),
        "price_end_utc": prices.index.max().isoformat(),
        "forecast_count": len(records),
        "forecast_reconstruction_scope": "production probability engine with causal price/technical/range features; DXY, point-in-time macro vintages, and historical quote feeds excluded",
        "point_in_time_guard": "At each origin, training rows are filtered to target_end_time < origin; purged expanding folds are rebuilt using only those matured rows.",
        "assumed_spread_pips": args.spread_pips,
        "commission_and_swap_inputs": {
            "commission_round_turn_pips": args.commission_round_turn_pips,
            "buy_swap_pips_per_24h": args.buy_swap_pips_per_24h,
            "sell_swap_pips_per_24h": args.sell_swap_pips_per_24h,
            "net_costs_complete": costs_complete,
        },
        "multiplier_selection": tuning,
        "untouched_later_holdout": holdout,
        "holdout_sample_warning": (
            "Fewer than 100 holdout origins; the pre-registered pass rule cannot be met."
            if len(holdout_records) < 100 else None
        ),
    }
    (args.output / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({
        "status": result["status"], "forecast_count": len(records),
        "holdout_count": len(holdout_records), "selected_stop_atr": stop,
        "selected_target_atr": target,
        "holdout_model_expectancy_net": holdout["metrics_model_lean"]["all"]["expectancy_net_pips"],
        "holdout_model_expectancy_gross": holdout["metrics_model_lean"]["all"]["expectancy_gross_pips"],
        "holdout_acceptance_passed": holdout_acceptance["passed"],
        "holdout_acceptance_criteria": holdout_acceptance["criteria"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main_cli()
