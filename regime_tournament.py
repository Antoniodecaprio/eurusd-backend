"""Leakage-aware rolling-origin tournament for 72-hour volatility-regime forecasts.

Compares Markov-switching and Gaussian-HMM expected high-state occupancy with
EWMA volatility and an expanding historical event-rate baseline. Every model
is scored on the same 72-hour event and forecast origins.
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from accuracy_engine import hmm_regime_state, markov_regime_state, ewma_variance

LOG = logging.getLogger(__name__)
EPS = 1e-6


def _future_variance(log_returns: pd.Series, horizon: int) -> pd.Series:
    future_r2 = log_returns.pow(2).shift(-1)
    return future_r2.iloc[::-1].rolling(horizon, min_periods=horizon).sum().iloc[::-1]


def _expected_high_occupancy(result: dict, horizon: int, orientation: str) -> float | None:
    if result.get("status") != "available":
        return None
    transition = np.asarray(result.get("transition_matrix"), dtype=float)
    posterior = np.asarray(result.get("filtered_state_probabilities"), dtype=float)
    high_state = int(result.get("high_state_index", -1))
    if (transition.shape != (2, 2) or posterior.shape != (2,)
            or high_state not in (0, 1) or not np.isfinite(transition).all()
            or not np.isfinite(posterior).all() or np.any(transition < 0)
            or np.any(posterior < 0) or posterior.sum() <= 0):
        return None
    if orientation == "column":
        if not np.allclose(transition.sum(axis=0), 1.0, atol=1e-4):
            return None
        advance = lambda p: transition @ p
    elif orientation == "row":
        if not np.allclose(transition.sum(axis=1), 1.0, atol=1e-4):
            return None
        advance = lambda p: p @ transition
    else:
        raise ValueError("orientation must be row or column")
    p = posterior / posterior.sum()
    occupancy = []
    for _ in range(horizon):
        p = advance(p)
        if not np.isfinite(p).all() or p.sum() <= 0:
            return None
        p = p / p.sum()
        occupancy.append(float(p[high_state]))
    return float(np.mean(occupancy))


def _safe_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _probability_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    if len(y) == 0:
        return {"n": 0, "brier": None, "log_loss": None, "event_rate": None}
    brier = float(np.mean((p - y) ** 2))
    return {
        "n": int(len(y)),
        "brier": brier,
        "log_loss": _safe_log_loss(y, p),
        "event_rate": float(np.mean(y)),
        "mean_probability": float(np.mean(p)),
        "calibration_gap": float(np.mean(p) - np.mean(y)),
    }


def _calibrate_from_past(raw_score: float, history: list[tuple[float, int]]) -> float | None:
    """Fit only on previous forecasts whose 72h outcomes have already matured."""
    if len(history) < 30:
        return None
    x = np.asarray([v[0] for v in history], dtype=float).reshape(-1, 1)
    y = np.asarray([v[1] for v in history], dtype=int)
    if len(np.unique(y)) < 2 or not np.isfinite(x).all():
        return None
    try:
        model = LogisticRegression(C=0.5, solver="lbfgs", max_iter=300)
        model.fit(x, y)
        return float(np.clip(model.predict_proba([[raw_score]])[0, 1], EPS, 1.0 - EPS))
    except (ValueError, FloatingPointError):
        return None


def _paired_block_bootstrap_skill(
    y: np.ndarray, candidate: np.ndarray, baseline: np.ndarray,
    block_size: int = 5, n_boot: int = 1000, seed: int = 17,
) -> dict:
    """Block bootstrap of paired Brier-skill differences; origins are chronological."""
    y = np.asarray(y, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    n = len(y)
    if n < max(20, block_size * 2):
        return {"lower_95": None, "upper_95": None, "probability_positive_skill": None}
    cand_loss = (candidate - y) ** 2
    base_loss = (baseline - y) ** 2
    observed_base = float(np.mean(base_loss))
    if observed_base <= 0:
        return {"lower_95": None, "upper_95": None, "probability_positive_skill": None}
    skill_by_origin = (base_loss - cand_loss) / observed_base
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    samples = np.empty(n_boot, dtype=float)
    starts = np.arange(n)
    for b in range(n_boot):
        chosen = rng.choice(starts, size=n_blocks, replace=True)
        indices = np.concatenate([
            (np.arange(start, start + block_size) % n) for start in chosen
        ])[:n]
        samples[b] = float(np.mean(skill_by_origin[indices]))
    return {
        "lower_95": float(np.quantile(samples, 0.025)),
        "upper_95": float(np.quantile(samples, 0.975)),
        "probability_positive_skill": float(np.mean(samples > 0)),
        "observed_brier_skill": float(np.mean(skill_by_origin)),
    }


def _matured_forecast_records(records: list[dict], origin: int, horizon: int) -> list[dict]:
    """Return only forecast records whose full target horizon has matured."""
    return [record for record in records if int(record["position"]) + horizon <= origin]


def evaluate_regime_tournament(
    ohlc: pd.DataFrame,
    horizon: int = 72,
    step: int = 72,
    max_origins: int = 60,
    min_history: int = 24 * 60,
    lookback: int = 24 * 180,
    event_quantile: float = 0.70,
    hmm_iterations: int = 20,
) -> dict:
    """Run a chronological tournament with identical origins and matured labels.

    The event at origin t is whether sum(r[t+1:t+h+1]^2) exceeds the
    trailing event_quantile of historical h-hour realized variance known at t.
    Calibration uses only earlier forecast records whose outcomes matured.
    """
    if horizon < 1 or step < 1 or max_origins < 1:
        raise ValueError("horizon, step and max_origins must be positive")
    if not 0.5 < event_quantile < 0.99:
        raise ValueError("event_quantile must be between 0.5 and 0.99")
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(ohlc.columns):
        raise ValueError(f"OHLC input must contain {sorted(required)}")
    frame = ohlc.sort_index().copy()
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
    frame = frame[~frame.index.duplicated(keep="last")]
    close = pd.to_numeric(frame["Close"], errors="coerce").where(lambda x: x > 0)
    returns = np.log(close).diff().replace([np.inf, -np.inf], np.nan)
    realized_h = _future_variance(returns, horizon)
    trailing_rv = returns.pow(2).rolling(horizon, min_periods=horizon).sum()
    threshold = trailing_rv.rolling(24 * 180, min_periods=24 * 30).quantile(event_quantile)
    event = (realized_h > threshold).where(realized_h.notna() & threshold.notna())

    first = max(min_history, 24 * 30, 24 * 180)
    origins = list(range(first, max(first, len(frame) - horizon), step))
    if max_origins and len(origins) > max_origins:
        origins = origins[-max_origins:]
    records = []
    for origin in origins:
        # Outcomes ending at this bar close are already fully observed; later
        # horizons are not. Rebuild calibration histories only from matured
        # forecast records, never from labels that are still in flight.
        _matured_forecast_records(records, origin, horizon)
        histories = {
            name: [(float(r["raw"][name]), int(r["event"]))
                   for r in matured if r["raw"].get(name) is not None]
            for name in ("markov", "hmm", "ewma")
        }
        past_events = [int(r["event"]) for r in matured]
        if not pd.notna(event.iloc[origin]):
            continue
        y = int(event.iloc[origin])
        start = max(0, origin - lookback)
        hist_returns = returns.iloc[start:origin + 1].dropna()
        if len(hist_returns) < min_history:
            continue

        markov = markov_regime_state(hist_returns)
        hmm = hmm_regime_state(hist_returns, max_iter=hmm_iterations)
        markov_score = _expected_high_occupancy(markov, horizon, "column")
        hmm_score = _expected_high_occupancy(hmm, horizon, "row")

        try:
            ewma_var = ewma_variance(hist_returns.to_numpy(), lam=0.94) * horizon
            # Dimensionless volatility score; its calibration is learned only
            # from earlier, matured forecast/label pairs.
            ewma_score = float(np.log(max(ewma_var, EPS) /
                                      max(float(threshold.iloc[origin]), EPS)))
        except (ValueError, FloatingPointError):
            ewma_score = None

        raw = {"markov": markov_score, "hmm": hmm_score, "ewma": ewma_score}
        calibrated = {}
        for name, score in raw.items():
            p = _calibrate_from_past(score, histories[name]) if score is not None else None
            calibrated[name] = p
        climatology = (
            float(np.clip(np.mean(past_events), EPS, 1.0 - EPS))
            if len(past_events) >= 20 else None
        )
        records.append({
            "position": int(origin),
            "timestamp": frame.index[origin].isoformat(),
            "event": y,
            "raw": raw,
            "calibrated": calibrated,
            "climatology": climatology,
            "markov_status": markov.get("status"),
            "hmm_status": hmm.get("status"),
        })

    # Drop initial warm-up origins until each candidate has a genuinely
    # historical calibration fit; keep a common set for fair comparison.
    names = ("markov", "hmm", "ewma")
    common = [
        r for r in records
        if r["climatology"] is not None
        and all(r["calibrated"].get(name) is not None for name in names)
    ]
    if len(common) < 20:
        return {
            "status": "insufficient_evaluation_origins",
            "origins_attempted": len(origins),
            "origins_scored": len(common),
            "minimum_scored_origins": 20,
            "note": "Need more completed H1 history or a larger max_origins; no candidate is promoted.",
        }
    y = np.asarray([r["event"] for r in common], dtype=float)
    base = np.asarray([r["climatology"] for r in common], dtype=float)
    metrics = {"climatology": _probability_metrics(y, base)}
    for name in names:
        p = np.asarray([r["calibrated"][name] for r in common], dtype=float)
        result = _probability_metrics(y, p)
        result["brier_skill_vs_climatology"] = (
            float(1.0 - result["brier"] / metrics["climatology"]["brier"])
            if metrics["climatology"]["brier"] > 0 else None
        )
        result["paired_block_bootstrap_skill"] = _paired_block_bootstrap_skill(y, p, base)
        metrics[name] = result
    winner = min(
        (name for name in names),
        key=lambda name: metrics[name]["brier"]
    )
    promoted = (
        metrics[winner]["brier_skill_vs_climatology"] is not None
        and metrics[winner]["brier_skill_vs_climatology"] > 0
        and metrics[winner]["paired_block_bootstrap_skill"]["lower_95"] is not None
        and metrics[winner]["paired_block_bootstrap_skill"]["lower_95"] > 0
        and metrics[winner]["paired_block_bootstrap_skill"]["probability_positive_skill"] >= 0.95
    )
    return {
        "status": "completed",
        "horizon_hours": int(horizon),
        "event_definition": f"future_{horizon}h_realized_variance_above_trailing_{event_quantile:.0%}_quantile",
        "origins_attempted": len(origins),
        "origins_scored_common_sample": int(len(common)),
        "evaluation_start": common[0]["timestamp"],
        "evaluation_end": common[-1]["timestamp"],
        "metrics": metrics,
        "lowest_brier_candidate": winner,
        "promotion_passed": bool(promoted),
        "promotion_rule": "positive Brier skill and paired block-bootstrap 95% lower bound above zero with >=95% positive-skill bootstrap probability",
        "limitations": [
            "Regime parameters are re-estimated at each sampled origin; this is an offline research benchmark, not a live endpoint.",
            "Only common origins with matured historical calibration for all candidates are scored.",
            "The event is a relative high-volatility event, not EUR/USD direction.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Leakage-aware EUR/USD regime tournament")
    parser.add_argument("--input", required=True, help="H1 CSV with datetime,Open,High,Low,Close")
    parser.add_argument("--output", default="artifacts/regime_tournament.json")
    parser.add_argument("--max-origins", type=int, default=60)
    parser.add_argument("--hmm-iterations", type=int, default=20)
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    if "datetime" not in frame.columns:
        raise SystemExit("CSV must contain datetime,Open,High,Low,Close")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["datetime"]).set_index("datetime").sort_index()
    result = evaluate_regime_tournament(
        frame, max_origins=args.max_origins, hmm_iterations=args.hmm_iterations
    )
    print(json.dumps(result, indent=2, default=str))
    if result.get("status") != "completed":
        raise SystemExit("Tournament could not produce a valid common evaluation sample.")
    # Research output only. This does not promote a live model.
    import os
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=str)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
