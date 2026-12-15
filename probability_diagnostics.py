"""Block-aware reliability diagnostics for overlapping H1 forecast outcomes."""
from __future__ import annotations
import numpy as np


def _moving_block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    length = max(1, min(int(block_length), int(n)))
    starts = np.arange(max(1, n - length + 1))
    blocks = []
    while sum(len(x) for x in blocks) < n:
        start = int(rng.choice(starts))
        blocks.append(np.arange(start, min(start + length, n)))
    return np.concatenate(blocks)[:n]


def probability_reliability_diagnostics(y_true, probability_up, block_length=72,
                                        n_bootstrap=400, seed=20261215):
    """Report fixed probability bins and moving-block intervals.

    Bins describe P(up); confidence bins describe the probability assigned to
    the predicted direction. Bootstrap blocks preserve local dependence better
    than iid binomial intervals for overlapping multi-hour targets.
    """
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(probability_up, dtype=float).reshape(-1)
    if y.size != p.size:
        raise ValueError("Outcome and probability arrays must have equal length.")
    valid = np.isfinite(y) & np.isfinite(p) & np.isin(y, [0.0, 1.0])
    y, p = y[valid], np.clip(p[valid], 0.0, 1.0)
    if len(y) == 0:
        return {"status": "not_evaluable", "sample_count": 0, "probability_bins": [], "directional_confidence_bins": []}

    rng = np.random.default_rng(seed)
    edges = np.linspace(0.0, 1.0, 11)
    rows = []
    for i in range(len(edges) - 1):
        low, high = float(edges[i]), float(edges[i + 1])
        mask = (p >= low) & ((p < high) if i < 9 else (p <= high))
        count = int(mask.sum())
        if count == 0:
            continue
        observed = float(y[mask].mean())
        lower = upper = None
        if count >= 10 and len(y) >= max(20, block_length):
            draws = []
            for _ in range(int(n_bootstrap)):
                idx = _moving_block_indices(len(y), block_length, rng)
                selected = mask[idx]
                if int(selected.sum()) >= 5:
                    draws.append(float(y[idx][selected].mean()))
            if len(draws) >= max(30, int(n_bootstrap * 0.25)):
                lower, upper = [float(x) for x in np.quantile(draws, [0.025, 0.975])]
        rows.append({
            "lower_bound": low, "upper_bound": high, "sample_count": count,
            "mean_predicted_probability_up": float(p[mask].mean()),
            "observed_up_frequency": observed,
            "calibration_error": observed - float(p[mask].mean()),
            "block_bootstrap_95_low": lower, "block_bootstrap_95_high": upper,
            "interval_method": "moving_block_bootstrap" if lower is not None else "insufficient_bin_sample",
        })

    confidence = np.maximum(p, 1.0 - p)
    predicted_up = p >= 0.5
    correct = (predicted_up == (y == 1.0)).astype(float)
    confidence_edges = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0 + 1e-12)
    confidence_rows = []
    for low, high in zip(confidence_edges[:-1], confidence_edges[1:]):
        mask = (confidence >= low) & (confidence < high)
        if not mask.any():
            continue
        confidence_rows.append({
            "lower_confidence": float(low), "upper_confidence": float(min(high, 1.0)),
            "sample_count": int(mask.sum()),
            "mean_predicted_confidence": float(confidence[mask].mean()),
            "observed_directional_accuracy": float(correct[mask].mean()),
        })
    return {
        "status": "evaluated",
        "sample_count": int(len(y)),
        "outcome_definition": "EUR/USD close higher at the forecast horizon",
        "probability_bins": rows,
        "directional_confidence_bins": confidence_rows,
        "bootstrap": {"method": "moving_block", "block_length": int(block_length),
                      "replicates": int(n_bootstrap), "seed": int(seed)},
    }
