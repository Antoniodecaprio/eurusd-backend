import numpy as np
import pandas as pd
from short_term_features import (
    FEATURE_COLUMNS, SCREENED_FEATURE_COLUMNS, RESEARCH_FEATURE_COLUMNS,
    ALL_CANDIDATE_FEATURE_COLUMNS, build_short_term_features,
)

def _ohlc(n=240):
    index = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(17)
    close = 1.08 * np.exp(np.cumsum(rng.normal(0, 0.0005, n)))
    open_ = np.r_[close[0], close[:-1]]
    spread = rng.uniform(0.0001, 0.0008, n)
    return pd.DataFrame({"Open":open_, "High":np.maximum(open_, close)+spread,
                         "Low":np.minimum(open_, close)-spread, "Close":close}, index=index)

def test_features_are_finite_after_warmup_and_keep_warmup_missing():
    out = build_short_term_features(_ohlc())
    assert set(FEATURE_COLUMNS).issubset(out.columns)
    assert out.loc[out.index[80]:, FEATURE_COLUMNS].notna().all().all()
    assert out["log_ret_72h"].iloc[:72].isna().all()
    assert out["reg_r2_72"].iloc[:71].isna().all()
    assert np.isfinite(out.loc[out.index[80]:, FEATURE_COLUMNS].to_numpy()).all()

def test_features_are_causal_future_changes_do_not_change_past_rows():
    frame = _ohlc()
    original = build_short_term_features(frame)
    changed = frame.copy()
    changed.loc[changed.index[180]:, ["Open","High","Low","Close"]] *= 1.03
    revised = build_short_term_features(changed)
    np.testing.assert_allclose(original.loc[:frame.index[179], FEATURE_COLUMNS].to_numpy(),
                               revised.loc[:frame.index[179], FEATURE_COLUMNS].to_numpy(),
                               equal_nan=True)

def test_candle_shape_features_respect_bounds():
    out = build_short_term_features(_ohlc())
    for name in ("candle_close_location","candle_body_fraction"):
        assert ((out[name].dropna() >= 0) & (out[name].dropna() <= 1)).all()
    assert ((out["candle_wick_imbalance"].dropna() >= -1) &
            (out["candle_wick_imbalance"].dropna() <= 1)).all()


def test_screened_ohlc_and_remaining_afml_candidates_are_causal():
    frame = _ohlc(420)
    original = build_short_term_features(frame)
    assert set(ALL_CANDIDATE_FEATURE_COLUMNS).issubset(original.columns)
    assert set(SCREENED_FEATURE_COLUMNS).isdisjoint(RESEARCH_FEATURE_COLUMNS)
    assert not set(RESEARCH_FEATURE_COLUMNS).intersection(FEATURE_COLUMNS)
    assert original.loc[original.index[240]:, SCREENED_FEATURE_COLUMNS].notna().all().all()
    assert original.loc[original.index[240]:, RESEARCH_FEATURE_COLUMNS].notna().all().all()

    changed = frame.copy()
    changed.loc[changed.index[300]:, ["Open", "High", "Low", "Close"]] *= 1.02
    revised = build_short_term_features(changed)
    causal_columns = SCREENED_FEATURE_COLUMNS + RESEARCH_FEATURE_COLUMNS
    np.testing.assert_allclose(
        original.loc[:frame.index[299], causal_columns].to_numpy(),
        revised.loc[:frame.index[299], causal_columns].to_numpy(),
        equal_nan=True,
    )


def test_h1_return_features_do_not_bridge_missing_hourly_candles():
    frame = _ohlc(420)
    gap_time = frame.index[200]
    frame = frame.drop(gap_time)
    out = build_short_term_features(frame)
    next_time = frame.index[200]
    assert out.loc[frame.index[200:203], "log_ret_3h"].isna().all()
    assert pd.notna(out.loc[frame.index[203], "log_ret_3h"])
