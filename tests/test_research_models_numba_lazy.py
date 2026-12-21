"""Memory-boundary and numerical-equivalence tests for the optional MSM JIT."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from v6 import research_models


def _msm_inputs():
    rng = np.random.default_rng(1847)
    returns = rng.normal(0.0, 0.00045, size=384).astype(np.float64)
    means = np.array([-0.00008, 0.00009], dtype=np.float64)
    variances = np.array([2.0e-7, 8.0e-7], dtype=np.float64)
    transition = np.array([[0.95, 0.05], [0.08, 0.92]], dtype=np.float64)
    initial = np.array([0.6, 0.4], dtype=np.float64)
    return returns, means, variances, transition, initial, 1.0e-12


def _assert_same_expectation(actual, expected):
    assert actual[0] == pytest.approx(expected[0], rel=1e-10, abs=1e-10)
    for actual_array, expected_array in zip(actual[1:], expected[1:]):
        np.testing.assert_allclose(actual_array, expected_array, rtol=1e-10, atol=1e-12)


def test_importing_research_models_does_not_import_numba():
    root = Path(__file__).resolve().parents[1]
    script = r"""
import builtins
import sys

original_import = builtins.__import__

def block_numba(name, *args, **kwargs):
    if name == "numba" or name.startswith("numba."):
        raise AssertionError("Numba must not be imported during API startup")
    return original_import(name, *args, **kwargs)

builtins.__import__ = block_numba
import v6.research_models
assert not any(name == "numba" or name.startswith("numba.") for name in sys.modules)
"""
    env = dict(os.environ)
    env["V6_ENABLE_MSM_NUMBA"] = "0"
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def test_default_msm_expectation_uses_numerically_identical_numpy_reference(monkeypatch):
    monkeypatch.setenv("V6_ENABLE_MSM_NUMBA", "0")
    research_models._MSM_NUMBA_LOAD_ATTEMPTED = False
    research_models._MSM_NUMBA_AVAILABLE = False
    research_models._msm_expectation_numba_kernel = None

    inputs = _msm_inputs()
    expected = research_models._msm_expectation_python(*inputs)
    actual = research_models._msm_expectation(*inputs)

    _assert_same_expectation(actual, expected)
    assert research_models._MSM_NUMBA_AVAILABLE is False
    assert research_models._msm_expectation_numba_kernel is None


def test_opt_in_numba_kernel_matches_numpy_reference(monkeypatch):
    pytest.importorskip("numba")
    monkeypatch.setenv("V6_ENABLE_MSM_NUMBA", "1")
    research_models._MSM_NUMBA_LOAD_ATTEMPTED = False
    research_models._MSM_NUMBA_AVAILABLE = False
    research_models._msm_expectation_numba_kernel = None

    inputs = _msm_inputs()
    expected = research_models._msm_expectation_python(*inputs)
    actual = research_models._msm_expectation(*inputs)

    _assert_same_expectation(actual, expected)
    assert research_models._MSM_NUMBA_AVAILABLE is True
    assert research_models._msm_expectation_numba_kernel is not None
