"""Stacked intelligence substrate for V6.

The package provides traceable data memory and transparent focus allocation.
It is not a forecasting model and never changes model weights.
"""
from .data_fabric import build_data_snapshot
from .focus import build_focus_decision

__all__ = ["build_data_snapshot", "build_focus_decision"]
