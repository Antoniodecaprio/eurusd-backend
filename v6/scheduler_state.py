"""Thread-safe in-process scheduler state shared by V6 diagnostics."""
from __future__ import annotations

from copy import deepcopy
from threading import RLock
from typing import Any

_LOCK = RLock()
_STATES: dict[str, dict[str, Any]] = {}


def init(name: str, **defaults: Any) -> dict[str, Any]:
    with _LOCK:
        state = _STATES.setdefault(name, {})
        for key, value in defaults.items():
            state.setdefault(key, deepcopy(value))
        return deepcopy(state)


def update(name: str, **updates: Any) -> dict[str, Any]:
    with _LOCK:
        state = _STATES.setdefault(name, {})
        state.update(deepcopy(updates))
        return deepcopy(state)


def snapshot(name: str) -> dict[str, Any]:
    with _LOCK:
        return deepcopy(_STATES.get(name, {}))


def all_snapshots() -> dict[str, dict[str, Any]]:
    with _LOCK:
        return deepcopy(_STATES)
