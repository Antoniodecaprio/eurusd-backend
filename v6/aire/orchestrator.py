"""Failure-isolated orchestration for independent model execution."""
from __future__ import annotations
from datetime import datetime, timezone
from time import perf_counter
from typing import Callable, Mapping
from .contracts import ForecastContext, ModelForecast, ModelRun
from .registry import get_model_spec

ModelRunner = Callable[[ForecastContext], ModelForecast]

def run_independent_models(context: ForecastContext, runners: Mapping[str, ModelRunner]) -> tuple[ModelRun, ...]:
    """Run standalone models independently; capture one model's failure and continue."""
    results: list[ModelRun] = []
    for model_id, runner in runners.items():
        spec = get_model_spec(model_id)
        if spec.role != "standalone":
            raise ValueError(f"{model_id} is supplementary and cannot use standalone executor")
        started = datetime.now(timezone.utc)
        clock = perf_counter()
        try:
            forecast = runner(context)
            if forecast.model_id != spec.model_id:
                raise ValueError("runner returned a forecast with a mismatched model_id")
            if forecast.horizon_hours != context.horizon_hours:
                raise ValueError("runner returned a forecast with a mismatched horizon")
            if forecast.issued_at.tzinfo is None:
                raise ValueError("forecast issued_at must be timezone-aware")
            completed = datetime.now(timezone.utc)
            results.append(ModelRun(spec.model_id, "succeeded", started, completed, (perf_counter()-clock)*1000, forecast=forecast))
        except Exception as exc:
            completed = datetime.now(timezone.utc)
            results.append(ModelRun(spec.model_id, "failed", started, completed, (perf_counter()-clock)*1000, error_type=type(exc).__name__, error_message=str(exc)[:500]))
    return tuple(results)
