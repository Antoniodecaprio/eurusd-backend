"""Concurrent, failure-isolated orchestration for independent model execution."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from time import perf_counter
from typing import Callable, Mapping
from .contracts import ForecastContext, ModelForecast, ModelRun
from .registry import get_model_spec

ModelRunner = Callable[[ForecastContext], ModelForecast]


def _execute_one(model_id: str, runner: ModelRunner, context: ForecastContext) -> ModelRun:
    spec = get_model_spec(model_id)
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
        return ModelRun(spec.model_id, "succeeded", started, completed,
                        (perf_counter()-clock)*1000, forecast=forecast)
    except Exception as exc:
        completed = datetime.now(timezone.utc)
        return ModelRun(spec.model_id, "failed", started, completed,
                        (perf_counter()-clock)*1000,
                        error_type=type(exc).__name__, error_message=str(exc)[:500])


def run_independent_models(context: ForecastContext, runners: Mapping[str, ModelRunner]) -> tuple[ModelRun, ...]:
    """Start every standalone model concurrently; capture failures independently.

    A slow model cannot delay the start of another model. Supplementary
    combination systems are rejected because they consume completed forecasts
    and matured evidence rather than participating in standalone execution.
    """
    model_ids = list(runners)
    for model_id in model_ids:
        if get_model_spec(model_id).role != "standalone":
            raise ValueError(f"{model_id} is supplementary and cannot use standalone executor")
    if not model_ids:
        return ()
    results: dict[str, ModelRun] = {}
    with ThreadPoolExecutor(max_workers=len(model_ids), thread_name_prefix="aire-model") as pool:
        futures = {
            pool.submit(_execute_one, model_id, runners[model_id], context): model_id
            for model_id in model_ids
        }
        for future in as_completed(futures):
            model_id = futures[future]
            results[model_id] = future.result()
    return tuple(results[model_id] for model_id in model_ids)
