"""Concurrent, time-boxed, failure-isolated model orchestration."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, wait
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


def run_independent_models(
    context: ForecastContext,
    runners: Mapping[str, ModelRunner],
    *,
    timeout_seconds: float = 180.0,
) -> tuple[ModelRun, ...]:
    """Start all standalone models together and time-box each arena cycle.

    A slow model cannot delay the start of another model or hold the whole
    Forecast Arena indefinitely. Late results from timed-out workers are
    ignored and cannot mutate the frozen cycle.
    """
    model_ids = list(runners)
    for model_id in model_ids:
        if get_model_spec(model_id).role != "standalone":
            raise ValueError(f"{model_id} is supplementary and cannot use standalone executor")
    if not model_ids:
        return ()
    timeout = max(0.05, float(timeout_seconds))
    results: dict[str, ModelRun] = {}
    pool = ThreadPoolExecutor(max_workers=len(model_ids), thread_name_prefix="aire-model")
    submitted = {name: datetime.now(timezone.utc) for name in model_ids}
    futures = {pool.submit(_execute_one, name, runners[name], context): name for name in model_ids}
    done, pending = wait(futures, timeout=timeout)
    for future in done:
        results[futures[future]] = future.result()
    for future in pending:
        model_id = futures[future]
        future.cancel()
        completed = datetime.now(timezone.utc)
        started = submitted[model_id]
        results[model_id] = ModelRun(
            model_id, "failed", started, completed,
            (completed-started).total_seconds()*1000,
            error_type="TimeoutError",
            error_message=f"model_execution_timeout_after_{timeout:g}_seconds",
        )
    pool.shutdown(wait=False, cancel_futures=True)
    return tuple(results[model_id] for model_id in model_ids)
