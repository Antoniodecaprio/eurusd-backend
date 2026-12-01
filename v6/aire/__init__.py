"""AIRE architecture foundation; model implementations remain separate."""
from .contracts import AIRE_VERSION, ForecastContext, ModelForecast, ModelHealth, ModelRun, ModelSpec, ReflectionReport
from .registry import MODEL_SPECS, get_model_spec
from .orchestrator import run_independent_models
from .reflection import build_reflection_report

__all__ = ["AIRE_VERSION","ForecastContext","ModelForecast","ModelHealth","ModelRun","ModelSpec","ReflectionReport","MODEL_SPECS","get_model_spec","run_independent_models","build_reflection_report"]
from .store import AIREStore
from .service import run_daily_reflection

__all__ += ["AIREStore", "run_daily_reflection"]
