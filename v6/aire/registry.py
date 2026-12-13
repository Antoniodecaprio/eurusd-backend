"""Model catalogue and dependency boundaries."""
from .contracts import ModelSpec

MODEL_SPECS = (
    ModelSpec("ARIMA", "standalone", "Independent statistical time-series forecaster."),
    ModelSpec("MSM", "standalone", "Independent market-regime model and conditional forecaster."),
    ModelSpec("TAR_SETAR", "standalone", "Independent threshold autoregressive forecaster."),
    ModelSpec("MACRO_FAIR_VALUE", "standalone", "Independent macroeconomic valuation benchmark."),
    ModelSpec("CURRENCY_DERIVED", "standalone", "Independent cross-currency-derived EUR/USD benchmark."),
    ModelSpec("BMA", "supplementary", "Bayesian combination of eligible independent forecasts.", True),
    ModelSpec("AFC", "supplementary", "Adaptive combination using matured, time-decayed performance.", True),
)
_MODEL_INDEX = {spec.model_id: spec for spec in MODEL_SPECS}

def get_model_spec(model_id: str) -> ModelSpec:
    try:
        return _MODEL_INDEX[model_id.strip().upper()]
    except (KeyError, AttributeError) as exc:
        raise KeyError(f"Unknown Forecast Arena model: {model_id}") from exc

def standalone_model_ids() -> tuple[str, ...]:
    return tuple(s.model_id for s in MODEL_SPECS if s.role == "standalone")

def supplementary_model_ids() -> tuple[str, ...]:
    return tuple(s.model_id for s in MODEL_SPECS if s.role == "supplementary")
