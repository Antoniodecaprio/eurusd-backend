from datetime import datetime, timedelta, timezone
import unittest
from threading import Event
from time import sleep
from v6.aire.contracts import ForecastContext, ModelForecast
from v6.aire.orchestrator import run_independent_models
from v6.aire.reflection import build_reflection_report
from v6.aire.registry import MODEL_SPECS, get_model_spec

class AIREFoundationTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.context = ForecastContext("cycle-test", self.now, "EUR/USD", "H1", 72, 1.08, "snapshot-test", {"ready": True})

    def test_registry_declares_five_independent_and_two_supplementary_systems(self):
        standalone = [s for s in MODEL_SPECS if s.role == "standalone"]
        supplementary = [s for s in MODEL_SPECS if s.role == "supplementary"]
        self.assertEqual({s.model_id for s in standalone}, {"ARIMA","MSM","TAR_SETAR","MACRO_FAIR_VALUE","CURRENCY_DERIVED"})
        self.assertEqual({s.model_id for s in supplementary}, {"BMA","AFC"})

    def test_arima_failure_does_not_block_other_models(self):
        def fail(_): raise RuntimeError("synthetic ARIMA failure")
        def msm(context):
            return ModelForecast("MSM","available",context.issued_at,context.horizon_hours,context.reference_price,median=1.081,probability_up=0.6)
        results = run_independent_models(self.context, {"ARIMA": fail, "MSM": msm})
        self.assertEqual([r.status for r in results], ["failed","succeeded"])
        self.assertEqual(results[0].error_type, "RuntimeError")
        self.assertIsNotNone(results[1].forecast)

    def test_slow_msm_does_not_delay_arima_start(self):
        arima_started = Event()
        def slow_msm(context):
            self.assertTrue(arima_started.wait(2), "ARIMA was blocked behind MSM")
            return ModelForecast("MSM","available",context.issued_at,context.horizon_hours,context.reference_price,median=1.081)
        def arima(context):
            arima_started.set()
            return ModelForecast("ARIMA","available",context.issued_at,context.horizon_hours,context.reference_price,median=1.082)
        results = run_independent_models(self.context, {"MSM": slow_msm, "ARIMA": arima})
        self.assertEqual([r.status for r in results], ["succeeded","succeeded"])

    def test_timed_out_msm_does_not_hold_arima_or_the_arena_cycle(self):
        def slow_msm(context):
            sleep(1.0)
            return ModelForecast("MSM","available",context.issued_at,context.horizon_hours,context.reference_price,median=1.081)
        def arima(context):
            return ModelForecast("ARIMA","available",context.issued_at,context.horizon_hours,context.reference_price,median=1.082)
        results = run_independent_models(self.context, {"MSM": slow_msm, "ARIMA": arima}, timeout_seconds=0.5)
        self.assertEqual([r.status for r in results], ["failed","succeeded"])
        self.assertEqual(results[0].error_type, "TimeoutError")
        self.assertIsNotNone(results[1].forecast)

    def test_supplementary_model_cannot_use_standalone_executor(self):
        with self.assertRaises(ValueError):
            run_independent_models(self.context, {"BMA": lambda _: None})

    def test_reflection_does_not_authorise_automatic_promotion(self):
        report = build_reflection_report([], window_start=self.now-timedelta(days=28), window_end=self.now)
        self.assertFalse(report.promotion_authorized)
        self.assertEqual(report.evidence_count, 0)
        self.assertTrue(report.limitations)

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(KeyError): get_model_spec("UNKNOWN")

if __name__ == "__main__":
    unittest.main()
