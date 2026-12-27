import unittest
from unittest.mock import patch

from fastapi import HTTPException

from v6.synthetic_api import (
    _assert_synthetic_research_access,
    _safe_capture_status,
)


class SyntheticApiSecurityTests(unittest.TestCase):
    def test_detailed_research_api_requires_configured_key(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(HTTPException) as raised:
                _assert_synthetic_research_access(None)
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(raised.exception.detail, "synthetic_research_access_not_configured")

    def test_detailed_research_api_rejects_missing_or_wrong_key(self):
        with patch.dict("os.environ", {"V6_SYNTHETIC_API_KEY": "test-secret"}):
            for supplied in (None, "wrong-secret"):
                with self.assertRaises(HTTPException) as raised:
                    _assert_synthetic_research_access(supplied)
                self.assertEqual(raised.exception.status_code, 401)

    def test_detailed_research_api_accepts_correct_key(self):
        with patch.dict("os.environ", {"V6_SYNTHETIC_API_KEY": "test-secret"}):
            _assert_synthetic_research_access("test-secret")


    def test_direct_route_is_accepted_as_separate_reference_candle_series(self):
        from v6.synthetic_api import _validated_route
        self.assertEqual(_validated_route("direct"), "DIRECT")

    def test_public_status_removes_bid_ask_mid_and_spread_values(self):
        state = {
            "last_tick_by_symbol": {
                "EURGBP": {
                    "event_timestamp": "2026-12-26T10:00:00Z",
                    "available_at": "2026-12-26T10:00:00.1Z",
                    "source": "BiQuote:ScoreCM.com",
                    "bid": 0.855,
                    "ask": 0.856,
                }
            },
            "last_route_diagnostics": {
                "GBP": {
                    "event_timestamp": "2026-12-26T10:00:00Z",
                    "available_at": "2026-12-26T10:00:00.1Z",
                    "bid": 1.085,
                    "ask": 1.086,
                    "mid": 1.0855,
                    "spread": 0.001,
                    "component_skew_ms": 100,
                    "source_signature": ["BiQuote:ScoreCM.com"],
                }
            },
        }
        safe = _safe_capture_status(state)
        self.assertNotIn("bid", safe["last_tick_by_symbol"]["EURGBP"])
        self.assertNotIn("ask", safe["last_tick_by_symbol"]["EURGBP"])
        self.assertNotIn("bid", safe["last_route_diagnostics"]["GBP"])
        self.assertNotIn("mid", safe["last_route_diagnostics"]["GBP"])
        self.assertEqual(
            safe["last_route_diagnostics"]["GBP"]["component_skew_ms"], 100
        )


if __name__ == "__main__":
    unittest.main()
