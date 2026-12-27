import unittest

from v6.synthetic_quality import certify_candle


class SyntheticQualityTests(unittest.TestCase):
    def candle(self):
        return {
            "time": "2026-12-21T10:00:00Z",
            "observation_count": 15,
            "unique_event_seconds": 15,
            "first_quote_event_at": "2026-12-21T10:00:30Z",
            "last_quote_event_at": "2026-12-21T10:14:30Z",
            "max_inter_observation_gap_seconds": 60,
            "max_component_age_ms": 1500,
            "max_component_skew_ms": 500,
            "max_component_receipt_skew_ms": 500,
            "spread_high": 0.00030,
            "spread_close": 0.00020,
            "availability_timestamps_verified": True,
            "source_mix_changed": False,
            "source_signatures": ["BiQuote:ScoreCM.com+BiQuote:ScoreCM.com"],
        }

    def test_fully_covered_receipt_verified_candle_is_model_eligible(self):
        result = certify_candle(self.candle(), "M15")
        self.assertTrue(result["complete"], result["quality_reasons"])
        self.assertTrue(result["model_eligible"], result["quality_reasons"])
        self.assertEqual(result["quality_status"], "coverage_certified")
        self.assertEqual(result["source_independence_status"], "not_verified_by_route_diversity")


    def test_zero_component_age_and_skew_are_valid_not_missing(self):
        candle = self.candle()
        candle["max_component_age_ms"] = 0
        candle["max_component_skew_ms"] = 0
        result = certify_candle(candle, "M15")
        self.assertTrue(result["model_eligible"])
        self.assertEqual(result["coverage"]["max_component_age_ms"], 0)
        self.assertEqual(result["coverage"]["max_component_skew_ms"], 0)


    def test_component_receipt_skew_over_policy_rejects_candle(self):
        candle = self.candle()
        candle["max_component_receipt_skew_ms"] = 1500
        result = certify_candle(candle, "M15")
        self.assertFalse(result["model_eligible"])
        self.assertIn(
            "component_receipt_timestamp_skew_exceeds_limit",
            result["quality_reasons"],
        )

    def test_missing_component_receipt_skew_is_not_certifiable(self):
        candle = self.candle()
        candle.pop("max_component_receipt_skew_ms")
        result = certify_candle(candle, "M15")
        self.assertFalse(result["model_eligible"])
        self.assertIn(
            "component_receipt_timestamp_skew_missing",
            result["quality_reasons"],
        )


    def test_synthetic_spread_above_policy_rejects_candle(self):
        candle = self.candle()
        candle["spread_high"] = 0.00080
        result = certify_candle(candle, "M15")
        self.assertFalse(result["model_eligible"])
        self.assertIn(
            "synthetic_bid_ask_spread_exceeds_policy",
            result["quality_reasons"],
        )
        self.assertAlmostEqual(
            result["coverage"]["maximum_observed_spread_pips"], 8.0
        )

    def test_missing_spread_is_not_silently_model_eligible(self):
        candle = self.candle()
        candle.pop("spread_high")
        candle.pop("spread_close")
        result = certify_candle(candle, "M15")
        self.assertFalse(result["model_eligible"])
        self.assertIn(
            "synthetic_bid_ask_spread_missing_or_invalid",
            result["quality_reasons"],
        )

    def test_unverified_history_is_never_model_eligible(self):
        candle = self.candle()
        candle["availability_timestamps_verified"] = False
        result = certify_candle(candle, "M15")
        self.assertFalse(result["model_eligible"])
        self.assertIn("component_receipt_timestamps_unverified", result["quality_reasons"])
        self.assertNotIn(
            "component_receipt_timestamp_skew_exceeds_limit",
            result["quality_reasons"],
        )

    def test_sparse_or_gappy_candle_is_rejected(self):
        candle = self.candle()
        candle["unique_event_seconds"] = 3
        candle["max_inter_observation_gap_seconds"] = 240
        result = certify_candle(candle, "M15")
        self.assertFalse(result["model_eligible"])
        self.assertIn("insufficient_unique_quote_event_seconds", result["quality_reasons"])
        self.assertIn("inter_observation_gap_exceeds_limit", result["quality_reasons"])


    def test_h4_bucket_that_crosses_friday_fx_close_is_rejected(self):
        candle = self.candle()
        candle.update({
            "time": "2026-12-18T20:00:00Z",  # Friday 15:00 New York
            "first_quote_event_at": "2026-12-18T20:00:30Z",
            "last_quote_event_at": "2026-12-18T23:59:00Z",  # after 17:00 New York close
            "unique_event_seconds": 120,
            "observation_count": 120,
            "max_inter_observation_gap_seconds": 121,
        })
        result = certify_candle(candle, "H4")
        self.assertFalse(result["complete"])
        self.assertFalse(result["model_eligible"])
        self.assertFalse(result["coverage"]["entire_bucket_within_known_fx_session"])
        self.assertIn(
            "candle_bucket_crosses_fx_session_boundary",
            result["quality_reasons"],
        )

    def test_h4_bucket_fully_inside_fx_session_remains_certifiable(self):
        candle = self.candle()
        candle.update({
            "time": "2026-12-21T08:00:00Z",  # Monday 03:00 New York
            "first_quote_event_at": "2026-12-21T08:00:30Z",
            "last_quote_event_at": "2026-12-21T11:59:00Z",
            "unique_event_seconds": 120,
            "observation_count": 120,
            "max_inter_observation_gap_seconds": 121,
        })
        result = certify_candle(candle, "H4")
        self.assertTrue(result["complete"], result["quality_reasons"])
        self.assertTrue(result["coverage"]["entire_bucket_within_known_fx_session"])


    def test_d1_utc_daily_bucket_can_be_certified_with_session_edge_gap(self):
        candle = {
            "time": "2026-12-18T00:00:00Z",
            "observation_count": 800,
            "unique_event_seconds": 800,
            "first_quote_event_at": "2026-12-18T00:10:00Z",
            "last_quote_event_at": "2026-12-18T21:55:00Z",
            "max_inter_observation_gap_seconds": 1200,
            "max_component_age_ms": 1500,
            "max_component_skew_ms": 500,
            "max_component_receipt_skew_ms": 500,
            "spread_high": 0.00030,
            "spread_close": 0.00020,
            "availability_timestamps_verified": True,
            "source_mix_changed": False,
            "source_signatures": ["BiQuote:ScoreCM.com+BiQuote:ScoreCM.com"],
        }
        result = certify_candle(candle, "D1")
        self.assertTrue(result["complete"], result["quality_reasons"])
        self.assertTrue(result["model_eligible"])
        self.assertIsNone(result["coverage"]["bucket_end_in_fx_session"])
        self.assertIn("UTC daily bucket", result["coverage"]["session_boundary_assessment"])


    def test_first_or_last_quote_outside_bucket_is_rejected(self):
        for field, value, reason in (
            ("first_quote_event_at", "2026-12-21T09:59:59Z", "first_quote_before_bucket_open"),
            ("last_quote_event_at", "2026-12-21T10:15:00Z", "last_quote_at_or_after_bucket_close"),
        ):
            candle = self.candle()
            candle[field] = value
            result = certify_candle(candle, "M15")
            self.assertFalse(result["complete"])
            self.assertIn(reason, result["quality_reasons"])

    def test_truthy_strings_are_not_accepted_as_boolean_provenance_flags(self):
        candle = self.candle()
        candle["availability_timestamps_verified"] = "false"
        candle["source_mix_changed"] = "false"
        result = certify_candle(candle, "M15")
        self.assertFalse(result["complete"])
        self.assertIn("availability_verification_flag_invalid", result["quality_reasons"])
        self.assertIn("component_receipt_timestamps_unverified", result["quality_reasons"])
        self.assertIn("source_mix_flag_invalid", result["quality_reasons"])
        candle["availability_timestamps_verified"] = 1
        candle["source_mix_changed"] = 0
        result = certify_candle(candle, "M15")
        self.assertFalse(result["complete"])
        self.assertIn("availability_verification_flag_invalid", result["quality_reasons"])
        self.assertIn("source_mix_flag_invalid", result["quality_reasons"])

    def test_source_changes_and_weekend_buckets_are_rejected(self):
        candle = self.candle()
        candle["source_mix_changed"] = True
        result = certify_candle(candle, "M15")
        self.assertFalse(result["model_eligible"])
        self.assertIn("component_source_signature_changed_within_candle", result["quality_reasons"])

        weekend = self.candle()
        weekend["time"] = "2026-12-26T10:00:00Z"
        weekend["first_quote_event_at"] = "2026-12-26T10:00:30Z"
        weekend["last_quote_event_at"] = "2026-12-26T10:14:30Z"
        result = certify_candle(weekend, "M15")
        self.assertFalse(result["model_eligible"])
        self.assertIn("candle_bucket_outside_known_fx_session", result["quality_reasons"])


if __name__ == "__main__":
    unittest.main()
