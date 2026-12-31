import unittest
from unittest.mock import Mock

from v6.intelligence.store import IntelligenceStore


class PersistedProviderFallbackTests(unittest.TestCase):
    def test_default_market_snapshot_fallback_excludes_oanda(self):
        store = IntelligenceStore.__new__(IntelligenceStore)
        store._request = Mock(return_value=[])

        store.latest_market_snapshot(timeframe="H1")

        params = store._request.call_args.kwargs["params"]
        self.assertEqual(
            params["provider_family"],
            "in.(twelve_data,dukascopy,yahoo_finance)",
        )
        self.assertNotIn("oanda_v20", params["provider_family"])


if __name__ == "__main__":
    unittest.main()
