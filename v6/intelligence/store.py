"""Persistent intelligence memory using the existing Supabase project."""
from __future__ import annotations

import os
from typing import Any


class IntelligenceStore:
    def __init__(self) -> None:
        self.url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
        self.key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        if not self.url or not self.key:
            raise RuntimeError("intelligence_supabase_configuration_required")

    def _request(self, method: str, table: str, *, params=None, payload=None, prefer=None):
        import requests
        headers = {"apikey": self.key, "Authorization": f"Bearer {self.key}",
                   "Content-Type": "application/json"}
        if prefer:
            headers["Prefer"] = prefer
        response = requests.request(method, f"{self.url}/rest/v1/{table}",
                                    params=params, json=payload, headers=headers, timeout=25)
        response.raise_for_status()
        return response.json() if response.content else []

    def save_snapshot(self, snapshot: dict[str, Any]) -> bool:
        rows = self._request("POST", "v6_data_snapshots",
            params={"on_conflict": "snapshot_id"}, payload=snapshot,
            prefer="resolution=ignore-duplicates,return=representation")
        return bool(rows)

    def save_focus_decision(self, decision: dict[str, Any]) -> bool:
        rows = self._request("POST", "v6_focus_decisions",
            params={"on_conflict": "decision_id"}, payload=decision,
            prefer="resolution=ignore-duplicates,return=representation")
        return bool(rows)

    def save_source_series_snapshot(self, snapshot: dict[str, Any]) -> bool:
        rows = self._request("POST", "v6_source_series_snapshots",
            params={"on_conflict": "snapshot_id"}, payload=snapshot,
            prefer="resolution=ignore-duplicates,return=representation")
        return bool(rows)

    def recent_source_series(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._request("GET", "v6_source_series_snapshots", params={
            "select": "snapshot_id,series_id,provider,retrieved_at,observation_count,first_observation_at,last_observation_at",
            "order": "retrieved_at.desc", "limit": str(max(1, min(int(limit), 100))),
        })

    def recent_snapshots(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._request("GET", "v6_data_snapshots", params={
            "select": "snapshot_id,symbol,timeframe,provider,provider_family,independence_status,retrieved_at,observation_count,quality",
            "order": "retrieved_at.desc", "limit": str(max(1, min(int(limit), 100))),
        })

    def recent_focus(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._request("GET", "v6_focus_decisions", params={
            "select": "*", "order": "generated_at.desc", "limit": str(max(1, min(int(limit), 100))),
        })
