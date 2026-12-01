"""Supabase persistence and lease coordination for AIRE."""
from __future__ import annotations
import os
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

class AIREStore:
    """Supabase-only AIRE store; never falls back to ephemeral local state."""
    def __init__(self) -> None:
        self.url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
        self.key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        if not self.url or not self.key:
            raise RuntimeError("aire_supabase_configuration_required")

    def _request(self, method: str, table: str, *, params=None, payload=None, prefer=None):
        import requests
        headers = {"apikey": self.key, "Authorization": f"Bearer {self.key}",
                   "Content-Type": "application/json"}
        if prefer:
            headers["Prefer"] = prefer
        response = requests.request(method, f"{self.url}/rest/v1/{table}",
                                    params=params, json=payload, headers=headers, timeout=20)
        response.raise_for_status()
        if not response.content:
            return []
        return response.json()

    def acquire_lease(self, job_key: str, owner_token: str, lease_seconds: int = 1800) -> bool:
        result = self._rpc("aire_acquire_job_lease", {
            "p_job_key": job_key, "p_owner_token": owner_token,
            "p_lease_seconds": max(60, min(int(lease_seconds), 86400)),
        })
        if isinstance(result, list):
            result = result[0] if result else False
        return result is True

    def release_lease(self, job_key: str, owner_token: str) -> None:
        self._rpc("aire_release_job_lease", {
            "p_job_key": job_key, "p_owner_token": owner_token,
        })

    def _rpc(self, function: str, payload: dict[str, Any]):
        import requests
        response = requests.post(
            f"{self.url}/rest/v1/rpc/{function}",
            headers={"apikey": self.key, "Authorization": f"Bearer {self.key}",
                     "Content-Type": "application/json"},
            json=payload, timeout=20,
        )
        response.raise_for_status()
        if not response.content:
            return None
        return response.json()

    def record_model_runs(self, cycle_id: str, runs: list[dict[str, Any]]) -> int:
        rows = []
        for run in runs:
            rows.append({
                "id": str(uuid4()), "cycle_id": cycle_id,
                "model_id": run["model_id"], "status": run["status"],
                "started_at": run["started_at"], "completed_at": run["completed_at"],
                "duration_ms": run["duration_ms"], "forecast": run.get("forecast"),
                "error_type": run.get("error_type"),
                "error_message": run.get("error_message"),
            })
        if not rows:
            return 0
        inserted = self._request("POST", "aire_model_runs", payload=rows,
                                 prefer="resolution=ignore-duplicates,return=representation")
        return len(inserted) if isinstance(inserted, list) else 0

    def model_health(self, limit: int = 500) -> dict[str, Any]:
        rows = self._request("GET", "aire_model_runs", params={
            "select": "model_id,status,started_at,completed_at,duration_ms,error_type,error_message",
            "order": "completed_at.desc", "limit": str(max(1, min(limit, 2000))),
        })
        latest = {}
        failures = {}
        for row in rows:
            name = row["model_id"]
            if name not in latest:
                latest[name] = row
            failures.setdefault(name, 0)
            if row.get("status") == "failed" and failures[name] == 0:
                failures[name] = 1
        return {"status": "available", "model_count": len(latest),
                "models": [{"model_id": name, "latest": row,
                            "recent_failure_observed": failures.get(name, 0) > 0}
                           for name, row in sorted(latest.items())]}

    def save_reflection(self, report: dict[str, Any]) -> None:
        self._request("POST", "aire_reflection_reports", payload=report,
                      prefer="resolution=ignore-duplicates,return=representation")

    def latest_reflection(self) -> dict[str, Any] | None:
        rows = self._request("GET", "aire_reflection_reports", params={
            "select": "*", "order": "generated_at.desc", "limit": "1",
        })
        return rows[0] if rows else None
