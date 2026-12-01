"""Supabase persistence and atomic lease coordination for AIRE."""
from __future__ import annotations
import os
from typing import Any
from uuid import uuid4

class AIREStore:
    """Supabase-only store; missing configuration never falls back to local state."""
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
        return response.json() if response.content else []

    def _rpc(self, function: str, payload: dict[str, Any]):
        import requests
        response = requests.post(f"{self.url}/rest/v1/rpc/{function}",
            headers={"apikey": self.key, "Authorization": f"Bearer {self.key}",
                     "Content-Type": "application/json"}, json=payload, timeout=20)
        response.raise_for_status()
        return response.json() if response.content else None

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

    def record_model_runs(self, cycle_id: str, runs: list[dict[str, Any]]) -> int:
        rows = [{
            "id": str(uuid4()), "cycle_id": cycle_id,
            "model_id": run["model_id"], "status": run["status"],
            "started_at": run["started_at"], "completed_at": run["completed_at"],
            "duration_ms": run["duration_ms"], "forecast": run.get("forecast"),
            "error_type": run.get("error_type"), "error_message": run.get("error_message"),
        } for run in runs]
        if not rows:
            return 0
        inserted = self._request("POST", "aire_model_runs",
            params={"on_conflict": "cycle_id,model_id"}, payload=rows,
            prefer="resolution=ignore-duplicates,return=representation")
        return len(inserted) if isinstance(inserted, list) else 0

    def model_health(self, limit: int = 500) -> dict[str, Any]:
        rows = self._request("GET", "aire_model_runs", params={
            "select": "model_id,status,started_at,completed_at,duration_ms,error_type,error_message",
            "order": "completed_at.desc", "limit": str(max(1, min(limit, 2000))),
        })
        latest, consecutive_failures = {}, {}
        for row in rows:
            name = row["model_id"]
            if name not in latest:
                latest[name] = row
                consecutive_failures[name] = 0
            if row.get("status") == "failed" and latest[name] == row:
                consecutive_failures[name] = 1
            elif name in latest and latest[name] != row and consecutive_failures[name] == 1:
                continue
            elif name in latest and latest[name] != row and row.get("status") == "failed":
                consecutive_failures[name] += 1
            elif name in latest and latest[name] != row and row.get("status") == "succeeded":
                # Stop counting once the most recent failure streak is broken.
                consecutive_failures[name] = max(0, consecutive_failures[name])
        return {"status": "available", "model_count": len(latest),
                "models": [{"model_id": name, "latest": latest[name],
                            "consecutive_failures": consecutive_failures[name],
                            "health": ("failed" if latest[name]["status"] == "failed" else "healthy")}
                           for name in sorted(latest)]}

    def save_reflection(self, report: dict[str, Any]) -> None:
        self._request("POST", "aire_reflection_reports", payload=report,
                      prefer="return=representation")

    def latest_reflection(self) -> dict[str, Any] | None:
        rows = self._request("GET", "aire_reflection_reports", params={
            "select": "*", "order": "generated_at.desc", "limit": "1",
        })
        return rows[0] if rows else None
