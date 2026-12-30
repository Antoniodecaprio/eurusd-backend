"""Supabase persistence and atomic lease coordination for AIRE."""
from __future__ import annotations
import os
from datetime import datetime, timezone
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
            "select": "model_id,cycle_id,status,started_at,completed_at,duration_ms,error_type,error_message",
            "order": "completed_at.desc", "limit": str(max(1, min(limit, 2000))),
        })
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(row["model_id"], []).append(row)
        models = []
        for name, history in sorted(grouped.items()):
            latest = history[0]
            failures = 0
            for row in history:
                if row.get("status") != "failed":
                    break
                failures += 1
            last_success = next((row for row in history if row.get("status") == "succeeded"), None)
            latest_succeeded = latest.get("status") == "succeeded"
            execution_age_hours = None
            completed_at = latest.get("completed_at")
            if completed_at:
                try:
                    completed = datetime.fromisoformat(str(completed_at).replace("Z", "+00:00"))
                    if completed.tzinfo is None:
                        completed = completed.replace(tzinfo=timezone.utc)
                    execution_age_hours = max(
                        0.0,
                        (datetime.now(timezone.utc) - completed.astimezone(timezone.utc)).total_seconds() / 3600.0,
                    )
                except (TypeError, ValueError):
                    execution_age_hours = None
            stale = execution_age_hours is None or execution_age_hours > 12.0
            health = (
                "failed" if failures >= 3
                else (
                    "degraded" if not latest_succeeded or failures
                    else ("stale" if stale else "healthy")
                )
            )
            reason = (
                (latest.get("error_message") or latest.get("error_type"))
                if not latest_succeeded
                else ("model_execution_stale_over_12h" if stale else None)
            )
            next_action = (
                "Trigger a fresh six-hour Arena cycle; the last successful model execution is older than 12 hours."
                if health == "stale"
                else (
                    "Inspect the latest execution error and verify model inputs before the next staging run."
                    if health != "healthy"
                    else "Continue scheduled monitoring and score matured forecast outcomes."
                )
            )
            models.append({
                "model_id": name, "latest": latest,
                "consecutive_failures": failures,
                "health": health,
                "execution_age_hours": round(execution_age_hours, 2) if execution_age_hours is not None else None,
                "last_successful_execution": last_success.get("completed_at") if last_success else None,
                "reason": reason,
                "next_action": next_action,
            })
        return {"status": "available", "model_count": len(models), "models": models}

    def save_reflection(self, report: dict[str, Any]) -> None:
        self._request("POST", "aire_reflection_reports", payload=report,
                      prefer="resolution=ignore-duplicates,return=representation")

    def recent_reflections(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._request("GET", "aire_reflection_reports", params={
            "select": "*", "order": "generated_at.desc",
            "limit": str(max(1, min(int(limit), 100))),
        })

    def latest_reflection(self) -> dict[str, Any] | None:
        rows = self._request("GET", "aire_reflection_reports", params={
            "select": "*", "order": "generated_at.desc", "limit": "1",
        })
        return rows[0] if rows else None
