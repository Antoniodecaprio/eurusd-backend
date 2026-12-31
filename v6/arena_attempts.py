"""Durable Forecast Arena attempt ledger.

An attempt is inserted before lease acquisition or model execution. An
interrupted process therefore leaves a recoverable running row rather than
silently disappearing between lock acquisition and forecast persistence.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import os
from typing import Any
from uuid import uuid4


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


class ArenaAttemptStore:
    def __init__(self):
        self.url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
        self.key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        # The additive attempt-ledger migration is deliberately deployed
        # separately. Until it exists, the established Arena forecast store
        # must remain operational and use an explicitly non-durable attempt.
        self.enabled = bool(self.url and self.key)
        self._ephemeral: dict[str, dict[str, Any]] = {}

    def _request(self, method: str, **kwargs):
        import requests
        headers = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            **kwargs.pop("headers", {}),
        }
        response = requests.request(
            method, f"{self.url}/rest/v1/arena_cycle_attempts",
            headers=headers, timeout=20, **kwargs,
        )
        response.raise_for_status()
        return response.json() if response.content else None

    @staticmethod
    def request_id(value: str | None, runner: str, horizon_bars: int) -> str:
        raw = (value or "").strip()
        if not raw:
            raw = f"{runner}-{uuid4()}"
        # Bound arbitrary HTTP header length while keeping the original value out of the DB.
        if len(raw) > 160:
            raw = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{raw}:h{int(horizon_bars)}"

    @staticmethod
    def _is_missing_schema(exc: Exception) -> bool:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        detail = ""
        try:
            detail = str(response.text or "").lower()
        except Exception:
            detail = str(exc).lower()
        return status in {404, 406} or (
            status in {400, 409, 422} and (
                "arena_cycle_attempts" in detail
                or "schema cache" in detail
                or "does not exist" in detail
            )
        )

    def mark_stale(self, stale_after_minutes: int = 30) -> int:
        if not self.enabled:
            return 0
        cutoff = _iso(_now() - timedelta(minutes=max(15, stale_after_minutes)))
        rows = self._request(
            "GET",
            params={
                "select": "id,request_id,started_at",
                "status": "eq.running",
                "started_at": f"lt.{cutoff}",
                "limit": "100",
            },
        ) or []
        updated = 0
        for row in rows:
            result = self._request(
                "PATCH",
                params={"id": f"eq.{row['id']}", "status": "eq.running"},
                headers={"Content-Type": "application/json", "Prefer": "return=representation"},
                json={
                    "status": "failed",
                    "completed_at": _iso(_now()),
                    "error_type": "InterruptedAttempt",
                    "error_message": "Attempt remained running beyond its recovery window; the process may have restarted or exited before writing a terminal state.",
                    "failure_reason": "stale_running_attempt_recovered",
                },
            ) or []
            updated += len(result)
        return updated

    def start(
        self, *, request_id: str, runner: str, horizon_bars: int,
        timeframe: str = "H1", lease_key: str,
    ) -> tuple[dict[str, Any], bool]:
        if not self.enabled:
            attempt = {
                "id": str(uuid4()), "request_id": request_id, "runner": runner,
                "status": "running", "horizon_bars": int(horizon_bars),
                "durable": False, "failure_reason": "arena_attempt_migration_not_applied",
            }
            self._ephemeral[attempt["id"]] = attempt
            return attempt, True
        try:
            self.mark_stale()
            existing = self._request(
                "GET", params={"select": "*", "request_id": f"eq.{request_id}", "limit": "1"}
            ) or []
        except Exception as exc:
            if self._is_missing_schema(exc):
                self.enabled = False
                return self.start(
                    request_id=request_id, runner=runner, horizon_bars=horizon_bars,
                    timeframe=timeframe, lease_key=lease_key,
                )
            raise
        if existing:
            return existing[0], False
        record = {
            "id": str(uuid4()),
            "request_id": request_id,
            "runner": runner,
            "status": "running",
            "timeframe": timeframe,
            "horizon_bars": int(horizon_bars),
            "lease_key": lease_key,
            "started_at": _iso(_now()),
            "details": {"attempt_recorded_before_lease_acquisition": True},
        }
        try:
            inserted = self._request(
                "POST",
                params={"on_conflict": "request_id"},
                headers={
                    "Content-Type": "application/json",
                    "Prefer": "resolution=ignore-duplicates,return=representation",
                },
                json=record,
            ) or []
            if inserted:
                return inserted[0], True
            existing = self._request(
                "GET", params={"select": "*", "request_id": f"eq.{request_id}", "limit": "1"}
            ) or []
        except Exception as exc:
            if self._is_missing_schema(exc):
                self.enabled = False
                return self.start(
                    request_id=request_id, runner=runner, horizon_bars=horizon_bars,
                    timeframe=timeframe, lease_key=lease_key,
                )
            raise
        if not existing:
            raise RuntimeError("arena_attempt_insert_not_confirmed")
        return existing[0], False

    def finish(
        self, attempt_id: str, status: str, *, cycle_id: str | None = None,
        origin_candle_open_utc: str | None = None, error_type: str | None = None,
        error_message: str | None = None, failure_reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if status not in {"succeeded", "failed", "skipped_existing_lease", "deferred"}:
            raise ValueError("invalid_arena_attempt_terminal_status")
        if not self.enabled:
            attempt = self._ephemeral.get(attempt_id)
            if attempt is None:
                return None
            attempt.update({"status": status, "completed_at": _iso(_now())})
            if cycle_id:
                attempt["cycle_id"] = cycle_id
            if origin_candle_open_utc:
                attempt["origin_candle_open_utc"] = origin_candle_open_utc
            if error_type:
                attempt["error_type"] = error_type[:120]
            if error_message:
                attempt["error_message"] = error_message[:500]
            if failure_reason:
                attempt["failure_reason"] = failure_reason[:160]
            if details:
                attempt["details"] = details
            return {**attempt, "durable": False}
        body: dict[str, Any] = {"status": status, "completed_at": _iso(_now())}
        if cycle_id:
            body["cycle_id"] = cycle_id
        if origin_candle_open_utc:
            body["origin_candle_open_utc"] = origin_candle_open_utc
        if error_type:
            body["error_type"] = error_type[:120]
        if error_message:
            body["error_message"] = error_message[:500]
        if failure_reason:
            body["failure_reason"] = failure_reason[:160]
        if details:
            body["details"] = details
        rows = self._request(
            "PATCH",
            params={"id": f"eq.{attempt_id}", "status": "eq.running"},
            headers={"Content-Type": "application/json", "Prefer": "return=representation"},
            json=body,
        ) or []
        return rows[0] if rows else None
