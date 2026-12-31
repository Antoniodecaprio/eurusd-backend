"""Persistent intelligence memory using the existing Supabase project."""
from __future__ import annotations

import os
import json
from hashlib import sha256
from typing import Any


class IntelligenceStore:
    def __init__(self, *, request_timeout: float = 25.0) -> None:
        self.url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
        self.key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        self.request_timeout = max(1.0, float(request_timeout))
        if not self.url or not self.key:
            raise RuntimeError("intelligence_supabase_configuration_required")

    def _request(self, method: str, table: str, *, params=None, payload=None, prefer=None):
        import requests
        headers = {"apikey": self.key, "Authorization": f"Bearer {self.key}",
                   "Content-Type": "application/json"}
        if prefer:
            headers["Prefer"] = prefer
        response = requests.request(method, f"{self.url}/rest/v1/{table}",
                                    params=params, json=payload, headers=headers, timeout=self.request_timeout)
        response.raise_for_status()
        return response.json() if response.content else []

    def save_snapshot(self, snapshot: dict[str, Any]) -> bool:
        """Persist a snapshot manifest and deduplicated 500-observation chunks."""
        manifest = dict(snapshot)
        observations = list(manifest.pop("observations", []))
        chunks = [observations[i:i + 500] for i in range(0, len(observations), 500)]
        links = []
        chunk_rows = []
        for index, chunk in enumerate(chunks):
            identity = {
                "provider_family": manifest["provider_family"],
                "timeframe": manifest["timeframe"],
                "observations": chunk,
            }
            chunk_id = sha256(json.dumps(identity, sort_keys=True,
                separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            chunk_rows.append({
                "chunk_id": chunk_id,
                "provider_family": manifest["provider_family"],
                "timeframe": manifest["timeframe"],
                "observation_count": len(chunk),
                "observations": chunk,
            })
            links.append({"snapshot_id": manifest["snapshot_id"],
                          "chunk_id": chunk_id, "chunk_index": index})
        if chunk_rows:
            self._request("POST", "v6_data_observation_chunks",
                params={"on_conflict": "chunk_id"}, payload=chunk_rows,
                prefer="resolution=ignore-duplicates,return=minimal")
        manifest["chunk_count"] = len(chunks)
        # Publish the manifest only after all referenced content chunks exist.
        rows = self._request("POST", "v6_data_snapshots",
            params={"on_conflict": "snapshot_id"}, payload=manifest,
            prefer="resolution=ignore-duplicates,return=representation")
        if links:
            self._request("POST", "v6_snapshot_chunk_links",
                params={"on_conflict": "snapshot_id,chunk_index"}, payload=links,
                prefer="resolution=ignore-duplicates,return=minimal")
        return bool(rows)

    def snapshot_observations(self, snapshot_id: str) -> list[dict[str, Any]]:
        links = self._request("GET", "v6_snapshot_chunk_links", params={
            "select": "chunk_id,chunk_index", "snapshot_id": f"eq.{snapshot_id}",
            "order": "chunk_index.asc",
        })
        if not links:
            return []
        chunk_ids = [row["chunk_id"] for row in links]
        chunks = self._request("GET", "v6_data_observation_chunks", params={
            "select": "chunk_id,observations", "chunk_id": f"in.({','.join(chunk_ids)})",
        })
        by_id = {row["chunk_id"]: row.get("observations", []) for row in chunks}
        return [item for link in links for item in by_id.get(link["chunk_id"], [])]

    def save_focus_decision(self, decision: dict[str, Any]) -> bool:
        rows = self._request("POST", "v6_focus_decisions",
            params={"on_conflict": "decision_id"}, payload=decision,
            prefer="resolution=ignore-duplicates,return=representation")
        return bool(rows)

    def get_source_series_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        rows = self._request("GET", "v6_source_series_snapshots", params={
            "select": "*", "snapshot_id": f"eq.{snapshot_id}", "limit": "1",
        })
        return rows[0] if rows else None

    def save_source_series_snapshot(self, snapshot: dict[str, Any]) -> bool:
        rows = self._request("POST", "v6_source_series_snapshots",
            params={"on_conflict": "snapshot_id"}, payload=snapshot,
            prefer="resolution=ignore-duplicates,return=representation")
        if rows:
            return True
        # An immutable content-addressed snapshot may already exist. Treat
        # that idempotent duplicate as success only after confirming the row.
        return self.get_source_series_snapshot(str(snapshot["snapshot_id"])) is not None

    def delete_source_series_snapshots_before(
        self, series_ids: list[str], cutoff_utc: str
    ) -> bool:
        """Delete old raw-source snapshots for an explicit bounded series set."""
        if not series_ids:
            return True
        safe_ids = [str(item).strip() for item in series_ids if str(item).strip()]
        if not safe_ids:
            return True
        quoted_ids = [
            '"' + item.replace("\\", "\\\\").replace('"', '\\"') + '"'
            for item in safe_ids
        ]
        encoded = ",".join(quoted_ids)
        self._request(
            "DELETE",
            "v6_source_series_snapshots",
            params={
                "series_id": f"in.({encoded})",
                "retrieved_at": f"lt.{cutoff_utc}",
            },
            prefer="return=minimal",
        )
        return True

    def recent_source_series(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._request("GET", "v6_source_series_snapshots", params={
            "select": "snapshot_id,series_id,provider,retrieved_at,observation_count,first_observation_at,last_observation_at",
            "order": "retrieved_at.desc", "limit": str(max(1, min(int(limit), 100))),
        })

    def recent_source_series_by_id(
        self,
        series_id: str,
        limit: int = 50,
        *,
        include_observations: bool = False,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List immutable series snapshots, optionally including the JSON observations.

        The optional full-row mode avoids one PostgREST round trip per snapshot.
        Keep limits bounded because raw tick snapshots are larger than candle snapshots.
        """
        fields = (
            "*"
            if include_observations
            else "snapshot_id,series_id,provider,retrieved_at,observation_count,first_observation_at,last_observation_at"
        )
        # Series IDs contain PostgREST-reserved colons. Use a one-item
        # IN filter so the parser strips the quoted value correctly; quoting
        # an eq.<value> filter can make the quotes part of the literal value.
        escaped_series_id = series_id.replace("\\", "\\\\").replace('"', '\\"')
        return self._request("GET", "v6_source_series_snapshots", params={
            "select": fields,
            "series_id": f'in.("{escaped_series_id}")',
            "order": "retrieved_at.desc",
            "limit": str(max(1, min(int(limit), 100))),
            "offset": str(max(0, int(offset))),
        })

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        rows = self._request("GET", "v6_data_snapshots", params={
            "select": "*", "snapshot_id": f"eq.{snapshot_id}", "limit": "1",
        })
        if not rows:
            return None
        result = rows[0]
        result["observations"] = self.snapshot_observations(snapshot_id)
        return result

    def recent_snapshots(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._request("GET", "v6_data_snapshots", params={
            "select": "snapshot_id,symbol,timeframe,provider,provider_family,independence_status,retrieved_at,observation_count,quality",
            "order": "retrieved_at.desc", "limit": str(max(1, min(int(limit), 100))),
        })

    def latest_market_snapshot(
        self,
        *,
        symbol: str = "EUR/USD",
        timeframe: str,
        provider_families: tuple[str, ...] = ("twelve_data", "dukascopy", "yahoo_finance"),
    ) -> dict[str, Any] | None:
        """Load the most recent durable candle snapshot for provider outage fallback."""
        params = {
            "select": "snapshot_id,symbol,timeframe,provider,provider_family,retrieved_at,observation_count,quality",
            "symbol": f"eq.{symbol}",
            "timeframe": f"eq.{timeframe.upper()}",
            "order": "retrieved_at.desc",
            "limit": "10",
        }
        if provider_families:
            encoded = ",".join(provider_families)
            params["provider_family"] = f"in.({encoded})"
        rows = self._request("GET", "v6_data_snapshots", params=params)
        for row in rows or []:
            snapshot_id = row.get("snapshot_id")
            if not snapshot_id:
                continue
            observations = self.snapshot_observations(str(snapshot_id))
            if observations:
                result = dict(row)
                result["observations"] = observations
                return result
        return None

    def recent_focus(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._request("GET", "v6_focus_decisions", params={
            "select": "*", "order": "generated_at.desc", "limit": str(max(1, min(int(limit), 100))),
        })
