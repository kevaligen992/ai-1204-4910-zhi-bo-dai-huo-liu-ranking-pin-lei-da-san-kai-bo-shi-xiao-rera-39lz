"""Service facade for M4 host sliding exposure window limiter."""

from __future__ import annotations

from typing import Any

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.stream_freshness_decay.contracts import DecayedRoomCandidate

from .contracts import (
    HostExposureEvent,
    HostFrequencyReceipt,
    WindowFilterSummary,
    WindowQuotaRule,
)
from .exposure_guard import (
    evaluate_host_window_eligibility,
    is_in_half_open_window,
    persist_committed_exposures,
    resolve_aligned_slot,
)
from .frequency_receipt import build_host_frequency_receipt


class HostWindowLimiterService:
    """Public service entrypoint for host exposure frequency capping and state tracking."""

    def __init__(
        self,
        rule: WindowQuotaRule | None = None,
        db: LiveSlateDatabase | None = None,
    ) -> None:
        self.rule = rule or WindowQuotaRule()
        self.rule.validate()
        self.db = db

    @classmethod
    def from_policy(
        cls,
        policy: dict[str, Any],
        db: LiveSlateDatabase | None = None,
    ) -> "HostWindowLimiterService":
        sec = policy.get("host_window") or {}
        rule = WindowQuotaRule(
            window_seconds=int(sec.get("window_seconds", 3600)),
            max_exposures_per_window=int(sec.get("max_exposures_per_window", 2)),
            cooldown_seconds=int(sec.get("cooldown_seconds", 600)),
        )
        return cls(rule=rule, db=db)

    def filter_eligible_rooms(
        self,
        candidates: list[DecayedRoomCandidate],
        viewer_id: str,
        request_ts: int,
        external_history: list[HostExposureEvent] | None = None,
    ) -> WindowFilterSummary:
        """Evaluate all decayed candidates against sliding window caps and cooldowns."""
        return evaluate_host_window_eligibility(
            candidates=candidates,
            viewer_id=viewer_id,
            request_ts=request_ts,
            rule=self.rule,
            external_history=external_history,
            db=self.db,
        )

    def build_frequency_receipt(
        self,
        candidates: list[DecayedRoomCandidate] | list[Any],
        viewer_id: str,
        request_ts: int,
        exposure_records: list[HostExposureEvent] | None = None,
        tier_rules: dict[str, WindowQuotaRule | dict[str, Any]] | None = None,
        rule: WindowQuotaRule | None = None,
        persist: bool = True,
    ) -> HostFrequencyReceipt:
        """Produce the host frequency-control conservation receipt for the ops entry.

        Future-dated (``exposed_ts > request_ts``) and late-arriving records are
        excluded from cap/cooldown counting and audited per record.  When
        ``rule`` is omitted the service's configured policy rule is used.
        """
        effective_rule = rule or self.rule
        effective_rule.validate()
        return build_host_frequency_receipt(
            viewer_id=viewer_id,
            request_ts=request_ts,
            rule=effective_rule,
            candidates=candidates,
            exposure_records=exposure_records,
            tier_rules=tier_rules,
            db=self.db,
            persist=persist,
        )

    def record_host_exposures(self, exposures: list[HostExposureEvent]) -> int:
        """Persist new host exposures into SQLite WAL and return updated window version."""
        if self.db is None:
            return 0
        return persist_committed_exposures(
            db=self.db,
            exposures=exposures,
            window_seconds=self.rule.window_seconds,
        )

    def inspect_host_window(
        self,
        viewer_id: str,
        host_id: str,
        request_ts: int,
    ) -> dict[str, Any]:
        """Inspect persisted exposure counts for one viewer/host pair at request_ts."""
        window_start = request_ts - self.rule.window_seconds
        window_end = request_ts
        rows = self.db.query_host_exposures(viewer_id=viewer_id, host_id=host_id) if self.db else []
        in_window = [
            r for r in rows if is_in_half_open_window(int(r["exposed_ts"]), window_start, window_end)
        ]
        return {
            "viewer_id": viewer_id,
            "host_id": host_id,
            "window_start_ts": window_start,
            "window_end_ts": window_end,
            "exposures_in_window": len(in_window),
            "remaining_allowance": max(0, self.rule.max_exposures_per_window - len(in_window)),
            "events": in_window,
        }

    def classify_slot_boundary(self, timestamp: int) -> dict[str, Any]:
        """Return aligned half-open slot [start, end) and boundary membership checks."""
        slot_start, slot_end = resolve_aligned_slot(timestamp, self.rule.window_seconds)
        return {
            "timestamp": timestamp,
            "slot_start": slot_start,
            "slot_end": slot_end,
            "contains_start": is_in_half_open_window(slot_start, slot_start, slot_end),
            "contains_end": is_in_half_open_window(slot_end, slot_start, slot_end),
        }
