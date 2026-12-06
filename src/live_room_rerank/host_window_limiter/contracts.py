"""Public data contracts for M4 host sliding exposure window frequency capping."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class HostExposureEvent:
    """Historical exposure of a host's live room to a viewer."""

    host_id: str
    viewer_id: str
    room_id: str
    exposed_ts: int
    slate_id: str = "seed"
    #: Ingestion/arrival timestamp of the record (defaults to exposed_ts semantics).
    #: Records arriving after the evaluation request_ts are late and excluded.
    arrived_ts: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HostExposureEvent":
        arrived: Any = None
        for field_name in (
            "arrived_ts",
            "arrival_ts",
            "arrive_ts",
            "ingested_at",
            "ingest_ts",
            "received_at",
        ):
            if raw.get(field_name) is not None:
                arrived = raw[field_name]
                break
        return cls(
            host_id=str(raw["host_id"]),
            viewer_id=str(raw["viewer_id"]),
            room_id=str(raw["room_id"]),
            exposed_ts=int(raw["exposed_ts"]),
            slate_id=str(raw.get("slate_id", "seed")),
            arrived_ts=None if arrived is None else int(arrived),
        )


@dataclass(frozen=True)
class WindowQuotaRule:
    """Sliding window and cooldown rules for host exposure frequency control."""

    window_seconds: int = 3600
    max_exposures_per_window: int = 2
    cooldown_seconds: int = 600

    def validate(self) -> None:
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if self.max_exposures_per_window <= 0:
            raise ValueError("max_exposures_per_window must be > 0")
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be >= 0")


@dataclass(frozen=True)
class HostEligibilityDecision:
    """Per-candidate eligibility outcome after sliding window and cooldown check."""

    room_id: str
    host_id: str
    category: str
    subcategory: str
    channel: str
    decayed_score: float
    window_start_ts: int
    window_end_ts: int
    exposures_in_window: int
    last_exposed_ts: int | None
    eligible: bool
    reject_reason: str
    is_newcomer: bool
    newcomer_tier: str
    relevance_label: int
    freshness_epoch_version: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowFilterSummary:
    """Summary of host window eligibility filtering and persisted window version."""

    viewer_id: str
    request_ts: int
    window_start_ts: int
    window_end_ts: int
    host_window_version: int
    decisions: tuple[HostEligibilityDecision, ...]
    eligible_count: int
    blocked_by_cap_count: int
    blocked_by_cooldown_count: int
    #: Temporal admission audit: future-dated / late-arriving records excluded.
    excluded_future_count: int = 0
    excluded_late_count: int = 0
    excluded_record_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "viewer_id": self.viewer_id,
            "request_ts": self.request_ts,
            "window_start_ts": self.window_start_ts,
            "window_end_ts": self.window_end_ts,
            "host_window_version": self.host_window_version,
            "decisions": [d.to_dict() for d in self.decisions],
            "eligible_count": self.eligible_count,
            "blocked_by_cap_count": self.blocked_by_cap_count,
            "blocked_by_cooldown_count": self.blocked_by_cooldown_count,
            "excluded_future_count": self.excluded_future_count,
            "excluded_late_count": self.excluded_late_count,
            "excluded_record_keys": list(self.excluded_record_keys),
        }


# --- 主播频控入口的守恒核验回执 -------------------------------------------------

#: Exposure record admission reasons.
ADMITTED_IN_WINDOW = "admitted_in_window"
EXCLUDED_FUTURE_AFTER_REQUEST = "excluded_future_after_request"
EXCLUDED_LATE_ARRIVAL = "excluded_late_arrival_after_request"
EXCLUDED_AT_REQUEST_BOUNDARY = "excluded_at_request_boundary"
EXCLUDED_OUTSIDE_WINDOW = "excluded_outside_window"
DUPLICATE_RECORD = "duplicate_record"


@dataclass(frozen=True)
class ExposureRecordAudit:
    """One submitted exposure record with its frequency-control admission verdict."""

    record_key: str
    host_id: str
    viewer_id: str
    room_id: str
    exposed_ts: int
    arrived_ts: int | None
    admission: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HostFrequencyTierRow:
    """Per-tier (newcomer tier) frequency allowance allocation and usage result."""

    tier_key: str
    candidate_count: int
    eligible_count: int
    blocked_cap_count: int
    blocked_cooldown_count: int
    in_window_exposures: int
    # Sum of the per-host window cap allocated to evaluated hosts in this tier.
    allocated_allowance: int
    consumed_exposures: int
    # Signed balance allocated - consumed; negative means cap inversion (over-cap).
    remaining_allowance: int
    over_cap_host_count: int
    conservation_ok: bool
    hosts: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hosts"] = [dict(h) for h in self.hosts]
        return data


@dataclass(frozen=True)
class HostFrequencyReceipt:
    """Conservation verification receipt for the host frequency-control entry.

    Record accounting conserves every submitted exposure exactly once
    (input == unique + duplicates; unique == sum of admission verdicts), and the
    decision partition conserves every candidate
    (candidates == eligible + blocked_cap + blocked_cooldown).  Records whose
    exposure timestamp is later than the request moment (or that arrived after
    the request) are never counted into frequency control.
    """

    receipt_id: str
    entry: str
    receipt_kind: str
    viewer_id: str
    request_ts: int
    window_start_ts: int
    window_end_ts: int
    rule: dict[str, Any]
    tier_rules: dict[str, dict[str, Any]]
    status: str
    record_audit: tuple[ExposureRecordAudit, ...]
    record_totals: dict[str, int]
    tier_results: tuple[HostFrequencyTierRow, ...]
    decisions: tuple[HostEligibilityDecision, ...]
    conservation_checks: dict[str, bool]
    conservation_ok: bool
    digest_sha256: str
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "entry": self.entry,
            "receipt_kind": self.receipt_kind,
            "viewer_id": self.viewer_id,
            "request_ts": self.request_ts,
            "window_start_ts": self.window_start_ts,
            "window_end_ts": self.window_end_ts,
            "rule": dict(self.rule),
            "tier_rules": {k: dict(v) for k, v in self.tier_rules.items()},
            "status": self.status,
            "record_audit": [a.to_dict() for a in self.record_audit],
            "record_totals": dict(self.record_totals),
            "tier_results": [t.to_dict() for t in self.tier_results],
            "decisions": [d.to_dict() for d in self.decisions],
            "conservation_checks": dict(self.conservation_checks),
            "conservation_ok": self.conservation_ok,
            "digest_sha256": self.digest_sha256,
            "created_at": self.created_at,
        }
