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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HostExposureEvent":
        return cls(
            host_id=str(raw["host_id"]),
            viewer_id=str(raw["viewer_id"]),
            room_id=str(raw["room_id"]),
            exposed_ts=int(raw["exposed_ts"]),
            slate_id=str(raw.get("slate_id", "seed")),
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
        }
