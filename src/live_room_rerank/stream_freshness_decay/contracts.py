"""Public data contracts for M3 broadcast freshness decay and temporal leakage defense."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DealFeedbackEvent:
    """Observed live commerce deal or click feedback event tied to a room."""

    event_id: str
    room_id: str
    event_ts: int
    order_gmv: float
    event_type: str = "order"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DealFeedbackEvent":
        return cls(
            event_id=str(raw["event_id"]),
            room_id=str(raw["room_id"]),
            event_ts=int(raw["event_ts"]),
            order_gmv=float(raw.get("order_gmv", 0.0)),
            event_type=str(raw.get("event_type", "order")),
        )


@dataclass(frozen=True)
class FreshnessPolicy:
    """Half-life decay curve parameters for active livestream sessions."""

    half_life_minutes: float = 48.0
    warmup_grace_minutes: float = 12.0
    warmup_boost: float = 1.12
    min_decay_floor: float = 0.22
    max_stream_age_minutes: float = 420.0
    momentum_window_seconds: int = 900

    def validate(self) -> None:
        if self.half_life_minutes <= 0.0:
            raise ValueError("half_life_minutes must be > 0")
        if self.warmup_grace_minutes < 0.0:
            raise ValueError("warmup_grace_minutes must be >= 0")
        if not (0.0 < self.min_decay_floor <= 1.0):
            raise ValueError("min_decay_floor must lie in (0, 1]")
        if self.warmup_boost < 1.0:
            raise ValueError("warmup_boost must be >= 1.0")


@dataclass(frozen=True)
class DecayedRoomCandidate:
    """Live room candidate after applying broadcast freshness half-life decay."""

    room_id: str
    host_id: str
    category: str
    subcategory: str
    channel: str
    base_fused_score: float
    stream_start_ts: int
    stream_age_minutes: float
    freshness_factor: float
    momentum_bonus: float
    decayed_score: float
    valid_deal_count: int
    leaked_future_events: int
    epoch_version: int
    is_newcomer: bool
    newcomer_tier: str
    relevance_label: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FreshnessEpochBatch:
    """Batch output from M3 freshness decay with temporal leakage audit totals."""

    request_ts: int
    candidates: tuple[DecayedRoomCandidate, ...]
    total_valid_events: int
    total_leaked_future_events: int
    max_epoch_version: int
    leaked_event_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_ts": self.request_ts,
            "candidates": [c.to_dict() for c in self.candidates],
            "total_valid_events": self.total_valid_events,
            "total_leaked_future_events": self.total_leaked_future_events,
            "max_epoch_version": self.max_epoch_version,
            "leaked_event_ids": list(self.leaked_event_ids),
        }
