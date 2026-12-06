"""Public data contracts for M6 newcomer host reserved slot quota allocation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class NewcomerQuotaBucket:
    """Weighted newcomer cold-start quota bucket definition."""

    bucket_key: str
    weight: float
    min_slots: int = 0
    max_slots: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "NewcomerQuotaBucket":
        max_s = raw.get("max_slots")
        return cls(
            bucket_key=str(raw["bucket_key"]),
            weight=float(raw["weight"]),
            min_slots=int(raw.get("min_slots", 0)),
            max_slots=None if max_s is None else int(max_s),
        )


@dataclass(frozen=True)
class NewcomerBoosterConfig:
    """Policy parameters for cold-start newcomer slot boosting."""

    default_reserved_slots: int = 2
    newcomer_boost_bonus: float = 0.18
    min_newcomer_score: float = 0.15

    def validate(self) -> None:
        if self.default_reserved_slots < 0:
            raise ValueError("default_reserved_slots must be >= 0")
        if self.newcomer_boost_bonus < 0.0:
            raise ValueError("newcomer_boost_bonus must be >= 0")
        if self.min_newcomer_score < 0.0:
            raise ValueError("min_newcomer_score must be >= 0")


@dataclass(frozen=True)
class QuotaAllocationEntry:
    """Exact Largest Remainder apportionment result for one newcomer bucket."""

    bucket_key: str
    weight: float
    exact_quota: float
    floor_slots: int
    remainder: float
    allocated_slots: int
    consumed_slots: int
    remaining_slots: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoostedRoomCandidate:
    """Host-eligible live room candidate enriched with newcomer quota boost metadata."""

    room_id: str
    host_id: str
    category: str
    subcategory: str
    channel: str
    decayed_score: float
    newcomer_boost: float
    boosted_score: float
    is_newcomer: bool
    newcomer_tier: str
    quota_bucket: str
    reserved_slot_eligible: bool
    relevance_label: int
    freshness_epoch_version: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuotaAllocationPlan:
    """Allocated newcomer slot plan and boosted candidate set."""

    plan_id: str
    total_reserved_slots: int
    sum_allocated_slots: int
    quota_version: int
    conservation_exact: bool
    entries: tuple[QuotaAllocationEntry, ...]
    candidates: tuple[BoostedRoomCandidate, ...]
    remaining_by_bucket: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "total_reserved_slots": self.total_reserved_slots,
            "sum_allocated_slots": self.sum_allocated_slots,
            "quota_version": self.quota_version,
            "conservation_exact": self.conservation_exact,
            "entries": [e.to_dict() for e in self.entries],
            "candidates": [c.to_dict() for c in self.candidates],
            "remaining_by_bucket": dict(self.remaining_by_bucket),
        }


@dataclass(frozen=True)
class QuotaDecrementReceipt:
    """Transactional quota decrement audit receipt from SQLite WAL."""

    plan_id: str
    quota_version: int
    consumed_delta_by_bucket: dict[str, int]
    ledger_snapshot: dict[str, dict[str, int]]
    total_allocated: int
    total_consumed: int
    total_remaining: int
    conservation_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
