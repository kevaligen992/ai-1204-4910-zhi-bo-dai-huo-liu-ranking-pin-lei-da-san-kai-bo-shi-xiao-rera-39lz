"""Public data contracts for M7 live slate commit ledger and conservation audit."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from live_room_rerank.category_dpp_reranker.contracts import RerankedLiveSlate
from live_room_rerank.gmv_watch_ranker.contracts import WelfordRunningStats
from live_room_rerank.host_window_limiter.contracts import HostExposureEvent
from live_room_rerank.newcomer_slot_booster.contracts import (
    NewcomerQuotaBucket,
    QuotaDecrementReceipt,
)
from live_room_rerank.position_ips_debiaser.contracts import RawRoomExposure
from live_room_rerank.stream_freshness_decay.contracts import DealFeedbackEvent


@dataclass(frozen=True)
class SlatePipelineInput:
    """Complete request payload for one end-to-end live room reranking cycle."""

    request_id: str
    viewer_id: str
    request_ts: int
    plan_id: str
    candidates: tuple[RawRoomExposure, ...]
    feedback_events: tuple[DealFeedbackEvent, ...] = ()
    external_host_exposures: tuple[HostExposureEvent, ...] = ()
    quota_buckets: tuple[NewcomerQuotaBucket, ...] = ()
    total_reserved_slots: int | None = None
    slate_size: int | None = None
    use_channel_batch_calibration: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SlatePipelineInput":
        cands = tuple(RawRoomExposure.from_dict(item) for item in raw.get("candidates", []))
        events = tuple(DealFeedbackEvent.from_dict(item) for item in raw.get("feedback_events", []))
        exposures = tuple(
            HostExposureEvent.from_dict(item) for item in raw.get("external_host_exposures", [])
        )
        buckets = tuple(
            NewcomerQuotaBucket.from_dict(item) for item in raw.get("quota_buckets", [])
        )
        reserved = raw.get("total_reserved_slots")
        slate_sz = raw.get("slate_size")
        return cls(
            request_id=str(raw["request_id"]),
            viewer_id=str(raw["viewer_id"]),
            request_ts=int(raw["request_ts"]),
            plan_id=str(raw.get("plan_id", "default-newcomer-plan")),
            candidates=cands,
            feedback_events=events,
            external_host_exposures=exposures,
            quota_buckets=buckets,
            total_reserved_slots=None if reserved is None else int(reserved),
            slate_size=None if slate_sz is None else int(slate_sz),
            use_channel_batch_calibration=bool(
                raw.get("use_channel_batch_calibration", False)
            ),
        )


@dataclass(frozen=True)
class ConservationAudit:
    """Exact slot, host uniqueness, and newcomer quota conservation audit."""

    slot_count_match: bool
    unique_hosts_in_slate: bool
    quota_conservation_ok: bool
    quota_usage_matches_slate: bool
    diversity_ok: bool
    temporal_leak_blocked_count: int
    host_window_blocked_count: int
    all_passed: bool
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["notes"] = list(self.notes)
        return data


@dataclass(frozen=True)
class SlateCommitRecord:
    """Persisted live feed rerank commit record emitted by M7."""

    slate_id: str
    request_id: str
    viewer_id: str
    request_ts: int
    plan_id: str
    freshness_epoch_max: int
    host_window_version: int
    quota_version: int
    slate: RerankedLiveSlate
    conservation: ConservationAudit
    quota_receipt: QuotaDecrementReceipt
    ips_diagnostics: dict[str, Any]
    batch_feature_stats: tuple[WelfordRunningStats, ...]
    leaked_event_ids: tuple[str, ...]
    digest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slate_id": self.slate_id,
            "request_id": self.request_id,
            "viewer_id": self.viewer_id,
            "request_ts": self.request_ts,
            "plan_id": self.plan_id,
            "freshness_epoch_max": self.freshness_epoch_max,
            "host_window_version": self.host_window_version,
            "quota_version": self.quota_version,
            "slate": self.slate.to_dict(),
            "conservation": self.conservation.to_dict(),
            "quota_receipt": self.quota_receipt.to_dict(),
            "ips_diagnostics": dict(self.ips_diagnostics),
            "batch_feature_stats": [s.to_dict() for s in self.batch_feature_stats],
            "leaked_event_ids": list(self.leaked_event_ids),
            "digest_sha256": self.digest_sha256,
        }


@dataclass(frozen=True)
class ReplayAuditReport:
    """Verification result when replaying a committed slate from SQLite WAL."""

    slate_id: str
    found: bool
    stored_digest: str
    recomputed_digest: str
    digest_match: bool
    conservation_passed: bool
    stored_quota_version: int
    current_quota_snapshot: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
