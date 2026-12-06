"""Service facade for M3 broadcast freshness half-life decay and temporal guard."""

from __future__ import annotations

from typing import Any

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.gmv_watch_ranker.contracts import RankedRoomCandidate

from .contracts import (
    DealFeedbackEvent,
    FreshnessEpochBatch,
    FreshnessPolicy,
)
from .half_life_engine import (
    compute_half_life_factor,
    evaluate_freshness_batch,
    filter_point_in_time_events,
)


class StreamFreshnessDecayService:
    """Public service entrypoint for livestream freshness decay and epoch persistence."""

    def __init__(
        self,
        policy: FreshnessPolicy | None = None,
        db: LiveSlateDatabase | None = None,
    ) -> None:
        self.policy = policy or FreshnessPolicy()
        self.policy.validate()
        self.db = db

    @classmethod
    def from_policy(
        cls,
        policy_dict: dict[str, Any],
        db: LiveSlateDatabase | None = None,
    ) -> "StreamFreshnessDecayService":
        sec = policy_dict.get("freshness") or {}
        cfg = FreshnessPolicy(
            half_life_minutes=float(sec.get("half_life_minutes", 48.0)),
            warmup_grace_minutes=float(sec.get("warmup_grace_minutes", 12.0)),
            warmup_boost=float(sec.get("warmup_boost", 1.12)),
            min_decay_floor=float(sec.get("min_decay_floor", 0.22)),
            max_stream_age_minutes=float(sec.get("max_stream_age_minutes", 420.0)),
            momentum_window_seconds=int(sec.get("momentum_window_seconds", 900)),
        )
        return cls(policy=cfg, db=db)

    def apply_freshness_decay(
        self,
        ranked_candidates: list[RankedRoomCandidate],
        feedback_events: list[DealFeedbackEvent],
        request_ts: int,
    ) -> FreshnessEpochBatch:
        """Apply half-life decay, drop future events, and update freshness_epochs table."""
        return evaluate_freshness_batch(
            ranked_candidates=ranked_candidates,
            feedback_events=feedback_events,
            request_ts=request_ts,
            policy=self.policy,
            db=self.db,
        )

    def load_freshness_epochs(self, room_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """Read persisted freshness epochs from SQLite WAL."""
        if self.db is None:
            return []
        return self.db.fetch_freshness_epochs(room_ids=room_ids)

    def preview_decay_curve(
        self,
        stream_start_ts: int,
        sample_request_timestamps: list[int],
    ) -> list[dict[str, Any]]:
        """Evaluate freshness multiplier across multiple request timestamps."""
        rows: list[dict[str, Any]] = []
        for req_ts in sample_request_timestamps:
            age_min, factor, future_flag = compute_half_life_factor(
                stream_start_ts, req_ts, self.policy
            )
            rows.append(
                {
                    "request_ts": req_ts,
                    "stream_age_minutes": round(age_min, 4),
                    "freshness_factor": round(factor, 6),
                    "future_start_anomaly": future_flag,
                }
            )
        return rows

    def audit_temporal_leakage(
        self,
        events: list[DealFeedbackEvent],
        request_ts: int,
        stream_start_ts: int,
    ) -> dict[str, Any]:
        """Audit which deal feedback events pass point-in-time cutoff vs leak from future."""
        valid, leaked = filter_point_in_time_events(
            events=events,
            request_ts=request_ts,
            stream_start_ts=stream_start_ts,
            momentum_window_seconds=self.policy.momentum_window_seconds,
        )
        return {
            "request_ts": request_ts,
            "valid_count": len(valid),
            "leaked_count": len(leaked),
            "valid_event_ids": [e.event_id for e in valid],
            "leaked_event_ids": [e.event_id for e in leaked],
        }
