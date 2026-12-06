"""Service facade for M7 live slate ledger orchestration, replay, and atomic export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from live_room_rerank.category_dpp_reranker.service import CategoryDppRerankerService
from live_room_rerank.core.slate_store_db import (
    LiveSlateDatabase,
    atomic_write_json,
    load_rerank_policy,
)
from live_room_rerank.gmv_watch_ranker.service import GmvWatchRankerService
from live_room_rerank.host_window_limiter.service import HostWindowLimiterService
from live_room_rerank.newcomer_slot_booster.service import NewcomerSlotBoosterService
from live_room_rerank.position_ips_debiaser.service import PositionIpsDebiasService
from live_room_rerank.stream_freshness_decay.service import StreamFreshnessDecayService

from .audit_reconciler import (
    execute_rerank_pipeline_and_commit,
    verify_persisted_slate_replay,
)
from .contracts import (
    ReplayAuditReport,
    SlateCommitRecord,
    SlatePipelineInput,
)


class LiveSlateLedgerService:
    """Public service orchestrating M1..M6 and committing reconciled slates to SQLite WAL."""

    def __init__(
        self,
        db: LiveSlateDatabase,
        policy: dict[str, Any] | None = None,
    ) -> None:
        self.db = db
        self.policy = policy if policy is not None else load_rerank_policy()
        self.ips_service = PositionIpsDebiasService.from_policy(self.policy)
        self.ranker_service = GmvWatchRankerService.from_policy(self.policy)
        self.freshness_service = StreamFreshnessDecayService.from_policy(self.policy, db=self.db)
        self.limiter_service = HostWindowLimiterService.from_policy(self.policy, db=self.db)
        self.booster_service = NewcomerSlotBoosterService.from_policy(self.policy, db=self.db)
        self.reranker_service = CategoryDppRerankerService.from_policy(self.policy)

    @classmethod
    def from_db_path(
        cls,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
    ) -> "LiveSlateLedgerService":
        db = LiveSlateDatabase(db_path=db_path)
        policy = load_rerank_policy(policy_path=policy_path)
        return cls(db=db, policy=policy)

    def execute_and_commit_slate(self, pipeline_input: SlatePipelineInput) -> SlateCommitRecord:
        """Run M1..M6 pipeline, propagate stateful updates, and commit reconciled slate."""
        return execute_rerank_pipeline_and_commit(
            pipeline_input=pipeline_input,
            db=self.db,
            ips_service=self.ips_service,
            ranker_service=self.ranker_service,
            freshness_service=self.freshness_service,
            limiter_service=self.limiter_service,
            booster_service=self.booster_service,
            reranker_service=self.reranker_service,
        )

    def get_commit_record(self, slate_id: str) -> dict[str, Any] | None:
        """Fetch a committed slate payload and metadata from SQLite WAL."""
        return self.db.fetch_slate_commit(slate_id)

    def list_recent_commits(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent committed live slates ordered newest first."""
        return self.db.list_slate_commits(limit=limit)

    def replay_and_audit(self, slate_id: str) -> ReplayAuditReport:
        """Verify stored SHA-256 digest and current quota conservation for a committed slate."""
        return verify_persisted_slate_replay(
            slate_id=slate_id,
            db=self.db,
            booster_service=self.booster_service,
        )

    def export_audit_snapshot(
        self,
        slate_id: str,
        output_path: str | Path,
    ) -> Path:
        """Atomically export a committed slate record and replay audit to JSON."""
        commit = self.db.fetch_slate_commit(slate_id)
        if commit is None:
            raise KeyError(f"Committed slate not found: {slate_id}")
        replay = self.replay_and_audit(slate_id)
        bundle = {
            "slate_id": slate_id,
            "commit": commit,
            "replay_audit": replay.to_dict(),
        }
        return atomic_write_json(output_path, bundle)
