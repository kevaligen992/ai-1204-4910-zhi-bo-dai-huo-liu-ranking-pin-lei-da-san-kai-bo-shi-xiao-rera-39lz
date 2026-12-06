"""Service facade for M6 newcomer slot quota allocation and transactional decrement."""

from __future__ import annotations

from typing import Any

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.host_window_limiter.contracts import HostEligibilityDecision

from .contracts import (
    NewcomerBoosterConfig,
    NewcomerQuotaBucket,
    QuotaAllocationPlan,
    QuotaDecrementReceipt,
    QuotaReductionReceipt,
)
from .quota_allocator import (
    apportion_largest_remainder,
    build_newcomer_allocation_and_boost,
    commit_newcomer_quota_decrement,
)
from .reduction import reduce_quota_plan_budget


class NewcomerSlotBoosterService:
    """Public service entrypoint for conservative newcomer quota allocation and boost."""

    def __init__(
        self,
        config: NewcomerBoosterConfig | None = None,
        db: LiveSlateDatabase | None = None,
    ) -> None:
        self.config = config or NewcomerBoosterConfig()
        self.config.validate()
        self.db = db

    @classmethod
    def from_policy(
        cls,
        policy: dict[str, Any],
        db: LiveSlateDatabase | None = None,
    ) -> "NewcomerSlotBoosterService":
        sec = policy.get("newcomer_quota") or {}
        cfg = NewcomerBoosterConfig(
            default_reserved_slots=int(sec.get("default_reserved_slots", 2)),
            newcomer_boost_bonus=float(sec.get("newcomer_boost_bonus", 0.18)),
            min_newcomer_score=float(sec.get("min_newcomer_score", 0.15)),
        )
        return cls(config=cfg, db=db)

    def allocate_and_boost(
        self,
        plan_id: str,
        decisions: list[HostEligibilityDecision],
        buckets: list[NewcomerQuotaBucket],
        request_ts: int,
        total_reserved_slots: int | None = None,
    ) -> QuotaAllocationPlan:
        """Apportion newcomer quota slots and boost eligible cold-start candidates."""
        reserved = (
            self.config.default_reserved_slots
            if total_reserved_slots is None
            else int(total_reserved_slots)
        )
        return build_newcomer_allocation_and_boost(
            plan_id=plan_id,
            decisions=decisions,
            buckets=buckets,
            total_reserved_slots=reserved,
            config=self.config,
            request_ts=request_ts,
            db=self.db,
        )

    def commit_quota_usage(
        self,
        plan_id: str,
        usage_by_bucket: dict[str, int],
        request_ts: int,
    ) -> QuotaDecrementReceipt:
        """Decrement consumed newcomer slots in SQLite WAL with conservation verification."""
        if self.db is None:
            raise RuntimeError("LiveSlateDatabase is required to commit quota usage")
        return commit_newcomer_quota_decrement(
            plan_id=plan_id,
            usage_by_bucket=usage_by_bucket,
            request_ts=request_ts,
            db=self.db,
        )

    def get_quota_snapshot(self, plan_id: str) -> dict[str, Any]:
        """Inspect persisted newcomer quota ledger rows for a plan_id."""
        if self.db is None:
            return {"plan_id": plan_id, "buckets": [], "total_allocated": 0, "total_remaining": 0}
        rows = self.db.fetch_quota_ledger(plan_id)
        anchor = self.db.load_quota_plan_context(plan_id)["anchor_version"]
        return {
            "plan_id": plan_id,
            "plan_version": anchor,
            "buckets": rows,
            "total_allocated": sum(int(r["allocated_slots"]) for r in rows),
            "total_consumed": sum(int(r["consumed_slots"]) for r in rows),
            "total_remaining": sum(int(r["remaining_slots"]) for r in rows),
        }

    def reduce_plan_budget(
        self,
        plan_id: str,
        request_ts: int,
        *,
        target_total: int | None = None,
        reduce_by: int | None = None,
        expected_version: int | None = None,
        mode: str = "floor_at_consumed",
        buckets: list[NewcomerQuotaBucket] | None = None,
        operator: str = "ops-console",
        dry_run: bool = False,
    ) -> QuotaReductionReceipt:
        """Reduce a live newcomer guarantee plan with a conservation receipt.

        Settled caliber: per-tier consumed amounts are hard floors; a target
        below consumed total is floored at consumed under the default
        ``floor_at_consumed`` mode (emergency stop-loss) or rejected under
        ``reject_below_consumed``.  ``expected_version`` enables optimistic CAS.
        """
        if self.db is None:
            raise RuntimeError("LiveSlateDatabase is required to reduce a quota plan")
        return reduce_quota_plan_budget(
            plan_id,
            request_ts=request_ts,
            db=self.db,
            target_total=target_total,
            reduce_by=reduce_by,
            expected_version=expected_version,
            mode=mode,
            buckets=buckets,
            operator=operator,
            dry_run=dry_run,
        )

    def preview_plan_reduction(
        self,
        plan_id: str,
        request_ts: int,
        *,
        target_total: int | None = None,
        reduce_by: int | None = None,
        expected_version: int | None = None,
        mode: str = "floor_at_consumed",
        buckets: list[NewcomerQuotaBucket] | None = None,
        operator: str = "ops-console",
    ) -> QuotaReductionReceipt:
        """Compute the reduction receipt without persisting any ledger change."""
        return self.reduce_plan_budget(
            plan_id,
            request_ts,
            target_total=target_total,
            reduce_by=reduce_by,
            expected_version=expected_version,
            mode=mode,
            buckets=buckets,
            operator=operator,
            dry_run=True,
        )

    def list_reduction_orders(self, plan_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """List persisted budget-reduction receipts (audit trail) for a plan."""
        if self.db is None:
            return []
        return self.db.list_quota_reduction_orders(plan_id, limit=limit)

    def get_reduction_order(self, receipt_id: str) -> dict[str, Any] | None:
        """Fetch one persisted reduction order including its full receipt."""
        if self.db is None:
            return None
        return self.db.get_quota_reduction_order(receipt_id)

    def preview_hamilton_apportionment(
        self,
        buckets: list[NewcomerQuotaBucket],
        total_slots: int,
    ) -> dict[str, Any]:
        """Pure preview of Largest Remainder apportionment without touching storage."""
        rows = apportion_largest_remainder(buckets, total_slots)
        items = [
            {
                "bucket_key": b.bucket_key,
                "weight": b.weight,
                "exact_quota": round(float(exact), 6),
                "floor_slots": flr,
                "remainder": round(float(rem), 6),
                "allocated_slots": alloc,
            }
            for b, exact, flr, rem, alloc in rows
        ]
        return {
            "total_slots": total_slots,
            "sum_allocated": sum(it["allocated_slots"] for it in items),
            "allocations": items,
        }
