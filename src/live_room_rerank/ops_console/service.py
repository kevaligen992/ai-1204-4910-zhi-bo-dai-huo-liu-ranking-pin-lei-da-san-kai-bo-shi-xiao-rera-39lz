"""Service facade for the live operations console (运营盘).

The console exposes two controlled entries during a live broadcast:

1. ``plan`` 入口  — reduce the M6 newcomer guarantee quota plan with the settled
   consumed-floor reduction caliber, per-tier conservation receipt and plan
   version optimistic CAS;
2. ``host_frequency`` 入口 — evaluate the M4 sliding exposure frequency control
   and return a record/tier conservation receipt that excludes late and
   future-dated exposure records.

The console only orchestrates the existing domain facades and the SQLite WAL
repository; it contains no allocation or window math of its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from live_room_rerank.core.slate_store_db import LiveSlateDatabase, load_rerank_policy
from live_room_rerank.host_window_limiter.contracts import HostExposureEvent, WindowQuotaRule
from live_room_rerank.host_window_limiter.service import HostWindowLimiterService
from live_room_rerank.newcomer_slot_booster.contracts import (
    REDUCTION_MODE_FLOOR_AT_CONSUMED,
    NewcomerQuotaBucket,
    QuotaReductionReceipt,
)
from live_room_rerank.newcomer_slot_booster.service import NewcomerSlotBoosterService

from .contracts import OpsHostFrequencyCommand, OpsPlanReductionCommand


class OpsConsoleService:
    """Public operations console entrypoint for mid-live budget reduction."""

    def __init__(
        self,
        db: LiveSlateDatabase | None = None,
        policy: dict[str, Any] | None = None,
        *,
        booster: NewcomerSlotBoosterService | None = None,
        limiter: HostWindowLimiterService | None = None,
    ) -> None:
        self.db = db or LiveSlateDatabase(":memory:")
        self.policy = policy if policy is not None else load_rerank_policy()
        ops_sec = self.policy.get("ops_console") or {}
        self.default_reduction_mode = str(
            ops_sec.get("reduction_default_mode", REDUCTION_MODE_FLOOR_AT_CONSUMED)
        )
        host_sec = self.policy.get("host_window") or {}
        self.default_window_rule = WindowQuotaRule(
            window_seconds=int(host_sec.get("window_seconds", 3600)),
            max_exposures_per_window=int(host_sec.get("max_exposures_per_window", 2)),
            cooldown_seconds=int(host_sec.get("cooldown_seconds", 600)),
        )
        self.booster = booster or NewcomerSlotBoosterService.from_policy(self.policy, db=self.db)
        self.limiter = limiter or HostWindowLimiterService.from_policy(self.policy, db=self.db)

    @classmethod
    def from_db_path(
        cls,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
    ) -> "OpsConsoleService":
        db = LiveSlateDatabase(db_path=db_path)
        policy = load_rerank_policy(policy_path=policy_path)
        return cls(db=db, policy=policy)

    # ------------------------------------------------------------------ plan entry
    def reduce_plan_budget(
        self,
        command: OpsPlanReductionCommand | dict[str, Any] | str | None = None,
        request_ts: int | None = None,
        **overrides: Any,
    ) -> QuotaReductionReceipt:
        """Submit a plan-entry reduction order and return its conservation receipt.

        Accepts either a :class:`OpsPlanReductionCommand`/JSON dict as the first
        argument, or the explicit service style
        ``reduce_plan_budget(plan_id, request_ts, target_total=..., ...)``.
        """
        if isinstance(command, (OpsPlanReductionCommand, dict)):
            cmd = self._coerce_plan_command(command, overrides)
        else:
            raw: dict[str, Any] = dict(overrides)
            if command is not None:
                raw.setdefault("plan_id", command)
            if request_ts is not None:
                raw.setdefault("request_ts", request_ts)
            cmd = OpsPlanReductionCommand.from_dict(
                raw, default_mode=self.default_reduction_mode
            )
        return self.booster.reduce_plan_budget(
            plan_id=cmd.plan_id,
            request_ts=cmd.request_ts,
            target_total=cmd.target_total,
            reduce_by=cmd.reduce_by,
            expected_version=cmd.expected_version,
            mode=cmd.mode,
            buckets=list(cmd.buckets) if cmd.buckets else None,
            operator=cmd.operator,
            dry_run=cmd.dry_run,
        )

    def preview_plan_reduction(
        self,
        command: OpsPlanReductionCommand | dict[str, Any] | str | None = None,
        request_ts: int | None = None,
        **overrides: Any,
    ) -> QuotaReductionReceipt:
        """Dry-run the plan reduction and return the would-be receipt without writes."""
        overrides["dry_run"] = True
        return self.reduce_plan_budget(command, request_ts, **overrides)

    def list_plan_reduction_orders(self, plan_id: str, limit: int = 20) -> list[dict[str, Any]]:
        return self.booster.list_reduction_orders(plan_id, limit=limit)

    def get_plan_reduction_order(self, receipt_id: str) -> dict[str, Any] | None:
        return self.booster.get_reduction_order(receipt_id)

    def get_plan_snapshot(self, plan_id: str) -> dict[str, Any]:
        return self.booster.get_quota_snapshot(plan_id)

    # ------------------------------------------------------- host frequency entry
    def host_frequency_receipt(
        self,
        command: OpsHostFrequencyCommand | dict[str, Any] | None = None,
        **overrides: Any,
    ) -> dict[str, Any]:
        """Run the host frequency-control entry and return its receipt as a dict."""
        cmd = self._coerce_frequency_command(command, overrides)
        rule = WindowQuotaRule(
            window_seconds=cmd.window_seconds or self.default_window_rule.window_seconds,
            max_exposures_per_window=(
                cmd.max_exposures_per_window
                if cmd.max_exposures_per_window is not None
                else self.default_window_rule.max_exposures_per_window
            ),
            cooldown_seconds=(
                cmd.cooldown_seconds
                if cmd.cooldown_seconds is not None
                else self.default_window_rule.cooldown_seconds
            ),
        )
        exposures = [HostExposureEvent.from_dict(e) for e in cmd.exposures]
        receipt = self.limiter.build_frequency_receipt(
            candidates=list(cmd.candidates),
            viewer_id=cmd.viewer_id,
            request_ts=cmd.request_ts,
            exposure_records=exposures,
            tier_rules=cmd.tier_rules,
            rule=rule,
            persist=cmd.persist,
        )
        return receipt.to_dict()

    # Convenience aliases for the two console entries.
    def reduce_budget(
        self,
        command: OpsPlanReductionCommand | dict[str, Any] | str | None = None,
        request_ts: int | None = None,
        **overrides: Any,
    ) -> QuotaReductionReceipt:
        """Alias of :meth:`reduce_plan_budget`."""
        return self.reduce_plan_budget(command, request_ts, **overrides)

    def reduce_quota_plan(
        self,
        command: OpsPlanReductionCommand | dict[str, Any] | str | None = None,
        request_ts: int | None = None,
        **overrides: Any,
    ) -> QuotaReductionReceipt:
        """Alias of :meth:`reduce_plan_budget`."""
        return self.reduce_plan_budget(command, request_ts, **overrides)

    def frequency_receipt(
        self,
        command: OpsHostFrequencyCommand | dict[str, Any] | None = None,
        **overrides: Any,
    ) -> dict[str, Any]:
        """Alias of :meth:`host_frequency_receipt`."""
        return self.host_frequency_receipt(command, **overrides)

    def host_frequency_check(
        self,
        command: OpsHostFrequencyCommand | dict[str, Any] | None = None,
        **overrides: Any,
    ) -> dict[str, Any]:
        """Alias of :meth:`host_frequency_receipt`."""
        return self.host_frequency_receipt(command, **overrides)

    def list_host_frequency_receipts(self, viewer_id: str, limit: int = 20) -> list[dict[str, Any]]:
        return self.db.list_host_frequency_receipts(viewer_id, limit=limit)

    # ------------------------------------------------------------------ helpers
    def _coerce_plan_command(
        self,
        command: OpsPlanReductionCommand | dict[str, Any] | None,
        overrides: dict[str, Any],
    ) -> OpsPlanReductionCommand:
        if isinstance(command, OpsPlanReductionCommand):
            if overrides:
                merged = {
                    "plan_id": command.plan_id,
                    "request_ts": command.request_ts,
                    "target_total": command.target_total,
                    "reduce_by": command.reduce_by,
                    "expected_version": command.expected_version,
                    "mode": command.mode,
                    "operator": command.operator,
                    "dry_run": command.dry_run,
                    "buckets": [b.to_dict() for b in command.buckets],
                }
                merged.update({k: v for k, v in overrides.items() if v is not None})
                return OpsPlanReductionCommand.from_dict(
                    merged, default_mode=self.default_reduction_mode
                )
            return command
        raw: dict[str, Any] = dict(command or {})
        raw.update({k: v for k, v in overrides.items() if v is not None})
        return OpsPlanReductionCommand.from_dict(raw, default_mode=self.default_reduction_mode)

    def _coerce_frequency_command(
        self,
        command: OpsHostFrequencyCommand | dict[str, Any] | None,
        overrides: dict[str, Any],
    ) -> OpsHostFrequencyCommand:
        if isinstance(command, OpsHostFrequencyCommand):
            return command
        raw: dict[str, Any] = dict(command or {})
        raw.update({k: v for k, v in overrides.items() if v is not None})
        return OpsHostFrequencyCommand.from_dict(raw)
