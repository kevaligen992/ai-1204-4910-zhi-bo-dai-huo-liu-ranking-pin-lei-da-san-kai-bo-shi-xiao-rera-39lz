"""Alias package for the live operations console (运营盘) budget control.

Canonical implementation lives in :mod:`live_room_rerank.ops_console` and the
domain engines in :mod:`live_room_rerank.newcomer_slot_booster.reduction` and
:mod:`live_room_rerank.host_window_limiter.frequency_receipt`.
"""

from live_room_rerank.host_window_limiter.contracts import HostFrequencyReceipt
from live_room_rerank.ops_console.contracts import OpsHostFrequencyCommand, OpsPlanReductionCommand
from live_room_rerank.ops_console.service import OpsConsoleService
from live_room_rerank.ops_console import OperationsConsoleService
from live_room_rerank.newcomer_slot_booster.contracts import (
    REDUCTION_MODE_FLOOR_AT_CONSUMED,
    REDUCTION_MODE_REJECT_BELOW_CONSUMED,
    QuotaReductionReceipt,
    ReductionTargetBelowConsumedError,
    StalePlanVersionError,
    TierReductionResult,
)
from live_room_rerank.newcomer_slot_booster.reduction import (
    compute_reduction_outcome,
    reduce_quota_plan_budget,
)

__all__ = [
    "HostFrequencyReceipt",
    "OpsConsoleService",
    "OperationsConsoleService",
    "OpsHostFrequencyCommand",
    "OpsPlanReductionCommand",
    "QuotaReductionReceipt",
    "REDUCTION_MODE_FLOOR_AT_CONSUMED",
    "REDUCTION_MODE_REJECT_BELOW_CONSUMED",
    "ReductionTargetBelowConsumedError",
    "StalePlanVersionError",
    "TierReductionResult",
    "compute_reduction_outcome",
    "reduce_quota_plan_budget",
]
