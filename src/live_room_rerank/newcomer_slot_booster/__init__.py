"""M6: Cold-start newcomer host reserved slot quota allocator and booster."""

from .contracts import (
    BoostedRoomCandidate,
    NewcomerBoosterConfig,
    NewcomerQuotaBucket,
    QuotaAllocationEntry,
    QuotaAllocationPlan,
    QuotaDecrementReceipt,
)
from .service import NewcomerSlotBoosterService

__all__ = [
    "BoostedRoomCandidate",
    "NewcomerBoosterConfig",
    "NewcomerQuotaBucket",
    "NewcomerSlotBoosterService",
    "QuotaAllocationEntry",
    "QuotaAllocationPlan",
    "QuotaDecrementReceipt",
]
