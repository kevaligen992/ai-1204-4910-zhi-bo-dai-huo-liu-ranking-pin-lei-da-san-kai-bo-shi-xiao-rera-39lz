"""Public data contracts for M6 newcomer host reserved slot quota allocation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


# --- 运营盘直播中缩减新人保量预算的统一缩减口径 ---------------------------------

#: 目标总额低于已耗额度时，按各档已耗额度封底生效（紧急止损优先，默认口径）。
REDUCTION_MODE_FLOOR_AT_CONSUMED = "floor_at_consumed"
#: 目标总额低于已耗额度时直接拒绝，不产生任何变更（账面最保守口径）。
REDUCTION_MODE_REJECT_BELOW_CONSUMED = "reject_below_consumed"
REDUCTION_MODES: tuple[str, ...] = (
    REDUCTION_MODE_FLOOR_AT_CONSUMED,
    REDUCTION_MODE_REJECT_BELOW_CONSUMED,
)

#: 回执/工单状态。
REDUCTION_STATUS_APPLIED = "applied"
REDUCTION_STATUS_REJECTED = "rejected"
REDUCTION_STATUS_DRY_RUN = "dry_run"

#: 缩减依据规则码。
REDUCTION_RULE_NORMAL = "TARGET_AT_OR_ABOVE_CONSUMED_FLOOR"
REDUCTION_RULE_FLOOR = "TARGET_BELOW_CONSUMED_FLOOR_APPLIED"
REDUCTION_RULE_REJECTED = "TARGET_BELOW_CONSUMED_REJECTED"


class BudgetReductionError(ValueError):
    """Base class for operations budget reduction rejections and conflicts."""

    def __init__(self, message: str, *, receipt: "QuotaReductionReceipt | None" = None) -> None:
        super().__init__(message)
        self.receipt = receipt


class StalePlanVersionError(BudgetReductionError):
    """A reduction submission carried an outdated plan version (optimistic CAS lost)."""

    def __init__(self, plan_id: str, expected_version: int | None, current_version: int) -> None:
        self.plan_id = plan_id
        self.expected_version = expected_version
        self.current_version = current_version
        super().__init__(
            f"Stale reduction submission for plan {plan_id}: expected_version="
            f"{expected_version}, current_version={current_version}; "
            "the outdated write was rejected and the newer version is preserved."
        )


class ReductionTargetBelowConsumedError(BudgetReductionError):
    """Strict reject caliber: requested target is below the consumed floor total."""

    def __init__(
        self,
        plan_id: str,
        requested_target_total: int,
        consumed_total: int,
        receipt: "QuotaReductionReceipt | None" = None,
    ) -> None:
        self.plan_id = plan_id
        self.requested_target_total = requested_target_total
        self.consumed_total = consumed_total
        super().__init__(
            f"Reduction target {requested_target_total} for plan {plan_id} is below "
            f"already consumed slots {consumed_total}; reject_below_consumed policy "
            "refuses to rewrite the ledger."
        )
        self.receipt = receipt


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


@dataclass(frozen=True)
class TierReductionResult:
    """Per-tier (bucket) allocation result of one live budget reduction order."""

    bucket_key: str
    weight: float
    min_slots: int
    max_slots: int | None
    allocated_before: int
    consumed_slots: int
    remaining_before: int
    # Pure Largest-Remainder share of the operator's requested target by original weights.
    requested_allocated: int
    allocated_after: int
    consumed_after: int
    remaining_after: int
    allocation_delta: int
    ratio_before: float
    ratio_after: float
    # True when the new allocation is pinned to the consumed accounting floor.
    consumed_floor_binding: bool
    conservation_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReductionBasis:
    """The settled reduction caliber, rule code and auditable rationale."""

    policy_mode: str
    policy_label: str
    rule_code: str
    rationale: str
    ratio_basis: str
    requested_target_total: int | None
    reduce_by: int | None
    current_total_allocated: int
    consumed_total: int
    remaining_total_before: int
    effective_target_total: int
    floor_triggered: bool
    max_ratio_shift: float
    planning_min_relaxed: bool
    rule_notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rule_notes"] = list(self.rule_notes)
        return data


@dataclass(frozen=True)
class QuotaReductionReceipt:
    """Conservation verification receipt for the plan entry of the ops console.

    Every tier row reconciles as ``allocated_after == consumed_after + remaining_after``
    with ``remaining_after >= 0`` (no inversion), and the tier sums conserve the
    effective target total exactly.
    """

    receipt_id: str
    entry: str
    receipt_kind: str
    plan_id: str
    request_ts: int
    operator: str
    status: str
    expected_version: int | None
    version_before: int
    version_after: int
    policy_mode: str
    basis: ReductionBasis
    tier_results: tuple[TierReductionResult, ...]
    totals_before: dict[str, int]
    totals_after: dict[str, int]
    conservation_checks: dict[str, bool]
    conservation_ok: bool
    digest_sha256: str
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "entry": self.entry,
            "receipt_kind": self.receipt_kind,
            "plan_id": self.plan_id,
            "request_ts": self.request_ts,
            "operator": self.operator,
            "status": self.status,
            "expected_version": self.expected_version,
            "version_before": self.version_before,
            "version_after": self.version_after,
            "policy_mode": self.policy_mode,
            "basis": self.basis.to_dict(),
            "tier_results": [t.to_dict() for t in self.tier_results],
            "totals_before": dict(self.totals_before),
            "totals_after": dict(self.totals_after),
            "conservation_checks": dict(self.conservation_checks),
            "conservation_ok": self.conservation_ok,
            "digest_sha256": self.digest_sha256,
            "created_at": self.created_at,
        }
