"""Live mid-broadcast newcomer budget reduction with a settled reduction caliber.

Settled reduction policy (the system's 缩减口径与依据)
-------------------------------------------------------
Every tier ledger row must keep the accounting invariant
``allocated_slots == consumed_slots + remaining_slots`` with
``remaining_slots >= 0``; therefore a tier's new allocation can never be
below its already consumed amount (the *consumed floor*).

Given an operator target total ``T`` (or a ``reduce_by`` delta):

* If ``T >= C = sum(consumed)``: lock each tier's consumed floor ``c_i`` first,
  then apportion the discretionary remainder ``T - C`` across tiers by the
  original weights (request bucket weights; falling back to the current
  allocation ratio) with the deterministic Largest Remainder method and
  ``max_slots`` caps.  The result sums to exactly ``T`` and never inverts.
* If ``T < C``: the raw target is infeasible under the no-inversion invariant.
  The default ``floor_at_consumed`` caliber lets the consumed floor take effect
  for emergency stop-loss: the effective target becomes ``C``, every tier is
  rewritten to ``allocated_after = consumed`` and ``remaining_after = 0``, so all
  unspent guarantee budget is clawed back immediately.  The receipt records the
  requested target, the floor basis and the per-tier ratio drift.  The
  alternative ``reject_below_consumed`` caliber refuses the rewrite entirely and
  returns/raises a rejection receipt, keeping the books untouched.

All writes run in one SQLite WAL transaction guarded by the plan-level version
CAS: a submission carrying an outdated ``expected_version`` is rejected and can
never overwrite a newer committed version.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_FLOOR
from typing import Any, Sequence

from live_room_rerank.core.slate_store_db import LiveSlateDatabase, OptimisticVersionConflict

from .contracts import (
    REDUCTION_MODE_FLOOR_AT_CONSUMED,
    REDUCTION_MODE_REJECT_BELOW_CONSUMED,
    REDUCTION_RULE_FLOOR,
    REDUCTION_RULE_NORMAL,
    REDUCTION_RULE_REJECTED,
    REDUCTION_STATUS_APPLIED,
    REDUCTION_STATUS_DRY_RUN,
    REDUCTION_STATUS_REJECTED,
    BudgetReductionError,
    NewcomerQuotaBucket,
    QuotaReductionReceipt,
    ReductionBasis,
    ReductionTargetBelowConsumedError,
    StalePlanVersionError,
    TierReductionResult,
)
from .quota_allocator import apportion_largest_remainder


def canonical_receipt_digest(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 over canonical JSON (sorted keys, compact separators)."""
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _hamilton_discretionary(
    keys: Sequence[str],
    weights: dict[str, float],
    extra_total: int,
    lower: dict[str, int],
    upper: dict[str, int | None],
) -> dict[str, int]:
    """Apportion ``extra_total`` extra slots by Largest Remainder after floors.

    Each tier starts at its consumed floor (already subtracted from
    ``extra_total`` by the caller); slots are awarded by descending fractional
    remainder with deterministic ``(-remainder, -weight, bucket_key)`` tie
    breaking.  ``upper`` caps the FINAL allocation, so the extra capacity is
    ``max(0, cap - lower)``; Hamilton floors and leftover awards are both clamped
    to that room.  If the target cannot fit under the caps, ``ValueError`` is
    raised instead of returning a drifting total.
    """
    if extra_total < 0:
        raise ValueError("extra_total must be >= 0")
    result = {k: int(lower[k]) for k in keys}
    if extra_total == 0:
        return result

    total_weight = sum((Decimal(str(weights[k])) for k in keys), Decimal("0"))
    if total_weight <= 0:
        raise ValueError("Sum of reduction tier weights must be positive")

    cap_room: dict[str, int | None] = {}
    for k in keys:
        cap = upper.get(k)
        cap_room[k] = None if cap is None else max(0, int(cap) - int(lower[k]))

    assigned_extra: dict[str, int] = {}
    rem_map: dict[str, Decimal] = {}
    for k in keys:
        exact_extra = Decimal(extra_total) * Decimal(str(weights[k])) / total_weight
        floor_extra = int(exact_extra.to_integral_value(rounding=ROUND_FLOOR))
        if cap_room[k] is not None:
            floor_extra = min(floor_extra, cap_room[k])  # type: ignore[arg-type]
        assigned_extra[k] = floor_extra
        rem_map[k] = exact_extra - Decimal(
            int(exact_extra.to_integral_value(rounding=ROUND_FLOOR))
        )

    leftover = extra_total - sum(assigned_extra.values())
    ranked = sorted(keys, key=lambda k: (-rem_map[k], -Decimal(str(weights[k])), k))

    def _has_room(k: str) -> bool:
        room = cap_room[k]
        return room is None or assigned_extra[k] < room

    while leftover > 0:
        progressed = False
        for k in ranked:
            if leftover <= 0:
                break
            if not _has_room(k):
                continue
            assigned_extra[k] += 1
            leftover -= 1
            progressed = True
        if not progressed:
            cap_desc = {k: upper.get(k) for k in keys}
            raise ValueError(
                f"Reduction target cannot be placed under tier max_slots caps: "
                f"leftover={leftover}, caps={cap_desc}"
            )

    for k in keys:
        result[k] = int(lower[k]) + assigned_extra[k]
    return result


def _resolve_target(
    rows: list[dict[str, Any]],
    target_total: int | None,
    reduce_by: int | None,
) -> tuple[int, int | None, int | None]:
    """Return (current_total A, requested target T_req, reduce_by echo)."""
    current_total = sum(int(r["allocated_slots"]) for r in rows)
    if target_total is not None and reduce_by is not None:
        raise ValueError("Provide either target_total or reduce_by, not both")
    if target_total is None and reduce_by is None:
        raise ValueError("Reduction order requires target_total or reduce_by")
    if reduce_by is not None:
        delta = int(reduce_by)
        if delta < 0:
            raise ValueError("reduce_by must be >= 0")
        if delta > current_total:
            raise ValueError(
                f"reduce_by={delta} exceeds current allocated total={current_total}"
            )
        return current_total, current_total - delta, delta
    target = int(target_total)
    if target < 0:
        raise ValueError("target_total must be >= 0")
    return current_total, target, None


def compute_reduction_outcome(
    rows: list[dict[str, Any]],
    buckets: Sequence[NewcomerQuotaBucket] | None,
    *,
    target_total: int | None = None,
    reduce_by: int | None = None,
    mode: str = REDUCTION_MODE_FLOOR_AT_CONSUMED,
) -> dict[str, Any]:
    """Pure reduction math: validate, settle caliber, build per-tier results.

    Returns a dict with ``tier_results`` (``TierReductionResult`` tuples),
    ``basis`` kwargs and ``decision`` (``applied`` / ``rejected``).
    """
    if mode not in (REDUCTION_MODE_FLOOR_AT_CONSUMED, REDUCTION_MODE_REJECT_BELOW_CONSUMED):
        raise ValueError(f"Unknown reduction mode: {mode}")
    if not rows:
        raise KeyError("Cannot reduce a plan with no persisted quota ledger rows")

    current_total, target_req, reduce_by_echo = _resolve_target(rows, target_total, reduce_by)
    by_key = {str(r["bucket_key"]): r for r in rows}
    keys = [str(r["bucket_key"]) for r in rows]  # DB already ORDER BY bucket_key

    # Hard ledger integrity guard: never build a reduction on an inverted ledger.
    for k in keys:
        r = by_key[k]
        alloc = int(r["allocated_slots"])
        consumed = int(r["consumed_slots"])
        remaining = int(r["remaining_slots"])
        if consumed < 0 or remaining < 0 or alloc != consumed + remaining:
            raise BudgetReductionError(
                f"Quota ledger {k} is not conserved before reduction: "
                f"allocated={alloc}, consumed={consumed}, remaining={remaining}"
            )

    defs = {b.bucket_key: b for b in (buckets or [])}
    weights: dict[str, float] = {}
    min_slots: dict[str, int] = {}
    max_slots: dict[str, int | None] = {}
    ratio_basis_parts: list[str] = []
    for k in keys:
        row_alloc = int(by_key[k]["allocated_slots"])
        if k in defs:
            weights[k] = float(defs[k].weight)
            min_slots[k] = int(defs[k].min_slots)
            max_slots[k] = defs[k].max_slots
            ratio_basis_parts.append("configured_weights")
        else:
            # Missing explicit policy definition: preserve the current allocation
            # ratio as the original tier mix basis.
            weights[k] = float(row_alloc) if row_alloc > 0 else 1.0
            min_slots[k] = 0
            max_slots[k] = None
            ratio_basis_parts.append("current_allocation_ratio")
    ratio_basis = "configured_weights" if all(p == "configured_weights" for p in ratio_basis_parts) else (
        "mixed_configured_and_current_ratio"
    )
    if sum(weights.values()) <= 0:
        weights = {k: 1.0 for k in keys}
        ratio_basis = "equal_weights_fallback"

    consumed_total = sum(int(by_key[k]["consumed_slots"]) for k in keys)
    remaining_before_total = current_total - consumed_total
    floor_triggered = target_req < consumed_total

    # Pure operator-intent share: unconstrained Hamilton of the requested target
    # by original weights, used only for disclosure in the receipt.
    intent_buckets = [NewcomerQuotaBucket(bucket_key=k, weight=weights[k]) for k in keys]
    intent_map = {
        b.bucket_key: alloc
        for b, _exact, _floor, _rem, alloc in apportion_largest_remainder(intent_buckets, target_req)
    }

    decision = REDUCTION_STATUS_APPLIED
    if mode == REDUCTION_MODE_REJECT_BELOW_CONSUMED and floor_triggered:
        rule_code = REDUCTION_RULE_REJECTED
        decision = REDUCTION_STATUS_REJECTED
        # The strict caliber performs no rewrite: the receipt reports the current
        # ledger as the after-state; the would-be floor outcome is disclosed via
        # the basis fields and per-tier requested shares.
        effective_total = current_total
        planned_alloc = {k: int(by_key[k]["consumed_slots"]) for k in keys}
        after_alloc = {k: int(by_key[k]["allocated_slots"]) for k in keys}
        rationale = (
            f"缩减目标总额 {target_req} 低于已耗额度合计 {consumed_total}；"
            "reject_below_consumed 口径直接拒绝改写，账本保持变更前状态，"
            "请改用 floor_at_consumed 口径执行紧急止损或上调目标。"
        )
    elif floor_triggered:
        rule_code = REDUCTION_RULE_FLOOR
        effective_total = consumed_total
        # Feasible constrained apportionment with lower bounds == consumed and a
        # target equal to the sum of those bounds pins every tier at its floor.
        planned_alloc = {k: int(by_key[k]["consumed_slots"]) for k in keys}
        after_alloc = dict(planned_alloc)
        rationale = (
            f"缩减目标总额 {target_req} 低于已耗额度合计 {consumed_total}；"
            "按既定 floor_at_consumed 口径以各档已耗额度封底生效，生效总额="
            f"{effective_total}，各档新分配等于已耗、余量清零，立即回收全部未耗保量额度"
            "以执行紧急止损；档位原配比让位于会计封底约束，回执逐档披露配比漂移。"
        )
    else:
        rule_code = REDUCTION_RULE_NORMAL
        effective_total = target_req
        lower = {k: int(by_key[k]["consumed_slots"]) for k in keys}
        discretionary_total = effective_total - consumed_total
        after_alloc = _hamilton_discretionary(
            keys, weights, discretionary_total, lower, max_slots
        )
        planned_alloc = dict(after_alloc)
        rationale = (
            f"缩减目标总额 {target_req} 不低于已耗额度合计 {consumed_total}；"
            "先锁定各档已耗封底，再将可缩减余量 "
            f"{discretionary_total} 按各档原权重以最大余额法整数分配并尊重 max_slots 上限，"
            "总额严格守恒且无倒挂。"
        )

    tier_results: list[TierReductionResult] = []
    max_shift = 0.0
    ratio_denominator = effective_total if decision != REDUCTION_STATUS_REJECTED else current_total
    for k in keys:
        row = by_key[k]
        alloc_before = int(row["allocated_slots"])
        consumed = int(row["consumed_slots"])
        rem_before = int(row["remaining_slots"])
        alloc_after = int(after_alloc[k])
        rem_after = alloc_after - consumed
        ratio_before = (alloc_before / current_total) if current_total > 0 else 0.0
        ratio_after = (alloc_after / ratio_denominator) if ratio_denominator > 0 else 0.0
        max_shift = max(max_shift, abs(ratio_after - ratio_before))
        tier_ok = (
            alloc_after == consumed + rem_after
            and rem_after >= 0
            and alloc_after >= consumed
            and (max_slots[k] is None or alloc_after <= int(max_slots[k]))
        )
        tier_results.append(
            TierReductionResult(
                bucket_key=k,
                weight=round(float(weights[k]), 6),
                min_slots=min_slots[k],
                max_slots=max_slots[k],
                allocated_before=alloc_before,
                consumed_slots=consumed,
                remaining_before=rem_before,
                requested_allocated=int(intent_map.get(k, 0)),
                allocated_after=alloc_after,
                consumed_after=consumed,
                remaining_after=rem_after,
                allocation_delta=alloc_after - alloc_before,
                ratio_before=round(ratio_before, 6),
                ratio_after=round(ratio_after, 6),
                consumed_floor_binding=bool(consumed > 0 and alloc_after == consumed),
                conservation_ok=bool(tier_ok),
            )
        )

    totals_after = {
        "total_allocated": sum(t.allocated_after for t in tier_results),
        "total_consumed": sum(t.consumed_after for t in tier_results),
        "total_remaining": sum(t.remaining_after for t in tier_results),
    }
    totals_before = {
        "total_allocated": current_total,
        "total_consumed": consumed_total,
        "total_remaining": remaining_before_total,
    }
    checks = {
        "per_tier_triple_conserved": all(t.conservation_ok for t in tier_results),
        "no_negative_remaining": all(t.remaining_after >= 0 for t in tier_results),
        "no_allocation_below_consumed": all(
            t.allocated_after >= t.consumed_after for t in tier_results
        ),
        "total_triple_conserved": totals_after["total_allocated"]
        == totals_after["total_consumed"] + totals_after["total_remaining"],
    }
    if decision == REDUCTION_STATUS_REJECTED:
        checks["rejected_without_rewrite"] = (
            totals_after["total_allocated"] == current_total
            and all(t.allocation_delta == 0 for t in tier_results)
        )
        checks["rejection_basis_recorded"] = True
    else:
        checks["total_allocation_matches_effective_target"] = (
            totals_after["total_allocated"] == effective_total
        )
        checks["requested_target_honored_or_floored"] = (
            (not floor_triggered and totals_after["total_allocated"] == target_req)
            or (floor_triggered and totals_after["total_allocated"] == consumed_total)
        )
    conservation_ok = all(bool(v) for v in checks.values())

    basis = ReductionBasis(
        policy_mode=mode,
        policy_label=(
            "已耗封底生效（紧急止损优先）"
            if mode == REDUCTION_MODE_FLOOR_AT_CONSUMED
            else "低于已耗即拒绝（账面保守）"
        ),
        rule_code=rule_code,
        rationale=rationale,
        ratio_basis=ratio_basis,
        requested_target_total=target_req,
        reduce_by=reduce_by_echo,
        current_total_allocated=current_total,
        consumed_total=consumed_total,
        remaining_total_before=remaining_before_total,
        effective_target_total=effective_total,
        floor_triggered=bool(floor_triggered),
        max_ratio_shift=round(max_shift, 6),
        planning_min_relaxed=bool(floor_triggered and any(
            min_slots[k] > int(by_key[k]["consumed_slots"]) for k in keys
        )),
        rule_notes=(
            "allocated_after >= consumed_slots per tier (no inversion)",
            "sum(allocated_after) == effective_target_total exactly"
            if decision != REDUCTION_STATUS_REJECTED
            else "rejected order leaves the ledger unchanged",
            "plan-level expected_version CAS guards concurrent rewrites",
        ),
    )
    return {
        "decision": decision,
        "tier_results": tuple(tier_results),
        "basis": basis,
        "totals_before": totals_before,
        "totals_after": totals_after,
        "conservation_checks": checks,
        "conservation_ok": bool(conservation_ok),
        "floor_triggered": bool(floor_triggered),
        "effective_target_total": effective_total,
    }


def build_reduction_receipt(
    *,
    plan_id: str,
    request_ts: int,
    operator: str,
    status: str,
    expected_version: int | None,
    version_before: int,
    version_after: int,
    outcome: dict[str, Any],
    receipt_id: str | None = None,
) -> QuotaReductionReceipt:
    """Assemble a signed (SHA-256) conservation receipt from a computed outcome."""
    provisional = {
        "entry": "plan",
        "receipt_kind": "plan_budget_reduction",
        "plan_id": plan_id,
        "request_ts": request_ts,
        "operator": operator,
        "status": status,
        "expected_version": expected_version,
        "version_before": version_before,
        "version_after": version_after,
        "policy_mode": outcome["basis"].policy_mode,
        "basis": outcome["basis"].to_dict(),
        "tier_results": [t.to_dict() for t in outcome["tier_results"]],
        "totals_before": outcome["totals_before"],
        "totals_after": outcome["totals_after"],
        "conservation_checks": outcome["conservation_checks"],
        "conservation_ok": outcome["conservation_ok"],
        "created_at": request_ts,
    }
    digest = canonical_receipt_digest(provisional)
    final_id = receipt_id or f"rcpt-plan-{plan_id}-v{version_after}-{digest[:10]}"
    return QuotaReductionReceipt(
        receipt_id=final_id,
        entry="plan",
        receipt_kind="plan_budget_reduction",
        plan_id=plan_id,
        request_ts=request_ts,
        operator=operator,
        status=status,
        expected_version=expected_version,
        version_before=version_before,
        version_after=version_after,
        policy_mode=outcome["basis"].policy_mode,
        basis=outcome["basis"],
        tier_results=outcome["tier_results"],
        totals_before=outcome["totals_before"],
        totals_after=outcome["totals_after"],
        conservation_checks=outcome["conservation_checks"],
        conservation_ok=outcome["conservation_ok"],
        digest_sha256=digest,
        created_at=request_ts,
    )


def reduce_quota_plan_budget(
    plan_id: str,
    *,
    request_ts: int,
    db: LiveSlateDatabase,
    target_total: int | None = None,
    reduce_by: int | None = None,
    expected_version: int | None = None,
    mode: str = REDUCTION_MODE_FLOOR_AT_CONSUMED,
    buckets: Sequence[NewcomerQuotaBucket] | None = None,
    operator: str = "ops-console",
    dry_run: bool = False,
) -> QuotaReductionReceipt:
    """Apply (or preview) a mid-live newcomer budget reduction with a receipt.

    The plan ledger and reduction audit order are persisted atomically with an
    optimistic version CAS.  Stale ``expected_version`` submissions raise
    :class:`StalePlanVersionError` and never overwrite the newer version.
    """
    if request_ts is None:
        raise ValueError("request_ts is required for a reduction order")
    context = db.load_quota_plan_context(plan_id)
    rows = context["rows"]
    version_before = int(context["anchor_version"])
    if expected_version is not None and int(expected_version) != version_before:
        raise StalePlanVersionError(plan_id, int(expected_version), version_before)

    outcome = compute_reduction_outcome(
        rows,
        buckets,
        target_total=target_total,
        reduce_by=reduce_by,
        mode=mode,
    )

    if outcome["decision"] == REDUCTION_STATUS_REJECTED:
        receipt = build_reduction_receipt(
            plan_id=plan_id,
            request_ts=request_ts,
            operator=operator,
            status=REDUCTION_STATUS_REJECTED,
            expected_version=expected_version,
            version_before=version_before,
            version_after=version_before,
            outcome=outcome,
        )
        if dry_run:
            return receipt
        raise ReductionTargetBelowConsumedError(
            plan_id,
            outcome["basis"].requested_target_total or 0,
            outcome["basis"].consumed_total,
            receipt=receipt,
        )

    if dry_run:
        return build_reduction_receipt(
            plan_id=plan_id,
            request_ts=request_ts,
            operator=operator,
            status=REDUCTION_STATUS_DRY_RUN,
            expected_version=expected_version,
            version_before=version_before,
            version_after=version_before + 1,
            outcome=outcome,
        )

    version_after = version_before + 1
    receipt = build_reduction_receipt(
        plan_id=plan_id,
        request_ts=request_ts,
        operator=operator,
        status=REDUCTION_STATUS_APPLIED,
        expected_version=expected_version,
        version_before=version_before,
        version_after=version_after,
        outcome=outcome,
    )
    tier_updates = [
        {
            "bucket_key": t.bucket_key,
            "allocated_slots": t.allocated_after,
            "remaining_slots": t.remaining_after,
        }
        for t in outcome["tier_results"]
    ]
    try:
        db.apply_quota_reduction_cas(
            plan_id=plan_id,
            expected_version=expected_version,
            version_before=version_before,
            version_after=version_after,
            tier_updates=tier_updates,
            receipt=receipt.to_dict(),
            request_ts=request_ts,
            operator=operator,
            status=receipt.status,
            policy_mode=mode,
            requested_target_total=outcome["basis"].requested_target_total,
            reduce_by=outcome["basis"].reduce_by,
            consumed_floor_total=outcome["basis"].consumed_total,
            effective_target_total=outcome["basis"].effective_target_total,
            floor_triggered=outcome["floor_triggered"],
            receipt_id=receipt.receipt_id,
        )
    except OptimisticVersionConflict as exc:
        raise StalePlanVersionError(plan_id, exc.expected_version, exc.current_version) from exc

    # Re-read to prove the persisted ledger matches the receipt exactly.
    persisted = db.fetch_quota_ledger(plan_id)
    persisted_by_key = {str(r["bucket_key"]): r for r in persisted}
    for t in receipt.tier_results:
        row = persisted_by_key.get(t.bucket_key)
        if row is None:
            raise BudgetReductionError(f"Reduction lost tier row: {t.bucket_key}")
        if (
            int(row["allocated_slots"]) != t.allocated_after
            or int(row["consumed_slots"]) != t.consumed_after
            or int(row["remaining_slots"]) != t.remaining_after
            or int(row["quota_version"]) != version_after
        ):
            raise BudgetReductionError(
                f"Post-reduction verification failed for tier {t.bucket_key}: "
                f"persisted={dict(row)} receipt={t.to_dict()}"
            )
    return receipt
