"""Largest Remainder (Hamilton) conservative newcomer quota allocator and SQLite WAL ledger."""

from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.host_window_limiter.contracts import HostEligibilityDecision

from .contracts import (
    BoostedRoomCandidate,
    NewcomerBoosterConfig,
    NewcomerQuotaBucket,
    QuotaAllocationEntry,
    QuotaAllocationPlan,
    QuotaDecrementReceipt,
)


def apportion_largest_remainder(
    buckets: list[NewcomerQuotaBucket],
    total_slots: int,
) -> list[tuple[NewcomerQuotaBucket, Decimal, int, Decimal, int]]:
    """Conservative integer slot allocation using Largest Remainder Method.

    Guarantees sum(allocated_slots) == effective_total with exact Decimal arithmetic
    and deterministic tie-breaking by (-remainder, -weight, bucket_key).
    """
    if total_slots < 0:
        raise ValueError("total_slots must be >= 0")
    if not buckets:
        return []

    seen_keys: set[str] = set()
    for b in buckets:
        if b.bucket_key in seen_keys:
            raise ValueError(f"Duplicate newcomer quota bucket: {b.bucket_key}")
        seen_keys.add(b.bucket_key)
        if b.weight < 0.0:
            raise ValueError(f"Bucket weight cannot be negative: {b.bucket_key}")
        if b.min_slots < 0:
            raise ValueError(f"Bucket min_slots cannot be negative: {b.bucket_key}")
        if b.max_slots is not None and b.max_slots < b.min_slots:
            raise ValueError(f"Bucket max_slots < min_slots: {b.bucket_key}")

    total_weight = sum((Decimal(str(b.weight)) for b in buckets), Decimal("0"))
    if total_weight <= 0:
        raise ValueError("Sum of newcomer bucket weights must be positive")

    # Enforce feasibility against explicit max_slots caps if provided.
    if all(b.max_slots is not None for b in buckets):
        capacity = sum(int(b.max_slots) for b in buckets if b.max_slots is not None)
        effective_total = min(total_slots, capacity)
    else:
        effective_total = total_slots

    min_sum = sum(b.min_slots for b in buckets)
    if min_sum > effective_total:
        raise ValueError(
            f"Sum of bucket min_slots ({min_sum}) exceeds effective total slots ({effective_total})"
        )

    exact_map: dict[str, Decimal] = {}
    floor_map: dict[str, int] = {}
    rem_map: dict[str, Decimal] = {}
    alloc_map: dict[str, int] = {}

    for b in buckets:
        exact = Decimal(effective_total) * Decimal(str(b.weight)) / total_weight
        base_floor = int(exact.to_integral_value(rounding=ROUND_FLOOR))
        capped_floor = max(b.min_slots, base_floor)
        if b.max_slots is not None:
            capped_floor = min(b.max_slots, capped_floor)
        exact_map[b.bucket_key] = exact
        floor_map[b.bucket_key] = base_floor
        rem_map[b.bucket_key] = exact - Decimal(base_floor)
        alloc_map[b.bucket_key] = capped_floor

    # If min_slots pushed sum above effective_total (should not happen due to min_sum check),
    # or floors exceed effective_total because of min_slots, trim unconstrained entries safely.
    while sum(alloc_map.values()) > effective_total:
        reducible = [
            b for b in buckets if alloc_map[b.bucket_key] > b.min_slots
        ]
        if not reducible:
            break
        reducible.sort(key=lambda b: (rem_map[b.bucket_key], Decimal(str(b.weight)), b.bucket_key))
        alloc_map[reducible[0].bucket_key] -= 1

    # Distribute leftover slots strictly by largest remainder (with cap awareness).
    leftover = effective_total - sum(alloc_map.values())
    ranked_for_remainder = sorted(
        buckets,
        key=lambda b: (-rem_map[b.bucket_key], -Decimal(str(b.weight)), b.bucket_key),
    )
    while leftover > 0:
        progressed = False
        for b in ranked_for_remainder:
            if leftover <= 0:
                break
            if b.max_slots is not None and alloc_map[b.bucket_key] >= b.max_slots:
                continue
            alloc_map[b.bucket_key] += 1
            leftover -= 1
            progressed = True
        if not progressed:
            break

    results: list[tuple[NewcomerQuotaBucket, Decimal, int, Decimal, int]] = []
    for b in buckets:
        results.append(
            (
                b,
                exact_map[b.bucket_key],
                floor_map[b.bucket_key],
                rem_map[b.bucket_key],
                alloc_map[b.bucket_key],
            )
        )
    return results


def build_newcomer_allocation_and_boost(
    plan_id: str,
    decisions: list[HostEligibilityDecision],
    buckets: list[NewcomerQuotaBucket],
    total_reserved_slots: int,
    config: NewcomerBoosterConfig,
    request_ts: int,
    db: LiveSlateDatabase | None = None,
) -> QuotaAllocationPlan:
    """Allocate newcomer slots, sync with SQLite WAL, and boost eligible newcomers."""
    config.validate()
    apportioned = apportion_largest_remainder(buckets, total_reserved_slots)
    alloc_dict = {b.bucket_key: alloc for b, _, _, _, alloc in apportioned}

    quota_version = 1
    ledger_by_key: dict[str, dict[str, int]] = {}
    if db is not None and alloc_dict:
        quota_version = db.save_quota_plan(plan_id, alloc_dict, updated_at=request_ts)
        for row in db.fetch_quota_ledger(plan_id):
            ledger_by_key[str(row["bucket_key"])] = {
                "allocated_slots": int(row["allocated_slots"]),
                "consumed_slots": int(row["consumed_slots"]),
                "remaining_slots": int(row["remaining_slots"]),
            }

    entries: list[QuotaAllocationEntry] = []
    remaining_by_bucket: dict[str, int] = {}
    for b, exact, flr, rem, alloc in apportioned:
        led = ledger_by_key.get(b.bucket_key)
        consumed = led["consumed_slots"] if led else 0
        remaining = led["remaining_slots"] if led else alloc
        remaining_by_bucket[b.bucket_key] = remaining
        entries.append(
            QuotaAllocationEntry(
                bucket_key=b.bucket_key,
                weight=b.weight,
                exact_quota=round(float(exact), 6),
                floor_slots=flr,
                remainder=round(float(rem), 6),
                allocated_slots=alloc,
                consumed_slots=consumed,
                remaining_slots=remaining,
            )
        )

    boosted: list[BoostedRoomCandidate] = []
    for dec in decisions:
        if not dec.eligible:
            continue
        bucket_key = dec.newcomer_tier if dec.is_newcomer else "none"
        has_budget = dec.is_newcomer and remaining_by_bucket.get(bucket_key, 0) > 0
        meets_floor = dec.decayed_score >= config.min_newcomer_score
        reserved_eligible = bool(has_budget and meets_floor)
        boost = config.newcomer_boost_bonus if reserved_eligible else 0.0
        boosted.append(
            BoostedRoomCandidate(
                room_id=dec.room_id,
                host_id=dec.host_id,
                category=dec.category,
                subcategory=dec.subcategory,
                channel=dec.channel,
                decayed_score=dec.decayed_score,
                newcomer_boost=round(boost, 6),
                boosted_score=round(dec.decayed_score + boost, 8),
                is_newcomer=dec.is_newcomer,
                newcomer_tier=dec.newcomer_tier,
                quota_bucket=bucket_key,
                reserved_slot_eligible=reserved_eligible,
                relevance_label=dec.relevance_label,
                freshness_epoch_version=dec.freshness_epoch_version,
            )
        )

    boosted.sort(key=lambda c: (-c.boosted_score, c.room_id))
    sum_alloc = sum(e.allocated_slots for e in entries)
    expected_cap = (
        min(total_reserved_slots, sum(int(b.max_slots) for b in buckets if b.max_slots is not None))
        if buckets and all(b.max_slots is not None for b in buckets)
        else (total_reserved_slots if buckets else 0)
    )
    return QuotaAllocationPlan(
        plan_id=plan_id,
        total_reserved_slots=total_reserved_slots,
        sum_allocated_slots=sum_alloc,
        quota_version=quota_version,
        conservation_exact=(sum_alloc == expected_cap),
        entries=tuple(entries),
        candidates=tuple(boosted),
        remaining_by_bucket=remaining_by_bucket,
    )


def commit_newcomer_quota_decrement(
    plan_id: str,
    usage_by_bucket: dict[str, int],
    request_ts: int,
    db: LiveSlateDatabase,
) -> QuotaDecrementReceipt:
    """Decrement consumed newcomer quotas in SQLite WAL and verify slot conservation."""
    clean_usage = {k: int(v) for k, v in usage_by_bucket.items() if int(v) > 0}
    if clean_usage:
        version, snapshot = db.decrement_quota_buckets(
            plan_id=plan_id,
            usage_by_bucket=clean_usage,
            updated_at=request_ts,
        )
    else:
        rows = db.fetch_quota_ledger(plan_id)
        version = max((int(r["quota_version"]) for r in rows), default=0)
        snapshot = {
            str(r["bucket_key"]): {
                "allocated_slots": int(r["allocated_slots"]),
                "consumed_slots": int(r["consumed_slots"]),
                "remaining_slots": int(r["remaining_slots"]),
            }
            for r in rows
        }

    total_alloc = sum(v["allocated_slots"] for v in snapshot.values())
    total_consumed = sum(v["consumed_slots"] for v in snapshot.values())
    total_rem = sum(v["remaining_slots"] for v in snapshot.values())
    per_bucket_ok = all(
        v["allocated_slots"] == v["consumed_slots"] + v["remaining_slots"]
        and v["remaining_slots"] >= 0
        for v in snapshot.values()
    )
    return QuotaDecrementReceipt(
        plan_id=plan_id,
        quota_version=version,
        consumed_delta_by_bucket=clean_usage,
        ledger_snapshot=snapshot,
        total_allocated=total_alloc,
        total_consumed=total_consumed,
        total_remaining=total_rem,
        conservation_ok=(per_bucket_ok and total_alloc == total_consumed + total_rem),
    )
