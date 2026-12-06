"""Unit tests for M6 newcomer_slot_booster covering  Largest Remainder conservation."""

from __future__ import annotations

import unittest

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.host_window_limiter.contracts import HostEligibilityDecision
from live_room_rerank.newcomer_slot_booster.contracts import (
    NewcomerBoosterConfig,
    NewcomerQuotaBucket,
)
from live_room_rerank.newcomer_slot_booster.service import NewcomerSlotBoosterService


def _make_decision(
    room_id: str,
    score: float = 0.7,
    eligible: bool = True,
    is_newcomer: bool = True,
    tier: str = "tier_seed",
) -> HostEligibilityDecision:
    return HostEligibilityDecision(
        room_id=room_id,
        host_id=f"host_{room_id}",
        category="beauty",
        subcategory="serum",
        channel="live_tab",
        decayed_score=score,
        window_start_ts=1764836400,
        window_end_ts=1764840000,
        exposures_in_window=0,
        last_exposed_ts=None,
        eligible=eligible,
        reject_reason="ok" if eligible else "cooldown_active",
        is_newcomer=is_newcomer,
        newcomer_tier=tier,
        relevance_label=1,
        freshness_epoch_version=1,
    )


class TestNewcomerSlotBooster(unittest.TestCase):
    def setUp(self) -> None:
        self.db = LiveSlateDatabase(":memory:")
        self.config = NewcomerBoosterConfig(
            default_reserved_slots=5,
            newcomer_boost_bonus=0.20,
            min_newcomer_score=0.20,
        )
        self.service = NewcomerSlotBoosterService(config=self.config, db=self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_largest_remainder_exact_conservation_with_equal_fractional_weights(self) -> None:
        """10 slots split equally 1:1:1 must sum to exactly 10 (no rounding drift)."""
        buckets = [
            NewcomerQuotaBucket("tier_a", weight=1.0),
            NewcomerQuotaBucket("tier_b", weight=1.0),
            NewcomerQuotaBucket("tier_c", weight=1.0),
        ]
        preview = self.service.preview_hamilton_apportionment(buckets, total_slots=10)
        self.assertEqual(preview["sum_allocated"], 10)
        allocs = sorted(item["allocated_slots"] for item in preview["allocations"])
        self.assertEqual(allocs, [3, 3, 4])

    def test_largest_remainder_respects_remainders_and_caps(self) -> None:
        """Hamilton method prioritizes higher fractional remainders and obeys max_slots."""
        buckets = [
            NewcomerQuotaBucket("tier_seed", weight=0.46, min_slots=1, max_slots=2),
            NewcomerQuotaBucket("tier_growth", weight=0.34, min_slots=0, max_slots=3),
            NewcomerQuotaBucket("tier_local", weight=0.20, min_slots=0, max_slots=3),
        ]
        preview = self.service.preview_hamilton_apportionment(buckets, total_slots=6)
        by_key = {item["bucket_key"]: item["allocated_slots"] for item in preview["allocations"]}
        self.assertEqual(sum(by_key.values()), 6)
        self.assertLessEqual(by_key["tier_seed"], 2)

    def test_quota_decrement_and_overrun_protection_in_sqlite_wal(self) -> None:
        buckets = [
            NewcomerQuotaBucket("tier_seed", weight=0.5),
            NewcomerQuotaBucket("tier_growth", weight=0.5),
        ]
        decisions = [
            _make_decision("r1", score=0.75, tier="tier_seed"),
            _make_decision("r2", score=0.72, tier="tier_growth"),
        ]
        plan = self.service.allocate_and_boost(
            plan_id="plan_dec_1",
            decisions=decisions,
            buckets=buckets,
            request_ts=1764840000,
            total_reserved_slots=4,
        )
        self.assertTrue(plan.conservation_exact)
        self.assertEqual(plan.remaining_by_bucket, {"tier_seed": 2, "tier_growth": 2})

        receipt = self.service.commit_quota_usage("plan_dec_1", {"tier_seed": 1}, 1764840000)
        self.assertTrue(receipt.conservation_ok)
        self.assertEqual(receipt.total_allocated, 4)
        self.assertEqual(receipt.total_consumed, 1)
        self.assertEqual(receipt.total_remaining, 3)

        # Attempting to consume more than remaining slots must fail cleanly.
        with self.assertRaises(ValueError):
            self.service.commit_quota_usage("plan_dec_1", {"tier_seed": 2}, 1764840010)

    def test_ineligible_and_low_score_newcomers_do_not_receive_boost(self) -> None:
        buckets = [NewcomerQuotaBucket("tier_seed", weight=1.0)]
        decisions = [
            _make_decision("r_good", score=0.60, eligible=True, is_newcomer=True, tier="tier_seed"),
            _make_decision("r_low", score=0.10, eligible=True, is_newcomer=True, tier="tier_seed"),
            _make_decision("r_blocked", score=0.90, eligible=False, is_newcomer=True, tier="tier_seed"),
            _make_decision("r_vet", score=0.80, eligible=True, is_newcomer=False, tier="standard"),
        ]
        plan = self.service.allocate_and_boost("plan_filter", decisions, buckets, 1764840000, 2)
        by_id = {c.room_id: c for c in plan.candidates}
        self.assertNotIn("r_blocked", by_id)
        self.assertTrue(by_id["r_good"].reserved_slot_eligible)
        self.assertEqual(by_id["r_good"].newcomer_boost, 0.20)
        self.assertFalse(by_id["r_low"].reserved_slot_eligible)
        self.assertEqual(by_id["r_low"].newcomer_boost, 0.0)
        self.assertFalse(by_id["r_vet"].reserved_slot_eligible)

    def test_quota_snapshot_reflects_persisted_usage(self) -> None:
        buckets = [NewcomerQuotaBucket("tier_local", weight=1.0)]
        self.service.allocate_and_boost("plan_snap", [], buckets, 1764840000, 3)
        self.service.commit_quota_usage("plan_snap", {"tier_local": 2}, 1764840005)
        snap = self.service.get_quota_snapshot("plan_snap")
        self.assertEqual(snap["total_allocated"], 3)
        self.assertEqual(snap["total_consumed"], 2)
        self.assertEqual(snap["total_remaining"], 1)

    def test_zero_total_slots_and_invalid_weights_handled(self) -> None:
        buckets = [NewcomerQuotaBucket("tier_a", weight=1.0)]
        zero_res = self.service.preview_hamilton_apportionment(buckets, total_slots=0)
        self.assertEqual(zero_res["sum_allocated"], 0)
        with self.assertRaises(ValueError):
            self.service.preview_hamilton_apportionment(
                [NewcomerQuotaBucket("bad", weight=-1.0)], total_slots=2
            )


if __name__ == "__main__":
    unittest.main()
