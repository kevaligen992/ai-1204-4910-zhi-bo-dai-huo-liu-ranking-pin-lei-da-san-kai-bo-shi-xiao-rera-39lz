"""Tests for the operations console mid-live newcomer budget reduction feature.

Covers the settled reduction caliber (proportional redistribution vs consumed
floor), per-tier conservation and no-inversion invariants, plan version
optimistic CAS under sequential and concurrent rewrites, the strict reject
caliber, and the host frequency temporal guard for late/future exposures plus
both entries' conservation receipts and HTTP/CLI wiring.
"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from live_room_rerank import cli
from live_room_rerank.api import LiveRerankHttpApp
from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.host_window_limiter.contracts import (
    HostExposureEvent,
    WindowQuotaRule,
)
from live_room_rerank.host_window_limiter.service import HostWindowLimiterService
from live_room_rerank.newcomer_slot_booster.contracts import (
    REDUCTION_MODE_FLOOR_AT_CONSUMED,
    REDUCTION_MODE_REJECT_BELOW_CONSUMED,
    NewcomerQuotaBucket,
    ReductionTargetBelowConsumedError,
    StalePlanVersionError,
)
from live_room_rerank.newcomer_slot_booster.reduction import (
    canonical_receipt_digest,
    compute_reduction_outcome,
)
from live_room_rerank.ops import OpsConsoleService as AliasOpsConsoleService
from live_room_rerank.ops_console.service import OpsConsoleService
from live_room_rerank.stream_freshness_decay.contracts import DecayedRoomCandidate

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"
REQUEST_TS = 1764840000

SAMPLE_BUCKETS = [
    NewcomerQuotaBucket("tier_seed", weight=0.45, min_slots=1, max_slots=3),
    NewcomerQuotaBucket("tier_growth", weight=0.35, min_slots=1, max_slots=3),
    NewcomerQuotaBucket("tier_local", weight=0.20, min_slots=0, max_slots=2),
]


def _make_decayed(room_id: str, host_id: str, tier: str = "tier_seed", score: float = 0.8) -> DecayedRoomCandidate:
    return DecayedRoomCandidate(
        room_id=room_id,
        host_id=host_id,
        category="beauty",
        subcategory="serum",
        channel="live_tab",
        base_fused_score=score,
        stream_start_ts=REQUEST_TS - 1800,
        stream_age_minutes=20.0,
        freshness_factor=0.9,
        momentum_bonus=0.05,
        decayed_score=score,
        valid_deal_count=1,
        leaked_future_events=0,
        epoch_version=1,
        is_newcomer=True,
        newcomer_tier=tier,
        relevance_label=1,
    )


def _seed_plan(ops: OpsConsoleService, plan_id: str = "plan_test", total: int = 5,
               buckets=None, ts: int = REQUEST_TS) -> None:
    ops.booster.allocate_and_boost(
        plan_id=plan_id,
        decisions=[],
        buckets=list(buckets or SAMPLE_BUCKETS),
        request_ts=ts,
        total_reserved_slots=total,
    )


class TestReductionCaliberAndConservation(unittest.TestCase):
    def setUp(self) -> None:
        self.db = LiveSlateDatabase(":memory:")
        self.ops = OpsConsoleService(db=self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_normal_target_redistributes_by_original_weights_with_exact_conservation(self) -> None:
        _seed_plan(self.ops, "plan_normal", total=5)
        snap = self.ops.get_plan_snapshot("plan_normal")
        self.assertEqual(snap["plan_version"], 1)

        receipt = self.ops.reduce_plan_budget(
            plan_id="plan_normal",
            request_ts=REQUEST_TS + 100,
            target_total=3,
            expected_version=1,
            buckets=SAMPLE_BUCKETS,
            operator="tester",
        )
        d = receipt.to_dict()
        self.assertEqual(receipt.status, "applied")
        self.assertEqual(receipt.basis.rule_code, "TARGET_AT_OR_ABOVE_CONSUMED_FLOOR")
        self.assertFalse(receipt.basis.floor_triggered)
        self.assertTrue(receipt.conservation_ok)
        # 3 slots Hamilton on 0.45/0.35/0.20 -> [1,1,1].
        by_key = {t.bucket_key: t for t in receipt.tier_results}
        self.assertEqual(
            {k: by_key[k].allocated_after for k in by_key},
            {"tier_seed": 1, "tier_growth": 1, "tier_local": 1},
        )
        for t in receipt.tier_results:
            self.assertEqual(t.allocated_after, t.consumed_after + t.remaining_after)
            self.assertGreaterEqual(t.remaining_after, 0)
            self.assertTrue(t.conservation_ok)
        self.assertEqual(receipt.totals_after["total_allocated"], 3)
        self.assertEqual(
            receipt.totals_after["total_allocated"],
            receipt.totals_after["total_consumed"] + receipt.totals_after["total_remaining"],
        )
        self.assertTrue(all(d["conservation_checks"].values()))

        # Persisted ledger matches the receipt exactly.
        snap_after = self.ops.get_plan_snapshot("plan_normal")
        self.assertEqual(snap_after["plan_version"], 2)
        for row in snap_after["buckets"]:
            t = by_key[str(row["bucket_key"])]
            self.assertEqual(int(row["allocated_slots"]), t.allocated_after)
            self.assertEqual(int(row["consumed_slots"]), t.consumed_after)
            self.assertEqual(int(row["remaining_slots"]), t.remaining_after)
            self.assertEqual(int(row["quota_version"]), 2)

        # Audit order was persisted with the full receipt.
        orders = self.ops.list_plan_reduction_orders("plan_normal")
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0]["receipt_id"], receipt.receipt_id)
        stored = self.ops.get_plan_reduction_order(receipt.receipt_id)
        self.assertEqual(stored["receipt"]["digest_sha256"], receipt.digest_sha256)

        # Digest covers the canonical receipt content.
        content = {k: v for k, v in d.items() if k not in ("receipt_id", "digest_sha256")}
        self.assertEqual(canonical_receipt_digest(content), receipt.digest_sha256)

    def test_target_below_consumed_default_floor_clamps_to_consumed_and_stops_spend(self) -> None:
        _seed_plan(self.ops, "plan_floor", total=5)  # [seed2, growth2, local1]
        self.ops.booster.commit_quota_usage(
            "plan_floor", {"tier_seed": 1, "tier_growth": 1}, REQUEST_TS + 10
        )
        version = self.ops.get_plan_snapshot("plan_floor")["plan_version"]  # 2
        consumed_total = 2

        receipt = self.ops.reduce_plan_budget(
            plan_id="plan_floor",
            request_ts=REQUEST_TS + 20,
            target_total=1,  # below consumed total 2
            expected_version=version,
            buckets=SAMPLE_BUCKETS,
        )
        self.assertEqual(receipt.status, "applied")
        self.assertEqual(receipt.basis.rule_code, "TARGET_BELOW_CONSUMED_FLOOR_APPLIED")
        self.assertTrue(receipt.basis.floor_triggered)
        self.assertEqual(receipt.basis.requested_target_total, 1)
        self.assertEqual(receipt.basis.effective_target_total, consumed_total)
        self.assertEqual(receipt.version_before, 2)
        self.assertEqual(receipt.version_after, 3)
        self.assertTrue(receipt.conservation_ok)

        by_key = {t.bucket_key: t for t in receipt.tier_results}
        # Floor outcome: each tier allocation equals its consumed; remaining zero.
        self.assertEqual(by_key["tier_seed"].allocated_after, 1)
        self.assertEqual(by_key["tier_seed"].remaining_after, 0)
        self.assertEqual(by_key["tier_growth"].allocated_after, 1)
        self.assertEqual(by_key["tier_growth"].remaining_after, 0)
        self.assertEqual(by_key["tier_local"].allocated_after, 0)
        self.assertEqual(by_key["tier_local"].remaining_after, 0)
        self.assertEqual(receipt.totals_after, {
            "total_allocated": 2, "total_consumed": 2, "total_remaining": 0,
        })
        # Every tier is at its consumed floor and no inversion exists.
        self.assertTrue(all(t.allocated_after >= t.consumed_after for t in receipt.tier_results))
        self.assertTrue(all(t.remaining_after == 0 for t in receipt.tier_results))
        # The receipt explicitly discloses the ratio mix change caused by the floor.
        self.assertGreater(receipt.basis.max_ratio_shift, 0.0)
        self.assertIn("floor_at_consumed", receipt.basis.policy_mode)

        # After floor, no further quota decrement is possible (stop-loss took effect).
        with self.assertRaises(ValueError):
            self.ops.booster.commit_quota_usage("plan_floor", {"tier_seed": 1}, REQUEST_TS + 30)

    def test_reject_mode_refuses_below_consumed_and_keeps_books_untouched(self) -> None:
        buckets = [
            NewcomerQuotaBucket("tier_seed", 0.5, min_slots=1, max_slots=3),
            NewcomerQuotaBucket("tier_growth", 0.5, min_slots=1, max_slots=3),
        ]
        _seed_plan(self.ops, "plan_reject", total=3, buckets=buckets)
        self.ops.booster.commit_quota_usage("plan_reject", {"tier_seed": 1}, REQUEST_TS + 10)
        before = self.ops.get_plan_snapshot("plan_reject")
        before_rows = [(r["bucket_key"], r["allocated_slots"], r["consumed_slots"], r["remaining_slots"])
                       for r in before["buckets"]]

        with self.assertRaises(ReductionTargetBelowConsumedError) as ctx:
            self.ops.reduce_plan_budget(
                plan_id="plan_reject",
                request_ts=REQUEST_TS + 20,
                target_total=0,
                mode=REDUCTION_MODE_REJECT_BELOW_CONSUMED,
                buckets=buckets,
            )
        err = ctx.exception
        self.assertEqual(err.requested_target_total, 0)
        self.assertEqual(err.consumed_total, 1)
        self.assertIsNotNone(err.receipt)
        self.assertEqual(err.receipt.status, "rejected")
        self.assertTrue(err.receipt.conservation_ok)
        self.assertTrue(err.receipt.conservation_checks["rejected_without_rewrite"])

        after = self.ops.get_plan_snapshot("plan_reject")
        after_rows = [(r["bucket_key"], r["allocated_slots"], r["consumed_slots"], r["remaining_slots"])
                      for r in after["buckets"]]
        self.assertEqual(before_rows, after_rows)
        self.assertEqual(after["plan_version"], before["plan_version"])
        # No reduction audit order was written for the rejected command.
        self.assertEqual(self.ops.list_plan_reduction_orders("plan_reject"), [])

        # Dry-run under reject mode returns the rejection receipt without raising/writing.
        preview = self.ops.preview_plan_reduction(
            plan_id="plan_reject",
            request_ts=REQUEST_TS + 21,
            target_total=0,
            mode=REDUCTION_MODE_REJECT_BELOW_CONSUMED,
            buckets=buckets,
        )
        self.assertEqual(preview.status, "rejected")
        self.assertEqual(self.ops.get_plan_snapshot("plan_reject")["plan_version"], before["plan_version"])

    def test_dry_run_floor_mode_does_not_persist(self) -> None:
        _seed_plan(self.ops, "plan_preview", total=5)
        self.ops.booster.commit_quota_usage("plan_preview", {"tier_seed": 2}, REQUEST_TS + 10)
        version = self.ops.get_plan_snapshot("plan_preview")["plan_version"]
        preview = self.ops.preview_plan_reduction(
            plan_id="plan_preview",
            request_ts=REQUEST_TS + 20,
            target_total=1,
            expected_version=version,
            buckets=SAMPLE_BUCKETS,
        )
        self.assertEqual(preview.status, "dry_run")
        self.assertTrue(preview.conservation_ok)
        self.assertEqual(self.ops.get_plan_snapshot("plan_preview")["plan_version"], version)
        self.assertEqual(self.ops.list_plan_reduction_orders("plan_preview"), [])

    def test_reduce_by_delta_resolves_target(self) -> None:
        _seed_plan(self.ops, "plan_delta", total=5)
        receipt = self.ops.reduce_plan_budget(
            plan_id="plan_delta", request_ts=REQUEST_TS + 5, reduce_by=2, buckets=SAMPLE_BUCKETS
        )
        self.assertEqual(receipt.basis.requested_target_total, 3)
        self.assertEqual(receipt.totals_after["total_allocated"], 3)

    def test_invalid_orders_are_rejected(self) -> None:
        _seed_plan(self.ops, "plan_bad", total=2)
        with self.assertRaises(ValueError):
            self.ops.reduce_plan_budget("plan_bad", REQUEST_TS, target_total=1, reduce_by=1)
        with self.assertRaises(ValueError):
            self.ops.reduce_plan_budget("plan_bad", REQUEST_TS)
        with self.assertRaises(ValueError):
            self.ops.reduce_plan_budget("plan_bad", REQUEST_TS, target_total=-1)
        with self.assertRaises(ValueError):
            self.ops.reduce_plan_budget("plan_bad", REQUEST_TS, reduce_by=99)
        with self.assertRaises(KeyError):
            self.ops.reduce_plan_budget("missing_plan", REQUEST_TS, target_total=1)
        with self.assertRaises(ValueError):
            self.ops.reduce_plan_budget(
                "plan_bad", REQUEST_TS, target_total=1, mode="unknown_mode"
            )

    def test_max_slots_cap_makes_infeasible_target_fail_cleanly(self) -> None:
        # Ledger holds 3 slots for one tier whose policy cap is 1; a reduction
        # that still needs to place 3 slots under the cap must fail, not drift.
        self.db.save_quota_plan("plan_cap", {"tier_only": 3}, updated_at=REQUEST_TS)
        cap_buckets = [NewcomerQuotaBucket("tier_only", weight=1.0, max_slots=1)]
        with self.assertRaises(ValueError):
            self.ops.reduce_plan_budget(
                plan_id="plan_cap",
                request_ts=REQUEST_TS + 5,
                target_total=3,
                buckets=cap_buckets,
            )

    def test_pure_outcome_never_inverts_across_many_scenarios(self) -> None:
        scenarios = [
            # (allocations, consumed, target)
            ({"a": 4, "b": 3, "c": 3}, {"a": 0, "b": 0, "c": 0}, 5),
            ({"a": 4, "b": 3, "c": 3}, {"a": 2, "b": 1, "c": 0}, 2),   # target < consumed 3
            ({"a": 2, "b": 2}, {"a": 2, "b": 2}, 0),                  # target far below consumed 4
            ({"a": 5, "b": 1}, {"a": 4, "b": 1}, 3),                  # target below consumed 5
            ({"a": 3, "b": 3}, {"a": 1, "b": 1}, 4),                  # target >= consumed 2
        ]
        for idx, (alloc, consumed, target) in enumerate(scenarios):
            rows = [
                {
                    "bucket_key": k,
                    "allocated_slots": alloc[k],
                    "consumed_slots": consumed[k],
                    "remaining_slots": alloc[k] - consumed[k],
                    "quota_version": 1,
                    "updated_at": REQUEST_TS,
                }
                for k in sorted(alloc)
            ]
            buckets = [NewcomerQuotaBucket(k, weight=float(alloc[k])) for k in sorted(alloc)]
            outcome = compute_reduction_outcome(
                rows, buckets, target_total=target, mode=REDUCTION_MODE_FLOOR_AT_CONSUMED
            )
            self.assertTrue(outcome["conservation_ok"], msg=f"scenario {idx} checks={outcome['conservation_checks']}")
            for t in outcome["tier_results"]:
                self.assertGreaterEqual(t.remaining_after, 0, msg=f"scenario {idx} {t.bucket_key}")
                self.assertGreaterEqual(t.allocated_after, t.consumed_after)
                self.assertEqual(t.allocated_after, t.consumed_after + t.remaining_after)
            self.assertEqual(
                outcome["totals_after"]["total_allocated"],
                outcome["basis"].effective_target_total,
                msg=f"scenario {idx}",
            )


class TestOptimisticConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self.db = LiveSlateDatabase(":memory:")
        self.ops = OpsConsoleService(db=self.db)
        _seed_plan(self.ops, "plan_cas", total=6, buckets=[NewcomerQuotaBucket("tier_a", 1.0)])

    def tearDown(self) -> None:
        self.db.close()

    def test_stale_expected_version_cannot_overwrite_newer_version(self) -> None:
        v0 = self.ops.get_plan_snapshot("plan_cas")["plan_version"]
        first = self.ops.reduce_plan_budget(
            plan_id="plan_cas", request_ts=REQUEST_TS + 10, target_total=4, expected_version=v0
        )
        self.assertEqual(first.version_after, v0 + 1)

        # Second submission still cites the old version -> rejected, first result survives.
        with self.assertRaises(StalePlanVersionError) as ctx:
            self.ops.reduce_plan_budget(
                plan_id="plan_cas", request_ts=REQUEST_TS + 20, target_total=2, expected_version=v0
            )
        self.assertEqual(ctx.exception.current_version, v0 + 1)
        snap = self.ops.get_plan_snapshot("plan_cas")
        self.assertEqual(snap["plan_version"], v0 + 1)
        self.assertEqual(snap["buckets"][0]["allocated_slots"], 4)
        self.assertEqual(snap["buckets"][0]["remaining_slots"], 4)
        self.assertEqual(len(self.ops.list_plan_reduction_orders("plan_cas")), 1)

        # A submission citing the current version succeeds and advances again.
        second = self.ops.reduce_plan_budget(
            plan_id="plan_cas",
            request_ts=REQUEST_TS + 30,
            target_total=3,
            expected_version=first.version_after,
        )
        self.assertEqual(second.version_after, v0 + 2)
        self.assertEqual(self.ops.get_plan_snapshot("plan_cas")["buckets"][0]["allocated_slots"], 3)

    def test_concurrent_same_version_rewrites_on_file_db_exactly_one_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "concurrent_ops.sqlite3")
            seeder = OpsConsoleService.from_db_path(db_path)
            buckets = [NewcomerQuotaBucket("tier_race", weight=1.0)]
            seeder.booster.allocate_and_boost(
                plan_id="plan_race", decisions=[], buckets=buckets,
                request_ts=REQUEST_TS, total_reserved_slots=10,
            )
            version = seeder.get_plan_snapshot("plan_race")["plan_version"]
            self.assertEqual(version, 1)

            svc_a = OpsConsoleService.from_db_path(db_path)
            svc_b = OpsConsoleService.from_db_path(db_path)
            barrier = threading.Barrier(2)
            outcomes: list[tuple[str, Any]] = []
            lock = threading.Lock()

            def worker(svc: OpsConsoleService, target: int, tag: str) -> None:
                barrier.wait()
                try:
                    receipt = svc.reduce_plan_budget(
                        plan_id="plan_race",
                        request_ts=REQUEST_TS + (100 if tag == "a" else 200),
                        target_total=target,
                        expected_version=version,
                        buckets=buckets,
                    )
                    with lock:
                        outcomes.append(("applied", receipt.version_after, target))
                except StalePlanVersionError as exc:
                    with lock:
                        outcomes.append(("stale", exc.current_version, tag))
                except Exception as exc:  # pragma: no cover - failure diagnostics
                    with lock:
                        outcomes.append(("error", repr(exc), tag))

            threads = [
                threading.Thread(target=worker, args=(svc_a, 8, "a")),
                threading.Thread(target=worker, args=(svc_b, 6, "b")),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
            self.assertFalse(any(t.is_alive() for t in threads), "concurrent workers hung")

            applied = [o for o in outcomes if o[0] == "applied"]
            stale = [o for o in outcomes if o[0] == "stale"]
            errors = [o for o in outcomes if o[0] == "error"]
            self.assertEqual(errors, [], msg=f"unexpected worker errors: {errors}")
            self.assertEqual(len(applied), 1, msg=f"outcomes={outcomes}")
            self.assertEqual(len(stale), 1, msg=f"outcomes={outcomes}")

            winner_target = applied[0][2]
            final_ops = OpsConsoleService.from_db_path(db_path)
            snap = final_ops.get_plan_snapshot("plan_race")
            self.assertEqual(snap["plan_version"], 2)
            row = snap["buckets"][0]
            self.assertEqual(row["allocated_slots"], winner_target)
            self.assertEqual(row["consumed_slots"], 0)
            self.assertEqual(row["remaining_slots"], winner_target)
            orders = final_ops.list_plan_reduction_orders("plan_race", limit=10)
            self.assertEqual(len(orders), 1)
            self.assertEqual(orders[0]["version_after"], 2)


class TestHostFrequencyTemporalGuardAndReceipt(unittest.TestCase):
    def setUp(self) -> None:
        self.db = LiveSlateDatabase(":memory:")
        self.rule = WindowQuotaRule(window_seconds=3600, max_exposures_per_window=2, cooldown_seconds=0)
        self.limiter = HostWindowLimiterService(rule=self.rule, db=self.db)
        self.ops = OpsConsoleService(db=self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_future_dated_and_late_records_are_excluded_from_frequency(self) -> None:
        candidates = [
            _make_decayed("rm_growth", "h_growth", "tier_growth"),
            _make_decayed("rm_local", "h_local", "tier_local"),
            _make_decayed("rm_seed", "h_seed", "tier_seed"),
        ]
        records = [
            HostExposureEvent("h_growth", "v1", "rm_growth", REQUEST_TS - 500),
            HostExposureEvent("h_growth", "v1", "rm_growth", REQUEST_TS + 50),   # future
            HostExposureEvent("h_local", "v1", "rm_local", REQUEST_TS - 100),
            HostExposureEvent("h_local", "v1", "rm_local", REQUEST_TS - 200,
                              arrived_ts=REQUEST_TS + 500),                      # late arrival
            HostExposureEvent("h_seed", "v1", "rm_seed", REQUEST_TS - 2400),
            HostExposureEvent("h_seed", "v1", "rm_seed", REQUEST_TS - 1200),
            HostExposureEvent("h_seed", "v1", "rm_seed", REQUEST_TS + 100),        # future
        ]
        receipt = self.limiter.build_frequency_receipt(
            candidates=candidates, viewer_id="v1", request_ts=REQUEST_TS,
            exposure_records=records,
        )
        self.assertTrue(receipt.conservation_ok)
        totals = receipt.record_totals
        self.assertEqual(totals["submitted"], 7)
        self.assertEqual(totals["excluded_future_after_request"], 2)
        self.assertEqual(totals["excluded_late_arrival_after_request"], 1)
        self.assertEqual(totals["admitted_in_window"], 4)
        self.assertTrue(all(receipt.conservation_checks.values()))

        by_host = {d.host_id: d for d in receipt.decisions}
        # h_growth: only the one past record counts -> below cap -> eligible.
        self.assertEqual(by_host["h_growth"].exposures_in_window, 1)
        self.assertTrue(by_host["h_growth"].eligible)
        # h_local: the late-arriving record is excluded -> one counted -> eligible.
        self.assertEqual(by_host["h_local"].exposures_in_window, 1)
        self.assertTrue(by_host["h_local"].eligible)
        # h_seed: two valid past records reach cap; the future record is excluded.
        self.assertEqual(by_host["h_seed"].exposures_in_window, 2)
        self.assertFalse(by_host["h_seed"].eligible)
        self.assertEqual(by_host["h_seed"].reject_reason, "window_cap_reached")

        # Per-tier allocation/usage/remaining rows are all present and balanced.
        tiers = {t.tier_key: t for t in receipt.tier_results}
        self.assertEqual(set(tiers), {"tier_growth", "tier_local", "tier_seed"})
        self.assertTrue(all(t.conservation_ok for t in receipt.tier_results))
        seed_row = tiers["tier_seed"]
        self.assertEqual(seed_row.allocated_allowance, 2)
        self.assertEqual(seed_row.consumed_exposures, 2)
        self.assertEqual(seed_row.remaining_allowance, 0)
        self.assertEqual(seed_row.blocked_cap_count, 1)

        # Receipt is persisted and queryable.
        persisted = self.db.list_host_frequency_receipts("v1")
        self.assertEqual(len(persisted), 1)
        self.assertEqual(persisted[0]["receipt_id"], receipt.receipt_id)

    def test_summary_audit_counters_surface_excluded_records(self) -> None:
        summary = self.limiter.filter_eligible_rooms(
            [_make_decayed("rm_x", "h_x", "tier_seed")],
            viewer_id="v2",
            request_ts=REQUEST_TS,
            external_history=[
                HostExposureEvent("h_x", "v2", "rm_x", REQUEST_TS + 300),
                HostExposureEvent("h_x", "v2", "rm_x", REQUEST_TS - 10),
            ],
        )
        self.assertEqual(summary.excluded_future_count, 1)
        self.assertEqual(summary.excluded_late_count, 0)
        self.assertEqual(summary.decisions[0].exposures_in_window, 1)

    def test_tier_specific_caps_are_applied_per_tier(self) -> None:
        candidates = [_make_decayed("rm_t", "h_t", "tier_growth")]
        records = [HostExposureEvent("h_t", "v3", "rm_t", REQUEST_TS - 100)]
        # Default cap is 2; a tier rule tightening tier_growth to 1 blocks the host.
        receipt = self.limiter.build_frequency_receipt(
            candidates=candidates,
            viewer_id="v3",
            request_ts=REQUEST_TS,
            exposure_records=records,
            tier_rules={"tier_growth": {"max_exposures_per_window": 1, "cooldown_seconds": 0}},
            persist=False,
        )
        self.assertEqual(receipt.decisions[0].exposures_in_window, 1)
        self.assertFalse(receipt.decisions[0].eligible)
        self.assertEqual(receipt.decisions[0].reject_reason, "window_cap_reached")
        row = receipt.tier_results[0]
        self.assertEqual(row.allocated_allowance, 1)
        self.assertEqual(row.remaining_allowance, 0)

    def test_persisted_late_record_with_arrived_ts_is_excluded_across_requests(self) -> None:
        # Commit an exposure whose event time is in-window but whose arrival is after
        # the evaluation request; the SQLite column + admission guard must exclude it.
        self.limiter.record_host_exposures(
            [HostExposureEvent(
                "h_persist_late", "v4", "rm_pl", REQUEST_TS - 100,
                slate_id="s_late", arrived_ts=REQUEST_TS + 999,
            )]
        )
        receipt = self.limiter.build_frequency_receipt(
            candidates=[_make_decayed("rm_pl", "h_persist_late", "tier_local")],
            viewer_id="v4",
            request_ts=REQUEST_TS,
            persist=False,
        )
        self.assertEqual(receipt.record_totals["excluded_late_arrival_after_request"], 1)
        self.assertEqual(receipt.decisions[0].exposures_in_window, 0)
        self.assertTrue(receipt.decisions[0].eligible)

    def test_sample_frequency_request_file_matches_documented_expectations(self) -> None:
        payload = json.loads((SAMPLE_DIR / "ops_host_frequency_request.json").read_text(encoding="utf-8"))
        receipt_dict = self.ops.host_frequency_receipt(payload)
        self.assertTrue(receipt_dict["conservation_ok"])
        totals = receipt_dict["record_totals"]
        self.assertEqual(totals["submitted"], 8)
        self.assertEqual(totals["duplicate"], 1)
        self.assertEqual(totals["unique"], 7)
        self.assertEqual(totals["excluded_future_after_request"], 2)
        self.assertEqual(totals["excluded_late_arrival_after_request"], 1)
        by_tier = {t["tier_key"]: t for t in receipt_dict["tier_results"]}
        self.assertEqual(by_tier["tier_seed"]["blocked_cap_count"], 1)
        self.assertEqual(by_tier["tier_growth"]["eligible_count"], 1)
        self.assertEqual(by_tier["tier_local"]["eligible_count"], 1)


class TestOpsHttpAndCliWiring(unittest.TestCase):
    def test_http_plan_entry_receipt_preview_apply_and_conflict(self) -> None:
        app = LiveRerankHttpApp(db_path=":memory:")
        app.ops.booster.allocate_and_boost(
            plan_id="plan_http", decisions=[], buckets=SAMPLE_BUCKETS,
            request_ts=REQUEST_TS, total_reserved_slots=5,
        )
        buckets_payload = [b.to_dict() for b in SAMPLE_BUCKETS]

        preview_status, preview = app.dispatch(
            "POST", "/api/v1/ops/plan-reductions/preview",
            {"plan_id": "plan_http", "request_ts": REQUEST_TS + 5, "target_total": 3,
             "buckets": buckets_payload},
        )
        self.assertEqual(preview_status, 200)
        self.assertEqual(preview["status"], "dry_run")
        self.assertTrue(preview["conservation_ok"])

        status, body = app.dispatch(
            "POST", "/api/v1/ops/plan-reductions",
            {"plan_id": "plan_http", "request_ts": REQUEST_TS + 6, "target_total": 3,
             "expected_version": 1, "buckets": buckets_payload},
        )
        self.assertEqual(status, 200, msg=body)
        self.assertEqual(body["status"], "applied")
        self.assertEqual(body["version_before"], 1)
        self.assertEqual(body["version_after"], 2)
        self.assertTrue(body["conservation_ok"])
        self.assertEqual(len(body["tier_results"]), 3)

        # Stale rewrite -> 409 with the current version disclosed.
        conflict_status, conflict = app.dispatch(
            "POST", "/api/v1/ops/plan-reductions",
            {"plan_id": "plan_http", "request_ts": REQUEST_TS + 7, "target_total": 1,
             "expected_version": 1, "buckets": buckets_payload},
        )
        self.assertEqual(conflict_status, 409)
        self.assertEqual(conflict["error_code"], "stale_plan_version")
        self.assertEqual(conflict["current_version"], 2)

        orders_status, orders = app.dispatch("GET", "/api/v1/ops/plan-reductions/plan_http")
        self.assertEqual(orders_status, 200)
        self.assertEqual(orders["count"], 1)

        # Alias route carries plan id in the path.
        alias_status, alias_body = app.dispatch(
            "POST", "/api/v1/quota/plan_http/reduce",
            {"request_ts": REQUEST_TS + 8, "target_total": 2,
             "expected_version": 2, "buckets": buckets_payload},
        )
        self.assertEqual(alias_status, 200, msg=alias_body)
        self.assertEqual(alias_body["version_after"], 3)

        # Strict reject over HTTP -> 422 with embedded rejection receipt.
        app.ops.booster.allocate_and_boost(
            plan_id="plan_http_strict", decisions=[],
            buckets=[NewcomerQuotaBucket("tier_a", 1.0)], request_ts=REQUEST_TS, total_reserved_slots=2,
        )
        app.ops.booster.commit_quota_usage("plan_http_strict", {"tier_a": 2}, REQUEST_TS + 1)
        rej_status, rej_body = app.dispatch(
            "POST", "/api/v1/ops/plan-reductions",
            {"plan_id": "plan_http_strict", "request_ts": REQUEST_TS + 9, "target_total": 0,
             "mode": "reject_below_consumed",
             "buckets": [{"bucket_key": "tier_a", "weight": 1.0}]},
        )
        self.assertEqual(rej_status, 422)
        self.assertEqual(rej_body["error_code"], "reduction_target_below_consumed")
        self.assertIsNotNone(rej_body["receipt"])
        self.assertEqual(rej_body["receipt"]["status"], "rejected")

    def test_http_host_frequency_entry_excludes_late_and_future(self) -> None:
        app = LiveRerankHttpApp(db_path=":memory:")
        payload = json.loads((SAMPLE_DIR / "ops_host_frequency_request.json").read_text(encoding="utf-8"))
        status, body = app.dispatch("POST", "/api/v1/ops/host-frequency/receipt", payload)
        self.assertEqual(status, 200, msg=body)
        self.assertTrue(body["conservation_ok"])
        self.assertEqual(body["record_totals"]["excluded_future_after_request"], 2)
        self.assertEqual(body["record_totals"]["excluded_late_arrival_after_request"], 1)

        alias_status, alias_body = app.dispatch("POST", "/api/v1/host-window/receipt", payload)
        self.assertEqual(alias_status, 200)
        self.assertTrue(alias_body["conservation_ok"])

        list_status, list_body = app.dispatch(
            "GET", f"/api/v1/ops/host-frequency/receipts?viewer_id={payload['viewer_id']}"
        )
        self.assertEqual(list_status, 200)
        # Canonical and alias calls are content-addressed identical receipts -> one audit row.
        self.assertGreaterEqual(list_body["count"], 1)

    def test_routes_manifest_contains_ops_entries(self) -> None:
        app = LiveRerankHttpApp(db_path=":memory:")
        status, body = app.dispatch("GET", "/routes")
        self.assertEqual(status, 200)
        paths = {r["path"] for r in body["routes"]}
        for expected in (
            "/api/v1/ops/plan-reductions",
            "/api/v1/ops/reduce",
            "/api/v1/ops/plan-reductions/preview",
            "/api/v1/ops/host-frequency/receipt",
            "/api/v1/ops/host-frequency/check",
            "/api/v1/quota/<plan_id>/reduce",
            "/api/v1/host-window/receipt",
        ):
            self.assertIn(expected, paths)

        # Short alias routes dispatch to the same handlers.
        app.ops.booster.allocate_and_boost(
            plan_id="plan_alias_route", decisions=[],
            buckets=[NewcomerQuotaBucket("tier_a", 1.0)], request_ts=REQUEST_TS, total_reserved_slots=2,
        )
        st_a, body_a = app.dispatch(
            "POST", "/api/v1/ops/reduce",
            {"plan_id": "plan_alias_route", "request_ts": REQUEST_TS + 1, "target_total": 1},
        )
        self.assertEqual(st_a, 200, msg=body_a)
        self.assertTrue(body_a["conservation_ok"])
        st_b, body_b = app.dispatch(
            "POST", "/api/v1/ops/host-frequency/check",
            {"viewer_id": "v_alias", "request_ts": REQUEST_TS, "candidates": [], "exposures": []},
        )
        self.assertEqual(st_b, 200, msg=body_b)
        self.assertTrue(body_b["conservation_ok"])

    def test_cli_ops_demo_and_frequency_commands(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["ops-demo"])
        self.assertEqual(code, 0)
        demo = json.loads(buf.getvalue())
        self.assertEqual(demo["mode"], "ops-demo")
        floor = demo["plan_floor_reduction_receipt"]
        self.assertTrue(floor["conservation_ok"])
        self.assertEqual(floor["basis"]["rule_code"], "TARGET_BELOW_CONSUMED_FLOOR_APPLIED")
        self.assertTrue(demo["stale_submission"]["rejected"])
        self.assertEqual(demo["stale_submission"]["error_code"], "stale_plan_version")
        self.assertTrue(demo["strict_reject"]["rejected"])
        self.assertTrue(demo["host_frequency_receipt"]["conservation_ok"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            code2 = cli.main([
                "ops-frequency",
                "--input", str(SAMPLE_DIR / "ops_host_frequency_request.json"),
            ])
        self.assertEqual(code2, 0)
        freq = json.loads(buf2.getvalue())
        self.assertTrue(freq["conservation_ok"])
        self.assertEqual(freq["record_totals"]["excluded_future_after_request"], 2)

    def test_ops_alias_package_exposes_console(self) -> None:
        from live_room_rerank.ops import OperationsConsoleService as AliasOperationsConsole
        from live_room_rerank.ops_console import OperationsConsoleService as CanonicalOperations

        self.assertIs(AliasOpsConsoleService, OpsConsoleService)
        self.assertIs(AliasOperationsConsole, OpsConsoleService)
        self.assertIs(CanonicalOperations, OpsConsoleService)
        # Method aliases are bound to the same flexible entrypoint.
        db = LiveSlateDatabase(":memory:")
        try:
            ops = OpsConsoleService(db=db)
            self.assertTrue(callable(ops.reduce_budget))
            self.assertTrue(callable(ops.reduce_quota_plan))
            self.assertTrue(callable(ops.frequency_receipt))
            self.assertTrue(callable(ops.host_frequency_check))
        finally:
            db.close()

    def test_exposure_event_accepts_alternative_arrival_field_names(self) -> None:
        for field_name in ("arrived_ts", "arrival_ts", "arrive_ts", "ingested_at", "ingest_ts", "received_at"):
            ev = HostExposureEvent.from_dict({
                "host_id": "h", "viewer_id": "v", "room_id": "r",
                "exposed_ts": REQUEST_TS - 10, field_name: REQUEST_TS + 5,
            })
            self.assertEqual(ev.arrived_ts, REQUEST_TS + 5, msg=field_name)


if __name__ == "__main__":
    unittest.main()
