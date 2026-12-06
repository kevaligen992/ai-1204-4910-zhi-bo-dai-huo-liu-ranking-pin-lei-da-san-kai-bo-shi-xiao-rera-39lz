"""Unit tests for M7 live_slate_ledger covering cross-module propagation, conservation, and replay."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.live_slate_ledger.contracts import SlatePipelineInput
from live_room_rerank.live_slate_ledger.service import LiveSlateLedgerService
from live_room_rerank.newcomer_slot_booster.contracts import NewcomerQuotaBucket
from live_room_rerank.position_ips_debiaser.contracts import RawRoomExposure
from live_room_rerank.stream_freshness_decay.contracts import DealFeedbackEvent


def _build_sample_input(request_id: str, request_ts: int, plan_id: str = "plan_m7") -> SlatePipelineInput:
    categories = ["beauty", "apparel", "snacks", "electronics", "home_living"]
    cands = []
    for idx in range(10):
        cat = categories[idx % len(categories)]
        is_new = idx in (1, 3, 6, 8)
        tier = "tier_seed" if idx in (1, 6) else ("tier_growth" if idx in (3, 8) else "standard")
        cands.append(
            RawRoomExposure(
                room_id=f"rm_m7_{idx:02d}",
                host_id=f"host_m7_{idx:02d}",
                category=cat,
                subcategory=f"sub_{idx % 3}",
                channel="live_tab" if idx % 2 == 0 else "homepage_card",
                exposure_position=(idx % 6) + 1,
                observed_propensity=max(0.2, 0.9 - idx * 0.06),
                raw_click_logit=1.6 - idx * 0.08,
                watch_seconds=210.0 - idx * 8.0,
                expected_gmv=4200.0 - idx * 250.0,
                interaction_rate=0.25 - idx * 0.01,
                is_newcomer=is_new,
                newcomer_tier=tier,
                stream_start_ts=request_ts - (idx + 1) * 300,
                relevance_label=2 if idx < 3 else (1 if idx < 6 else 0),
            )
        )
    events = (
        DealFeedbackEvent("ev_ok", "rm_m7_00", request_ts - 60, 800.0, "order"),
        DealFeedbackEvent("ev_future", "rm_m7_00", request_ts + 120, 99999.0, "order"),
    )
    buckets = (
        NewcomerQuotaBucket("tier_seed", weight=0.5),
        NewcomerQuotaBucket("tier_growth", weight=0.5),
    )
    return SlatePipelineInput(
        request_id=request_id,
        viewer_id="viewer_m7",
        request_ts=request_ts,
        plan_id=plan_id,
        candidates=tuple(cands),
        feedback_events=events,
        quota_buckets=buckets,
        total_reserved_slots=4,
        slate_size=6,
    )


class TestLiveSlateLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "ledger_test.sqlite3"
        self.ledger = LiveSlateLedgerService.from_db_path(db_path=self.db_path)

    def tearDown(self) -> None:
        self.ledger.db.close()
        self.tmp_dir.cleanup()

    def test_commit_reconciles_slot_and_quota_conservation(self) -> None:
        inp = _build_sample_input("r1", 1764840000)
        commit = self.ledger.execute_and_commit_slate(inp)
        self.assertTrue(commit.conservation.all_passed)
        self.assertTrue(commit.conservation.slot_count_match)
        self.assertTrue(commit.conservation.unique_hosts_in_slate)
        self.assertTrue(commit.conservation.quota_conservation_ok)
        self.assertEqual(commit.conservation.temporal_leak_blocked_count, 1)
        self.assertEqual(len(commit.slate.entries), 6)

    def test_cross_module_state_propagates_across_two_requests(self) -> None:
        """Verify M3 freshness epochs, M4 host windows, and M6 newcomer quotas evolve across calls."""
        first = self.ledger.execute_and_commit_slate(_build_sample_input("r1", 1764840000))
        second = self.ledger.execute_and_commit_slate(_build_sample_input("r2", 1764840200))

        # Freshness epochs incremented from 1 to 2
        self.assertEqual(first.freshness_epoch_max, 1)
        self.assertEqual(second.freshness_epoch_max, 2)
        # Host exposure windows incremented and first slate's hosts are in cooldown on second pull
        self.assertGreater(second.host_window_version, first.host_window_version)
        self.assertGreater(second.conservation.host_window_blocked_count, 0)
        first_hosts = {e.host_id for e in first.slate.entries}
        second_hosts = {e.host_id for e in second.slate.entries}
        self.assertEqual(first_hosts & second_hosts, set())
        # Quota consumed strictly increased or stayed conserved
        self.assertGreaterEqual(
            second.quota_receipt.total_consumed,
            first.quota_receipt.total_consumed,
        )
        self.assertTrue(second.quota_receipt.conservation_ok)

    def test_replay_verifies_sha256_digest_integrity(self) -> None:
        commit = self.ledger.execute_and_commit_slate(_build_sample_input("r_rep", 1764840000))
        replay = self.ledger.replay_and_audit(commit.slate_id)
        self.assertTrue(replay.found)
        self.assertTrue(replay.digest_match)
        self.assertTrue(replay.conservation_passed)
        self.assertEqual(replay.stored_digest, commit.digest_sha256)

    def test_replay_detects_tampered_persisted_payload(self) -> None:
        commit = self.ledger.execute_and_commit_slate(_build_sample_input("r_tamp", 1764840000))
        with self.ledger.db.transaction() as conn:
            conn.execute(
                "UPDATE slate_commit_records SET digest_sha256 = ? WHERE slate_id = ?",
                ("0" * 64, commit.slate_id),
            )
        replay = self.ledger.replay_and_audit(commit.slate_id)
        self.assertTrue(replay.found)
        self.assertFalse(replay.digest_match)

    def test_atomic_json_export_writes_valid_bundle(self) -> None:
        commit = self.ledger.execute_and_commit_slate(_build_sample_input("r_exp", 1764840000))
        export_file = Path(self.tmp_dir.name) / "exports" / f"{commit.slate_id}.json"
        written = self.ledger.export_audit_snapshot(commit.slate_id, export_file)
        self.assertTrue(written.is_file())
        parsed = json.loads(written.read_text(encoding="utf-8"))
        self.assertEqual(parsed["slate_id"], commit.slate_id)
        self.assertTrue(parsed["replay_audit"]["digest_match"])

    def test_list_recent_commits_and_missing_slate_handling(self) -> None:
        c1 = self.ledger.execute_and_commit_slate(_build_sample_input("r_a", 1764840000))
        c2 = self.ledger.execute_and_commit_slate(_build_sample_input("r_b", 1764840800))
        listed = self.ledger.list_recent_commits(limit=10)
        self.assertEqual(len(listed), 2)
        self.assertEqual(listed[0]["slate_id"], c2.slate_id)
        self.assertEqual(listed[1]["slate_id"], c1.slate_id)
        missing = self.ledger.replay_and_audit("nonexistent-slate")
        self.assertFalse(missing.found)


if __name__ == "__main__":
    unittest.main()
