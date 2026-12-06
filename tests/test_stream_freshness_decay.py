"""Unit tests for M3 stream_freshness_decay covering half-life curve, SQLite WAL, and ."""

from __future__ import annotations

import unittest

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.gmv_watch_ranker.contracts import RankedRoomCandidate
from live_room_rerank.stream_freshness_decay.contracts import (
    DealFeedbackEvent,
    FreshnessPolicy,
)
from live_room_rerank.stream_freshness_decay.service import StreamFreshnessDecayService


def _make_ranked(room_id: str, stream_start_ts: int, fused_score: float = 0.8) -> RankedRoomCandidate:
    return RankedRoomCandidate(
        room_id=room_id,
        host_id=f"host_{room_id}",
        category="snacks",
        subcategory="nuts",
        channel="live_tab",
        click_prob=0.7,
        watch_score=0.75,
        gmv_score=0.85,
        stabilized_logit=0.5,
        fused_score=fused_score,
        batch_softmax_share=0.5,
        z_features={"click_logit": 0.5},
        is_newcomer=False,
        newcomer_tier="standard",
        stream_start_ts=stream_start_ts,
        relevance_label=1,
    )


class TestStreamFreshnessDecay(unittest.TestCase):
    def setUp(self) -> None:
        self.db = LiveSlateDatabase(":memory:")
        self.policy = FreshnessPolicy(
            half_life_minutes=60.0,
            warmup_grace_minutes=10.0,
            warmup_boost=1.10,
            min_decay_floor=0.25,
            momentum_window_seconds=900,
        )
        self.service = StreamFreshnessDecayService(policy=self.policy, db=self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_future_deal_events_are_strictly_blocked(self) -> None:
        """deal events with event_ts > request_ts must never inflate decayed_score."""
        req_ts = 1764840000
        room = _make_ranked("rm_causal", stream_start_ts=req_ts - 600, fused_score=0.8)
        past_events = [
            DealFeedbackEvent("ev_past", "rm_causal", req_ts - 120, 500.0, "order"),
        ]
        future_events = past_events + [
            DealFeedbackEvent("ev_future_1", "rm_causal", req_ts + 1, 999999.0, "order"),
            DealFeedbackEvent("ev_future_2", "rm_causal", req_ts + 300, 500000.0, "order"),
        ]
        res_clean = self.service.apply_freshness_decay([room], past_events, req_ts)
        res_leaked = self.service.apply_freshness_decay([room], future_events, req_ts)

        self.assertEqual(res_clean.candidates[0].decayed_score, res_leaked.candidates[0].decayed_score)
        self.assertEqual(res_leaked.total_leaked_future_events, 2)
        self.assertIn("ev_future_1", res_leaked.leaked_event_ids)
        self.assertIn("ev_future_2", res_leaked.leaked_event_ids)

    def test_future_stream_start_timestamp_flagged_and_neutralized(self) -> None:
        """stream_start_ts > request_ts is treated as future anomaly with floor factor."""
        req_ts = 1764840000
        future_room = _make_ranked("rm_clock_skew", stream_start_ts=req_ts + 600, fused_score=0.9)
        res = self.service.apply_freshness_decay([future_room], [], req_ts)
        cand = res.candidates[0]
        self.assertEqual(cand.freshness_factor, self.policy.min_decay_floor)
        self.assertEqual(cand.momentum_bonus, 0.0)
        self.assertEqual(cand.leaked_future_events, 1)

    def test_half_life_decay_monotonic_after_warmup_grace(self) -> None:
        start_ts = 1764800000
        # 0m (warmup), 10m (grace end), 70m (1 half-life), 130m (2 half-lives), 400m (floor)
        samples = [start_ts, start_ts + 600, start_ts + 4200, start_ts + 7800, start_ts + 24000]
        curve = self.service.preview_decay_curve(start_ts, samples)
        factors = [row["freshness_factor"] for row in curve]
        self.assertAlmostEqual(factors[0], 1.10, places=4)
        self.assertAlmostEqual(factors[1], 1.00, places=4)
        self.assertAlmostEqual(factors[2], 0.50, places=4)
        self.assertAlmostEqual(factors[3], 0.25, places=4)
        self.assertEqual(factors[4], self.policy.min_decay_floor)

    def test_freshness_epochs_persisted_and_version_increments_in_sqlite_wal(self) -> None:
        req_ts = 1764840000
        room = _make_ranked("rm_persist", stream_start_ts=req_ts - 1800, fused_score=0.75)
        first = self.service.apply_freshness_decay([room], [], req_ts)
        second = self.service.apply_freshness_decay([room], [], req_ts + 300)
        self.assertEqual(first.max_epoch_version, 1)
        self.assertEqual(second.max_epoch_version, 2)
        rows = self.service.load_freshness_epochs(["rm_persist"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["epoch_version"], 2)

    def test_past_momentum_events_boost_active_room(self) -> None:
        req_ts = 1764840000
        room = _make_ranked("rm_hot", stream_start_ts=req_ts - 900, fused_score=0.7)
        no_ev = self.service.apply_freshness_decay([room], [], req_ts)
        with_ev = self.service.apply_freshness_decay(
            [room],
            [DealFeedbackEvent("d1", "rm_hot", req_ts - 30, 1200.0, "order")],
            req_ts,
        )
        self.assertGreater(with_ev.candidates[0].decayed_score, no_ev.candidates[0].decayed_score)
        self.assertGreater(with_ev.candidates[0].momentum_bonus, 0.0)

    def test_audit_temporal_leakage_separates_valid_expired_and_future(self) -> None:
        req_ts = 1764840000
        events = [
            DealFeedbackEvent("old", "rm_a", req_ts - 2000, 100.0),
            DealFeedbackEvent("exact_now", "rm_a", req_ts, 200.0),
            DealFeedbackEvent("future", "rm_a", req_ts + 5, 300.0),
        ]
        audit = self.service.audit_temporal_leakage(events, req_ts, req_ts - 3600)
        self.assertEqual(audit["valid_event_ids"], ["exact_now"])
        self.assertEqual(audit["leaked_event_ids"], ["future"])


if __name__ == "__main__":
    unittest.main()
