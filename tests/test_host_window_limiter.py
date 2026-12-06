"""Unit tests for M4 host_window_limiter covering  [start, end) semantics and SQLite WAL."""

from __future__ import annotations

import unittest

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.host_window_limiter.contracts import (
    HostExposureEvent,
    WindowQuotaRule,
)
from live_room_rerank.host_window_limiter.service import HostWindowLimiterService
from live_room_rerank.stream_freshness_decay.contracts import DecayedRoomCandidate


def _make_decayed(room_id: str, host_id: str, score: float = 0.8) -> DecayedRoomCandidate:
    return DecayedRoomCandidate(
        room_id=room_id,
        host_id=host_id,
        category="apparel",
        subcategory="coat",
        channel="homepage_card",
        base_fused_score=score,
        stream_start_ts=1764830000,
        stream_age_minutes=20.0,
        freshness_factor=0.9,
        momentum_bonus=0.05,
        decayed_score=score,
        valid_deal_count=1,
        leaked_future_events=0,
        epoch_version=1,
        is_newcomer=False,
        newcomer_tier="standard",
        relevance_label=1,
    )


class TestHostWindowLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.db = LiveSlateDatabase(":memory:")
        self.rule = WindowQuotaRule(
            window_seconds=3600,
            max_exposures_per_window=2,
            cooldown_seconds=600,
        )
        self.service = HostWindowLimiterService(rule=self.rule, db=self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_half_open_window_start_inclusive_and_end_exclusive(self) -> None:
        """[window_start, window_end) includes exact window_start and excludes window_end."""
        req_ts = 1764840000
        win_start = req_ts - 3600
        cand = _make_decayed("rm_1", "host_boundary")
        history = [
            # Exact lower bound win_start -> INCLUDED in [win_start, req_ts)
            HostExposureEvent("host_boundary", "v1", "rm_1", win_start, "s1"),
            # Exact upper bound req_ts -> EXCLUDED from [win_start, req_ts)
            HostExposureEvent("host_boundary", "v1", "rm_1", req_ts, "s2"),
            # 1 second before lower bound -> EXCLUDED
            HostExposureEvent("host_boundary", "v1", "rm_1", win_start - 1, "s0"),
        ]
        summary = self.service.filter_eligible_rooms([cand], "v1", req_ts, external_history=history)
        dec = summary.decisions[0]
        self.assertEqual(dec.exposures_in_window, 1)
        self.assertTrue(dec.eligible)

    def test_aligned_slot_boundary_has_no_overlap_or_gap(self) -> None:
        """exact slot_end belongs strictly to the next half-open slot."""
        boundary = 1764838800  # multiple of 3600
        prev_info = self.service.classify_slot_boundary(boundary - 1)
        next_info = self.service.classify_slot_boundary(boundary)
        self.assertEqual(prev_info["slot_end"], next_info["slot_start"])
        self.assertTrue(next_info["contains_start"])
        self.assertFalse(next_info["contains_end"])

    def test_window_cap_blocks_host_after_max_exposures(self) -> None:
        req_ts = 1764840000
        cand = _make_decayed("rm_cap", "host_heavy")
        history = [
            HostExposureEvent("host_heavy", "v1", "rm_cap", req_ts - 2400, "s1"),
            HostExposureEvent("host_heavy", "v1", "rm_cap", req_ts - 1200, "s2"),
        ]
        summary = self.service.filter_eligible_rooms([cand], "v1", req_ts, external_history=history)
        self.assertEqual(summary.blocked_by_cap_count, 1)
        self.assertFalse(summary.decisions[0].eligible)
        self.assertEqual(summary.decisions[0].reject_reason, "window_cap_reached")

    def test_cooldown_blocks_recent_exposure_even_below_window_cap(self) -> None:
        req_ts = 1764840000
        cand = _make_decayed("rm_cool", "host_recent")
        history = [
            HostExposureEvent("host_recent", "v1", "rm_cool", req_ts - 300, "s1"),
        ]
        summary = self.service.filter_eligible_rooms([cand], "v1", req_ts, external_history=history)
        self.assertEqual(summary.blocked_by_cooldown_count, 1)
        self.assertFalse(summary.decisions[0].eligible)
        self.assertEqual(summary.decisions[0].reject_reason, "cooldown_active")

    def test_persisted_exposures_propagate_across_requests_in_sqlite_wal(self) -> None:
        req_ts = 1764840000
        ver = self.service.record_host_exposures(
            [HostExposureEvent("host_persisted", "v9", "rm_p1", req_ts - 1000, "slate_1")]
        )
        self.assertEqual(ver, 1)
        inspect = self.service.inspect_host_window("v9", "host_persisted", req_ts)
        self.assertEqual(inspect["exposures_in_window"], 1)
        self.assertEqual(inspect["remaining_allowance"], 1)

    def test_viewer_isolation_ensures_other_viewers_do_not_throttle_current_viewer(self) -> None:
        req_ts = 1764840000
        self.service.record_host_exposures(
            [
                HostExposureEvent("host_shared", "viewer_other", "rm_1", req_ts - 100, "s1"),
                HostExposureEvent("host_shared", "viewer_other", "rm_1", req_ts - 50, "s2"),
            ]
        )
        summary = self.service.filter_eligible_rooms(
            [_make_decayed("rm_1", "host_shared")],
            viewer_id="viewer_clean",
            request_ts=req_ts,
        )
        self.assertTrue(summary.decisions[0].eligible)
        self.assertEqual(summary.decisions[0].exposures_in_window, 0)


if __name__ == "__main__":
    unittest.main()
