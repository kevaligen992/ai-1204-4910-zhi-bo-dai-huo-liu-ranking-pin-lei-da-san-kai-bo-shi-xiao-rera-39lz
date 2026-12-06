"""Unit tests for M2 gmv_watch_ranker covering , , and ."""

from __future__ import annotations

import math
import unittest

from live_room_rerank.gmv_watch_ranker.contracts import MultiTaskWeights
from live_room_rerank.gmv_watch_ranker.service import GmvWatchRankerService
from live_room_rerank.position_ips_debiaser.contracts import DebiasedRoomSignal


def _make_signal(
    room_id: str,
    click_logit: float = 1.0,
    watch_seconds: float = 180.0,
    gmv_signal: float = 3.2,
    interaction: float = 0.22,
    is_padding: bool = False,
    extra: dict[str, float] | None = None,
) -> DebiasedRoomSignal:
    return DebiasedRoomSignal(
        room_id=room_id,
        host_id=f"host_{room_id}",
        category="beauty",
        subcategory="serum",
        channel="live_tab",
        exposure_position=2,
        effective_propensity=0.65,
        ips_weight=1.538,
        snips_weight=1.0,
        raw_click_logit=click_logit,
        calibrated_click_logit=click_logit,
        watch_seconds=watch_seconds,
        expected_gmv=2500.0,
        calibrated_gmv_signal=gmv_signal,
        interaction_rate=interaction,
        position_bias_ratio=1.5,
        was_clipped=False,
        is_newcomer=False,
        newcomer_tier="standard",
        stream_start_ts=1764834000,
        relevance_label=1,
        is_padding=is_padding,
        extra_features=extra or {},
    )


class TestGmvWatchRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.service = GmvWatchRankerService(MultiTaskWeights())

    def test_extreme_logits_logsumexp_softmax_sigmoid_no_overflow(self) -> None:
        """extreme logits (+400, -400, +1000) must yield finite scores without overflow."""
        dist = self.service.compute_stable_distribution([400.0, -400.0, 0.0, 399.5])
        self.assertTrue(math.isfinite(dist["logsumexp"]))
        self.assertAlmostEqual(sum(dist["softmax"]), 1.0, places=9)
        for p in dist["softmax"]:
            self.assertTrue(math.isfinite(p))
            self.assertGreaterEqual(p, 0.0)
        for sig in dist["sigmoids"]:
            self.assertTrue(math.isfinite(sig))
            self.assertGreaterEqual(sig, 0.0)
            self.assertLessEqual(sig, 1.0)

        extreme_batch = [
            _make_signal("pos_400", click_logit=400.0, gmv_signal=18.0),
            _make_signal("neg_400", click_logit=-400.0, gmv_signal=0.1),
        ]
        res = self.service.score_candidates(extreme_batch)
        self.assertEqual(len(res.candidates), 2)
        self.assertGreater(res.candidates[0].fused_score, res.candidates[1].fused_score)
        for cand in res.candidates:
            self.assertTrue(math.isfinite(cand.fused_score))
            self.assertTrue(math.isfinite(cand.click_prob))

    def test_welford_large_offset_avoids_catastrophic_cancellation(self) -> None:
        """Welford algorithm computes positive exact variance on 1e9 + delta values."""
        offset_vals = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0]
        stats, z_vals = self.service.standardize_column("large_offset_gmv", offset_vals)
        self.assertFalse(stats.is_constant)
        self.assertAlmostEqual(stats.variance, 1.25, places=6)
        self.assertAlmostEqual(stats.std, math.sqrt(1.25), places=6)
        self.assertAlmostEqual(sum(z_vals), 0.0, places=6)
        self.assertLess(z_vals[0], z_vals[-1])

    def test_constant_variance_feature_returns_zero_without_nan(self) -> None:
        """zero-variance constant feature must return safe 0.0 z-scores."""
        const_vals = [42.25, 42.25, 42.25, 42.25]
        stats, z_vals = self.service.standardize_column("flat_metric", const_vals)
        self.assertTrue(stats.is_constant)
        self.assertEqual(stats.std, 0.0)
        self.assertEqual(z_vals, [0.0, 0.0, 0.0, 0.0])

    def test_single_vs_padded_batch_invariance(self) -> None:
        """scoring target alone (batch=1) equals scoring inside padded batch=6 bit-for-bit."""
        target = _make_signal("anchor_room", click_logit=1.45, watch_seconds=215.0, gmv_signal=4.1)
        full_batch = [
            _make_signal("other_1", click_logit=400.0, watch_seconds=600.0, gmv_signal=9.5),
            target,
            _make_signal("other_2", click_logit=-400.0, watch_seconds=5.0, gmv_signal=0.2),
            _make_signal("other_3", click_logit=0.2, watch_seconds=120.0, gmv_signal=2.0),
            _make_signal("pad_1", click_logit=999.0, watch_seconds=0.0, gmv_signal=0.0, is_padding=True),
            _make_signal("pad_2", click_logit=-999.0, watch_seconds=0.0, gmv_signal=0.0, is_padding=True),
        ]
        report = self.service.verify_batch_invariance(target=target, full_batch=full_batch)
        self.assertTrue(report.is_invariant)
        self.assertEqual(report.abs_diff, 0.0)
        self.assertEqual(report.active_batch_size, 4)
        self.assertEqual(report.padded_batch_size, 6)

    def test_reordered_batch_produces_identical_item_scores(self) -> None:
        """permuting batch order must not change any room's fused_score."""
        items = [
            _make_signal("rm_a", click_logit=0.8, watch_seconds=120.0, gmv_signal=2.1),
            _make_signal("rm_b", click_logit=1.9, watch_seconds=300.0, gmv_signal=4.8),
            _make_signal("rm_c", click_logit=-0.4, watch_seconds=70.0, gmv_signal=1.3),
        ]
        fwd = {c.room_id: c.fused_score for c in self.service.score_candidates(items).candidates}
        rev = {
            c.room_id: c.fused_score
            for c in self.service.score_candidates(list(reversed(items))).candidates
        }
        self.assertEqual(fwd, rev)

    def test_padding_only_batch_returns_empty_candidates_and_dropped_count(self) -> None:
        pads = [
            _make_signal("p1", is_padding=True),
            _make_signal("p2", is_padding=True),
        ]
        res = self.service.score_candidates(pads)
        self.assertEqual(res.candidates, ())
        self.assertEqual(res.padded_dropped, 2)


if __name__ == "__main__":
    unittest.main()
