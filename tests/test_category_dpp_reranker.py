"""Unit tests for M5 category_dpp_reranker covering sliding window scatter and ."""

from __future__ import annotations

import math
import unittest

from live_room_rerank.category_dpp_reranker.contracts import DiversityConstraint
from live_room_rerank.category_dpp_reranker.service import CategoryDppRerankerService
from live_room_rerank.newcomer_slot_booster.contracts import BoostedRoomCandidate


def _make_boosted(
    room_id: str,
    category: str,
    score: float,
    subcategory: str = "sub_a",
    is_newcomer: bool = False,
    tier: str = "standard",
    reserved_ok: bool = False,
    label: int = 0,
) -> BoostedRoomCandidate:
    return BoostedRoomCandidate(
        room_id=room_id,
        host_id=f"host_{room_id}",
        category=category,
        subcategory=subcategory,
        channel="live_tab",
        decayed_score=score,
        newcomer_boost=0.15 if reserved_ok else 0.0,
        boosted_score=score + (0.15 if reserved_ok else 0.0),
        is_newcomer=is_newcomer,
        newcomer_tier=tier,
        quota_bucket=tier if is_newcomer else "none",
        reserved_slot_eligible=reserved_ok,
        relevance_label=label,
        freshness_epoch_version=1,
    )


class TestCategoryDppReranker(unittest.TestCase):
    def setUp(self) -> None:
        self.constraint = DiversityConstraint(
            slate_size=6,
            category_window_size=4,
            max_per_category_in_window=2,
            allow_consecutive_same_category=False,
            dpp_similarity_penalty=0.35,
            subcategory_similarity_weight=0.55,
        )
        self.service = CategoryDppRerankerService(self.constraint)

    def test_all_zero_positive_labels_metrics_safe_without_zero_division(self) -> None:
        """empty positive labels must return 0.0 metrics and has_positive_labels=False."""
        cands = [
            _make_boosted("r1", "beauty", 0.95, label=0),
            _make_boosted("r2", "apparel", 0.90, label=0),
            _make_boosted("r3", "snacks", 0.85, label=0),
            _make_boosted("r4", "electronics", 0.80, label=0),
        ]
        slate = self.service.rerank_slate(cands)
        m = slate.metrics
        self.assertFalse(m.has_positive_labels)
        self.assertEqual(m.positive_count, 0)
        self.assertEqual(m.ndcg_at_k, 0.0)
        self.assertEqual(m.recall_at_k, 0.0)
        self.assertEqual(m.precision_at_k, 0.0)
        self.assertEqual(m.mrr, 0.0)
        self.assertEqual(m.average_precision, 0.0)
        self.assertTrue(math.isfinite(m.category_entropy))
        self.assertGreater(m.category_entropy, 1.5)

    def test_empty_candidate_pool_returns_safe_zero_metrics(self) -> None:
        """completely empty candidate pool returns valid zeroed slate without error."""
        slate = self.service.rerank_slate([])
        self.assertEqual(slate.entries, ())
        self.assertFalse(slate.metrics.has_positive_labels)
        self.assertEqual(slate.metrics.ndcg_at_k, 0.0)
        self.assertTrue(slate.constraint_satisfied)

    def test_sliding_window_prevents_consecutive_and_overconcentrated_categories(self) -> None:
        cands = [
            _make_boosted("b1", "beauty", 0.99, "serum", label=2),
            _make_boosted("b2", "beauty", 0.98, "lipstick", label=2),
            _make_boosted("b3", "beauty", 0.97, "mask", label=1),
            _make_boosted("a1", "apparel", 0.85, "coat", label=1),
            _make_boosted("s1", "snacks", 0.82, "nuts", label=1),
            _make_boosted("e1", "electronics", 0.79, "earbuds", label=0),
            _make_boosted("h1", "home_living", 0.76, "bedding", label=0),
        ]
        slate = self.service.rerank_slate(cands)
        audit = self.service.verify_window_diversity(list(slate.entries))
        self.assertTrue(slate.constraint_satisfied)
        self.assertTrue(audit["diversity_ok"])
        self.assertEqual(slate.metrics.consecutive_category_repeats, 0)
        self.assertLessEqual(
            slate.metrics.max_window_category_count,
            self.constraint.max_per_category_in_window,
        )

    def test_newcomer_reserved_bucket_quotas_honored_in_final_slate(self) -> None:
        cands = [
            _make_boosted("v1", "beauty", 0.95, label=2),
            _make_boosted("v2", "apparel", 0.94, label=2),
            _make_boosted("v3", "snacks", 0.93, label=1),
            _make_boosted("v4", "electronics", 0.92, label=1),
            _make_boosted("v5", "home_living", 0.91, label=1),
            _make_boosted("v6", "sports", 0.90, label=1),
            _make_boosted("n1", "beauty", 0.45, "toner", is_newcomer=True, tier="tier_seed", reserved_ok=True, label=1),
            _make_boosted("n2", "snacks", 0.44, "tea", is_newcomer=True, tier="tier_growth", reserved_ok=True, label=1),
        ]
        slate = self.service.rerank_slate(
            cands,
            remaining_newcomer_by_bucket={"tier_seed": 1, "tier_growth": 1},
        )
        self.assertEqual(slate.newcomer_slots_filled, 2)
        self.assertEqual(slate.newcomer_usage_by_bucket, {"tier_growth": 1, "tier_seed": 1})

    def test_positive_label_ndcg_recall_and_mrr_computed_accurately(self) -> None:
        cands = [
            _make_boosted("r1", "beauty", 0.96, label=2),
            _make_boosted("r2", "apparel", 0.88, label=0),
            _make_boosted("r3", "snacks", 0.82, label=1),
            _make_boosted("r4", "electronics", 0.70, label=0),
        ]
        slate = self.service.rerank_slate(cands, slate_size_override=4)
        self.assertTrue(slate.metrics.has_positive_labels)
        self.assertEqual(slate.metrics.mrr, 1.0)
        self.assertEqual(slate.metrics.recall_at_k, 1.0)
        self.assertGreater(slate.metrics.ndcg_at_k, 0.8)

    def test_degenerate_single_category_pool_relaxes_cleanly_without_crash(self) -> None:
        cands = [
            _make_boosted("b1", "beauty", 0.9),
            _make_boosted("b2", "beauty", 0.8),
            _make_boosted("b3", "beauty", 0.7),
        ]
        slate = self.service.rerank_slate(cands, slate_size_override=3)
        self.assertEqual(len(slate.entries), 3)
        self.assertFalse(slate.constraint_satisfied)


if __name__ == "__main__":
    unittest.main()
