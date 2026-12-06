"""Service facade for M5 category sliding-window DPP diversity reranking."""

from __future__ import annotations

from collections import Counter
from typing import Any

from live_room_rerank.newcomer_slot_booster.contracts import BoostedRoomCandidate

from .contracts import (
    DiversityConstraint,
    RerankedLiveSlate,
    SlateQualityMetrics,
    SlateSlotEntry,
)
from .slate_optimizer import (
    evaluate_slate_ranking_metrics,
    optimize_diverse_live_slate,
)


class CategoryDppRerankerService:
    """Public service entrypoint for category-scattered live slate reranking and evaluation."""

    def __init__(self, constraint: DiversityConstraint | None = None) -> None:
        self.constraint = constraint or DiversityConstraint()
        self.constraint.validate()

    @classmethod
    def from_policy(cls, policy: dict[str, Any]) -> "CategoryDppRerankerService":
        sec = policy.get("diversity") or {}
        cfg = DiversityConstraint(
            slate_size=int(sec.get("slate_size", 8)),
            category_window_size=int(sec.get("category_window_size", 4)),
            max_per_category_in_window=int(sec.get("max_per_category_in_window", 2)),
            allow_consecutive_same_category=bool(
                sec.get("allow_consecutive_same_category", False)
            ),
            dpp_similarity_penalty=float(sec.get("dpp_similarity_penalty", 0.36)),
            subcategory_similarity_weight=float(
                sec.get("subcategory_similarity_weight", 0.55)
            ),
        )
        return cls(cfg)

    def rerank_slate(
        self,
        candidates: list[BoostedRoomCandidate],
        remaining_newcomer_by_bucket: dict[str, int] | None = None,
        slate_size_override: int | None = None,
    ) -> RerankedLiveSlate:
        """Compute diverse live feed slate respecting category window caps and newcomer quotas."""
        active_constraint = self.constraint
        if slate_size_override is not None:
            active_constraint = DiversityConstraint(
                slate_size=int(slate_size_override),
                category_window_size=self.constraint.category_window_size,
                max_per_category_in_window=self.constraint.max_per_category_in_window,
                allow_consecutive_same_category=self.constraint.allow_consecutive_same_category,
                dpp_similarity_penalty=self.constraint.dpp_similarity_penalty,
                subcategory_similarity_weight=self.constraint.subcategory_similarity_weight,
            )
        return optimize_diverse_live_slate(
            candidates=candidates,
            constraint=active_constraint,
            remaining_newcomer_by_bucket=remaining_newcomer_by_bucket,
        )

    def evaluate_slate_metrics(
        self,
        entries: list[SlateSlotEntry],
        all_pool_labels: list[int],
    ) -> SlateQualityMetrics:
        """Evaluate ranking and diversity metrics safely even when all labels are zero."""
        return evaluate_slate_ranking_metrics(
            entries=entries,
            all_pool_labels=all_pool_labels,
            window_size=self.constraint.category_window_size,
        )

    def verify_window_diversity(self, entries: list[SlateSlotEntry]) -> dict[str, Any]:
        """Inspect sliding window violations and consecutive duplicates on an existing slate."""
        violations: list[dict[str, Any]] = []
        win = self.constraint.category_window_size
        if len(entries) >= 1:
            eff_win = min(win, len(entries))
            for start in range(0, len(entries) - eff_win + 1):
                sub = entries[start : start + eff_win]
                counts = Counter(e.category for e in sub)
                for cat, cnt in counts.items():
                    if cnt > self.constraint.max_per_category_in_window:
                        violations.append(
                            {
                                "window_start_slot": start,
                                "window_end_slot": start + eff_win - 1,
                                "category": cat,
                                "count": cnt,
                                "limit": self.constraint.max_per_category_in_window,
                            }
                        )
        consec = [
            idx
            for idx in range(1, len(entries))
            if entries[idx].category == entries[idx - 1].category
        ]
        return {
            "slate_size": len(entries),
            "window_violations": violations,
            "consecutive_repeat_slots": consec,
            "diversity_ok": (
                len(violations) == 0
                and (self.constraint.allow_consecutive_same_category or len(consec) == 0)
            ),
        }
