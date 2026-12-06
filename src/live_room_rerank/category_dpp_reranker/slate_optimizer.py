"""Greedy DPP-like category sliding-window scatter optimizer and zero-positive-safe metrics."""

from __future__ import annotations

import math
from collections import Counter

from live_room_rerank.newcomer_slot_booster.contracts import BoostedRoomCandidate

from .contracts import (
    DiversityConstraint,
    RerankedLiveSlate,
    SlateQualityMetrics,
    SlateSlotEntry,
)


def compute_room_similarity(
    left: BoostedRoomCandidate,
    right: SlateSlotEntry,
    subcategory_similarity_weight: float,
) -> float:
    """Compute bounded pairwise kernel similarity in [0, 1] between a candidate and selected room."""
    if left.host_id == right.host_id:
        return 1.0
    if left.category == right.category:
        if left.subcategory == right.subcategory:
            return 1.0
        return max(0.0, min(1.0, subcategory_similarity_weight))
    if left.channel == right.channel:
        return 0.12
    return 0.0


def violates_category_window(
    selected: list[SlateSlotEntry],
    candidate_category: str,
    constraint: DiversityConstraint,
) -> bool:
    """Check sliding-window category cap and consecutive-same-category prohibition."""
    if not selected:
        return False
    if not constraint.allow_consecutive_same_category and selected[-1].category == candidate_category:
        return True
    lookback = max(0, constraint.category_window_size - 1)
    recent_slice = selected[-lookback:] if lookback > 0 else []
    recent_same = sum(1 for item in recent_slice if item.category == candidate_category)
    return recent_same >= constraint.max_per_category_in_window


def compute_dpp_marginal_gain(
    candidate: BoostedRoomCandidate,
    selected: list[SlateSlotEntry],
    constraint: DiversityConstraint,
) -> tuple[float, float]:
    """Compute greedy DPP-inspired marginal gain with recency-weighted kernel similarity penalty."""
    if not selected:
        return 0.0, candidate.boosted_score
    weighted_sim = 0.0
    n_sel = len(selected)
    for idx, chosen in enumerate(selected):
        distance = n_sel - idx
        recency = 1.0 / (1.0 + 0.35 * (distance - 1))
        sim = compute_room_similarity(
            candidate, chosen, constraint.subcategory_similarity_weight
        )
        weighted_sim += sim * recency
    penalty = constraint.dpp_similarity_penalty * math.log1p(weighted_sim)
    return penalty, candidate.boosted_score - penalty


def evaluate_slate_ranking_metrics(
    entries: list[SlateSlotEntry],
    all_pool_labels: list[int],
    window_size: int,
) -> SlateQualityMetrics:
    """Compute NDCG@K, Recall@K, Precision@K, MRR, MAP safely on all-zero positives."""
    k = len(entries)
    pool_positives = sum(1 for lbl in all_pool_labels if lbl > 0)
    slate_positives = sum(1 for e in entries if e.relevance_label > 0)

    # Diversity metrics remain well-defined even when there are zero positive labels.
    cat_counts = Counter(e.category for e in entries)
    if k > 0:
        entropy = -sum(
            (cnt / k) * math.log2(cnt / k) for cnt in cat_counts.values() if cnt > 0
        )
    else:
        entropy = 0.0

    max_win_cat = 0
    if k > 0 and window_size > 0:
        eff_win = min(window_size, k)
        for start in range(0, k - eff_win + 1):
            sub_counts = Counter(e.category for e in entries[start : start + eff_win])
            max_win_cat = max(max_win_cat, max(sub_counts.values(), default=0))
    consec_repeats = sum(
        1 for idx in range(1, k) if entries[idx].category == entries[idx - 1].category
    )

    if k == 0 or pool_positives == 0:
        return SlateQualityMetrics(
            slate_size=k,
            positive_count=slate_positives,
            total_pool_positives=pool_positives,
            has_positive_labels=False,
            ndcg_at_k=0.0,
            recall_at_k=0.0,
            precision_at_k=0.0,
            mrr=0.0,
            average_precision=0.0,
            category_entropy=round(entropy, 6),
            unique_categories=len(cat_counts),
            max_window_category_count=max_win_cat,
            consecutive_category_repeats=consec_repeats,
        )

    dcg = 0.0
    mrr = 0.0
    ap_sum = 0.0
    hits = 0
    for rank_idx, entry in enumerate(entries, start=1):
        rel = max(0, entry.relevance_label)
        if rel > 0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(rank_idx + 1.0)
            hits += 1
            if mrr == 0.0:
                mrr = 1.0 / rank_idx
            ap_sum += hits / rank_idx

    ideal_rels = sorted((max(0, lbl) for lbl in all_pool_labels if lbl > 0), reverse=True)[:k]
    idcg = sum(
        (math.pow(2.0, rel) - 1.0) / math.log2(rank_idx + 1.0)
        for rank_idx, rel in enumerate(ideal_rels, start=1)
    )
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    recall = hits / pool_positives if pool_positives > 0 else 0.0
    precision = hits / k if k > 0 else 0.0
    avg_precision = ap_sum / min(pool_positives, k) if pool_positives > 0 else 0.0

    return SlateQualityMetrics(
        slate_size=k,
        positive_count=slate_positives,
        total_pool_positives=pool_positives,
        has_positive_labels=True,
        ndcg_at_k=round(ndcg, 6),
        recall_at_k=round(recall, 6),
        precision_at_k=round(precision, 6),
        mrr=round(mrr, 6),
        average_precision=round(avg_precision, 6),
        category_entropy=round(entropy, 6),
        unique_categories=len(cat_counts),
        max_window_category_count=max_win_cat,
        consecutive_category_repeats=consec_repeats,
    )


def optimize_diverse_live_slate(
    candidates: list[BoostedRoomCandidate],
    constraint: DiversityConstraint,
    remaining_newcomer_by_bucket: dict[str, int] | None = None,
) -> RerankedLiveSlate:
    """Greedily construct a category-scattered live slate honoring newcomer bucket quotas."""
    constraint.validate()
    pool = list(candidates)
    all_labels = [c.relevance_label for c in pool]
    if not pool:
        empty_metrics = evaluate_slate_ranking_metrics([], [], constraint.category_window_size)
        return RerankedLiveSlate(
            entries=(),
            metrics=empty_metrics,
            category_counts={},
            newcomer_slots_filled=0,
            newcomer_usage_by_bucket={},
            dropped_room_ids=(),
            constraint_satisfied=True,
        )

    rem_buckets = {k: max(0, int(v)) for k, v in (remaining_newcomer_by_bucket or {}).items()}
    target_newcomers = sum(rem_buckets.values())
    selected: list[SlateSlotEntry] = []
    used_room_ids: set[str] = set()
    used_host_ids: set[str] = set()
    newcomer_usage: dict[str, int] = {}
    newcomer_filled = 0
    relaxed_any = False

    target_k = min(constraint.slate_size, len(pool))
    for slot_idx in range(target_k):
        slots_left = target_k - slot_idx
        available = [
            c for c in pool if c.room_id not in used_room_ids and c.host_id not in used_host_ids
        ]
        if not available:
            break

        quota_eligible_newcomers = [
            c
            for c in available
            if c.reserved_slot_eligible and rem_buckets.get(c.quota_bucket, 0) > 0
        ]
        need_newcomers_now = (
            target_newcomers - newcomer_filled >= slots_left and bool(quota_eligible_newcomers)
        )
        candidate_subset = quota_eligible_newcomers if need_newcomers_now else available

        feasible = [
            c for c in candidate_subset if not violates_category_window(selected, c.category, constraint)
        ]
        if not feasible and need_newcomers_now:
            feasible = [
                c for c in available if not violates_category_window(selected, c.category, constraint)
            ]
        if not feasible:
            feasible = candidate_subset
            relaxed_any = True

        best_cand: BoostedRoomCandidate | None = None
        best_penalty = 0.0
        best_gain = -math.inf
        for cand in feasible:
            pen, gain = compute_dpp_marginal_gain(cand, selected, constraint)
            if (
                best_cand is None
                or gain > best_gain + 1e-12
                or (abs(gain - best_gain) <= 1e-12 and cand.room_id < best_cand.room_id)
            ):
                best_cand = cand
                best_penalty = pen
                best_gain = gain

        if best_cand is None:
            break

        filled_reserved = False
        if best_cand.reserved_slot_eligible and rem_buckets.get(best_cand.quota_bucket, 0) > 0:
            rem_buckets[best_cand.quota_bucket] -= 1
            newcomer_usage[best_cand.quota_bucket] = (
                newcomer_usage.get(best_cand.quota_bucket, 0) + 1
            )
            newcomer_filled += 1
            filled_reserved = True

        entry = SlateSlotEntry(
            slot_index=slot_idx,
            room_id=best_cand.room_id,
            host_id=best_cand.host_id,
            category=best_cand.category,
            subcategory=best_cand.subcategory,
            channel=best_cand.channel,
            base_boosted_score=best_cand.boosted_score,
            diversity_penalty=round(best_penalty, 6),
            marginal_gain=round(best_gain, 6),
            is_newcomer=best_cand.is_newcomer,
            newcomer_tier=best_cand.newcomer_tier,
            quota_bucket=best_cand.quota_bucket,
            filled_reserved_slot=filled_reserved,
            relevance_label=best_cand.relevance_label,
        )
        selected.append(entry)
        used_room_ids.add(best_cand.room_id)
        used_host_ids.add(best_cand.host_id)

    metrics = evaluate_slate_ranking_metrics(
        selected, all_labels, constraint.category_window_size
    )
    cat_counts = dict(sorted(Counter(e.category for e in selected).items()))
    dropped = tuple(c.room_id for c in pool if c.room_id not in used_room_ids)
    window_ok = (
        not relaxed_any
        and metrics.max_window_category_count <= constraint.max_per_category_in_window
        and (
            constraint.allow_consecutive_same_category
            or metrics.consecutive_category_repeats == 0
        )
    )
    return RerankedLiveSlate(
        entries=tuple(selected),
        metrics=metrics,
        category_counts=cat_counts,
        newcomer_slots_filled=newcomer_filled,
        newcomer_usage_by_bucket=dict(sorted(newcomer_usage.items())),
        dropped_room_ids=dropped,
        constraint_satisfied=window_ok,
    )
