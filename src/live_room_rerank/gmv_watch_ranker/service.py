"""Service facade for M2 multi-objective GMV/watch/click ranking."""

from __future__ import annotations

from typing import Any

from live_room_rerank.position_ips_debiaser.contracts import DebiasedRoomSignal

from .contracts import (
    BatchInvarianceReport,
    MultiTaskWeights,
    RankedRoomCandidate,
    RankingBatchResult,
    WelfordRunningStats,
)
from .fusion_scorer import (
    compute_welford_stats,
    rank_signal_batch,
    safe_standardize,
    score_single_signal,
    stable_logsumexp,
    stable_sigmoid,
    stable_softmax,
)


class GmvWatchRankerService:
    """Public service entrypoint for multi-objective live room fine ranking."""

    def __init__(self, weights: MultiTaskWeights | None = None) -> None:
        self.weights = weights or MultiTaskWeights()
        self.weights.validate()

    @classmethod
    def from_policy(cls, policy: dict[str, Any]) -> "GmvWatchRankerService":
        sec = policy.get("ranker") or {}
        ref_stats = sec.get("feature_reference_stats") or MultiTaskWeights().reference_stats
        cfg = MultiTaskWeights(
            click_weight=float(sec.get("click_weight", 0.32)),
            watch_weight=float(sec.get("watch_weight", 0.28)),
            gmv_weight=float(sec.get("gmv_weight", 0.40)),
            temperature=float(sec.get("temperature", 1.15)),
            min_std_epsilon=float(sec.get("min_std_epsilon", 1e-9)),
            reference_stats=dict(ref_stats),
        )
        return cls(cfg)

    def score_candidates(self, signals: list[DebiasedRoomSignal]) -> RankingBatchResult:
        """Score and rank a batch of debiased room signals."""
        return rank_signal_batch(signals, self.weights)

    def score_single(self, signal: DebiasedRoomSignal) -> RankedRoomCandidate:
        """Score a single live room candidate independently."""
        click_p, watch_s, gmv_s, stab_logit, fused, z_feats = score_single_signal(
            signal, self.weights
        )
        return RankedRoomCandidate(
            room_id=signal.room_id,
            host_id=signal.host_id,
            category=signal.category,
            subcategory=signal.subcategory,
            channel=signal.channel,
            click_prob=click_p,
            watch_score=watch_s,
            gmv_score=gmv_s,
            stabilized_logit=stab_logit,
            fused_score=fused,
            batch_softmax_share=1.0,
            z_features=z_feats,
            is_newcomer=signal.is_newcomer,
            newcomer_tier=signal.newcomer_tier,
            stream_start_ts=signal.stream_start_ts,
            relevance_label=signal.relevance_label,
            is_padding=signal.is_padding,
        )

    def verify_batch_invariance(
        self,
        target: DebiasedRoomSignal,
        full_batch: list[DebiasedRoomSignal],
        tolerance: float = 1e-12,
    ) -> BatchInvarianceReport:
        """Check whether scoring target alone matches scoring inside full_batch."""
        single_res = self.score_single(target)
        batch_res = self.score_candidates(full_batch)
        matched = next((c for c in batch_res.candidates if c.room_id == target.room_id), None)
        if matched is None:
            raise ValueError(f"Target room {target.room_id} missing from active batch results")
        diff = abs(single_res.fused_score - matched.fused_score)
        active_size = len(batch_res.candidates)
        return BatchInvarianceReport(
            room_id=target.room_id,
            single_score=single_res.fused_score,
            batched_score=matched.fused_score,
            abs_diff=diff,
            is_invariant=diff <= tolerance,
            active_batch_size=active_size,
            padded_batch_size=len(full_batch),
        )

    def standardize_column(
        self,
        feature_name: str,
        values: list[float],
    ) -> tuple[WelfordRunningStats, list[float]]:
        """Compute Welford stats and zero-safe Z-scores for an arbitrary numeric feature."""
        stats = compute_welford_stats(feature_name, values, self.weights.min_std_epsilon)
        z_vals = [
            safe_standardize(v, stats.mean, stats.std, self.weights.min_std_epsilon)
            for v in values
        ]
        return stats, z_vals

    def compute_stable_distribution(self, logits: list[float]) -> dict[str, Any]:
        """Expose overflow-safe LogSumExp, Softmax, and Sigmoid diagnostics."""
        return {
            "logsumexp": stable_logsumexp(logits),
            "softmax": stable_softmax(logits, temperature=self.weights.temperature),
            "sigmoids": [stable_sigmoid(v) for v in logits],
        }
