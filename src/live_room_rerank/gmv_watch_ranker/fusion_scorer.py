"""Numerically stable LogSumExp/Softmax, Welford standardization, and batch-invariant scorer."""

from __future__ import annotations

import math

from live_room_rerank.position_ips_debiaser.contracts import DebiasedRoomSignal

from .contracts import (
    MultiTaskWeights,
    RankedRoomCandidate,
    RankingBatchResult,
    WelfordRunningStats,
)


def stable_sigmoid(logit: float) -> float:
    """Overflow-safe sigmoid for extreme positive/negative logits."""
    if not math.isfinite(logit):
        return 1.0 if logit > 0 else 0.0
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def stable_logsumexp(values: list[float]) -> float:
    """Max-shifted LogSumExp preventing overflow/underflow on ±400 logits."""
    if not values:
        return float("-inf")
    finite_vals = [v for v in values if math.isfinite(v)]
    if not finite_vals:
        return float("-inf")
    max_val = max(finite_vals)
    acc = sum(math.exp(v - max_val) for v in finite_vals)
    return max_val + math.log(acc)


def stable_softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    """Temperature-scaled max-shifted Softmax guaranteed finite and summing to 1.0."""
    if not logits:
        return []
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    scaled = [v / temperature for v in logits]
    lse = stable_logsumexp(scaled)
    if not math.isfinite(lse):
        uniform = 1.0 / len(logits)
        return [uniform for _ in logits]
    probs = [math.exp(v - lse) if math.isfinite(v) else 0.0 for v in scaled]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(logits)
        return [uniform for _ in logits]
    return [p / total for p in probs]


def compute_welford_stats(
    feature_name: str,
    values: list[float],
    min_std_epsilon: float = 1e-9,
) -> WelfordRunningStats:
    """Single-pass Welford online mean/variance resistant to large-offset cancellation."""
    count = 0
    mean = 0.0
    m2 = 0.0
    for val in values:
        if not math.isfinite(val):
            continue
        count += 1
        delta = val - mean
        mean += delta / count
        delta2 = val - mean
        m2 += delta * delta2
    if count == 0:
        return WelfordRunningStats(
            feature_name=feature_name,
            count=0,
            mean=0.0,
            variance=0.0,
            std=0.0,
            is_constant=True,
        )
    variance = max(0.0, m2 / count)
    std = math.sqrt(variance)
    is_constant = std <= min_std_epsilon
    return WelfordRunningStats(
        feature_name=feature_name,
        count=count,
        mean=mean,
        variance=variance,
        std=0.0 if is_constant else std,
        is_constant=is_constant,
    )


def safe_standardize(
    value: float,
    mean: float,
    std: float,
    min_std_epsilon: float = 1e-9,
    clip_abs: float = 12.0,
) -> float:
    """Standardize a feature safely when variance is zero or value is extreme."""
    if not math.isfinite(value):
        return 0.0
    if std <= min_std_epsilon or not math.isfinite(std):
        return 0.0
    z = (value - mean) / std
    if z > clip_abs:
        return clip_abs
    if z < -clip_abs:
        return -clip_abs
    return z


def extract_item_features(signal: DebiasedRoomSignal) -> dict[str, float]:
    """Compute deterministic per-item feature vector independent of batch membership."""
    watch_log = math.log1p(max(0.0, signal.watch_seconds)) / 5.0
    feats = {
        "click_logit": signal.calibrated_click_logit,
        "watch_seconds_norm": watch_log,
        "gmv_log_score": signal.calibrated_gmv_signal,
        "interaction_rate": signal.interaction_rate,
    }
    for k, v in sorted(signal.extra_features.items()):
        feats[k] = float(v)
    return feats


def score_single_signal(
    signal: DebiasedRoomSignal,
    weights: MultiTaskWeights,
) -> tuple[float, float, float, float, float, dict[str, float]]:
    """Compute strictly batch-invariant per-item multi-objective ranking score.

    Uses only the item's own features and fixed policy reference statistics so
    batch=1 and padded batch=N always produce identical fused_score values.
    """
    weights.validate()
    raw_feats = extract_item_features(signal)
    z_feats: dict[str, float] = {}
    for fname in ("click_logit", "watch_seconds_norm", "gmv_log_score", "interaction_rate"):
        ref = weights.reference_stats.get(fname) or {"mean": 0.0, "std": 1.0}
        z_feats[fname] = safe_standardize(
            raw_feats[fname],
            mean=float(ref.get("mean", 0.0)),
            std=float(ref.get("std", 1.0)),
            min_std_epsilon=weights.min_std_epsilon,
        )

    # Numerically stable objective probabilities
    click_prob = stable_sigmoid(signal.calibrated_click_logit)
    watch_logit = 1.65 * z_feats["watch_seconds_norm"] + 0.55 * z_feats["interaction_rate"]
    watch_score = stable_sigmoid(watch_logit)
    gmv_logit = 1.10 * z_feats["gmv_log_score"] + 0.35 * z_feats["click_logit"]
    gmv_score = stable_sigmoid(gmv_logit)

    # Combine objectives via stable log-sum-exp smooth maximum + weighted linear blend.
    w_sum = weights.click_weight + weights.watch_weight + weights.gmv_weight
    wc = weights.click_weight / w_sum
    ww = weights.watch_weight / w_sum
    wg = weights.gmv_weight / w_sum

    weighted_linear = wc * click_prob + ww * watch_score + wg * gmv_score
    # Log-domain harmonic-like fusion stabilized via LogSumExp over bounded task logits.
    task_logits = [
        math.log(max(1e-12, wc)) + max(-30.0, min(30.0, signal.calibrated_click_logit * 0.15)),
        math.log(max(1e-12, ww)) + max(-30.0, min(30.0, watch_logit * 0.4)),
        math.log(max(1e-12, wg)) + max(-30.0, min(30.0, gmv_logit * 0.4)),
    ]
    stabilized_logit = stable_logsumexp(task_logits)
    lse_component = stable_sigmoid(stabilized_logit)
    fused_score = 0.72 * weighted_linear + 0.28 * lse_component

    return (
        click_prob,
        watch_score,
        gmv_score,
        stabilized_logit,
        fused_score,
        z_feats,
    )


def rank_signal_batch(
    signals: list[DebiasedRoomSignal],
    weights: MultiTaskWeights,
) -> RankingBatchResult:
    """Score a batch of debiased room signals while masking padding slots."""
    weights.validate()
    active_signals = [s for s in signals if not s.is_padding]
    padded_dropped = len(signals) - len(active_signals)
    if not active_signals:
        return RankingBatchResult(
            candidates=(),
            feature_stats=(),
            logsumexp_normalizer=float("-inf"),
            padded_dropped=padded_dropped,
        )

    # Collect Welford stats strictly over active (non-padding) rooms for telemetry.
    feature_columns: dict[str, list[float]] = {
        "click_logit": [],
        "watch_seconds_norm": [],
        "gmv_log_score": [],
        "interaction_rate": [],
    }
    for sig in active_signals:
        item_feats = extract_item_features(sig)
        for col, val in item_feats.items():
            feature_columns.setdefault(col, []).append(val)

    welford_stats = tuple(
        compute_welford_stats(col, vals, weights.min_std_epsilon)
        for col, vals in sorted(feature_columns.items())
    )

    scored_rows: list[tuple[DebiasedRoomSignal, float, float, float, float, float, dict[str, float]]] = []
    for sig in active_signals:
        click_p, watch_s, gmv_s, stab_logit, fused, z_feats = score_single_signal(sig, weights)
        scored_rows.append((sig, click_p, watch_s, gmv_s, stab_logit, fused, z_feats))

    # Batch-level softmax share is diagnostic only; fused_score stays strictly batch-invariant.
    batch_logits = [row[4] for row in scored_rows]
    lse_norm = stable_logsumexp([x / weights.temperature for x in batch_logits])
    softmax_shares = stable_softmax(batch_logits, temperature=weights.temperature)

    ranked: list[RankedRoomCandidate] = []
    for (sig, click_p, watch_s, gmv_s, stab_logit, fused, z_feats), share in zip(
        scored_rows, softmax_shares
    ):
        ranked.append(
            RankedRoomCandidate(
                room_id=sig.room_id,
                host_id=sig.host_id,
                category=sig.category,
                subcategory=sig.subcategory,
                channel=sig.channel,
                click_prob=click_p,
                watch_score=watch_s,
                gmv_score=gmv_s,
                stabilized_logit=stab_logit,
                fused_score=fused,
                batch_softmax_share=share,
                z_features=z_feats,
                is_newcomer=sig.is_newcomer,
                newcomer_tier=sig.newcomer_tier,
                stream_start_ts=sig.stream_start_ts,
                relevance_label=sig.relevance_label,
                is_padding=False,
            )
        )

    ranked.sort(key=lambda c: (-c.fused_score, c.room_id))
    return RankingBatchResult(
        candidates=tuple(ranked),
        feature_stats=welford_stats,
        logsumexp_normalizer=lse_norm,
        padded_dropped=padded_dropped,
    )
