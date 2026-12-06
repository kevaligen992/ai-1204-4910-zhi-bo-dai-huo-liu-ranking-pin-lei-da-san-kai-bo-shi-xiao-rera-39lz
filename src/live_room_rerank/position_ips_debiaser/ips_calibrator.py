"""IPS inverse propensity debiasing and multi-channel quantile calibration engine."""

from __future__ import annotations

import math
from collections import defaultdict

from .contracts import (
    ChannelCalibrationSummary,
    DebiasedRoomSignal,
    IpsDebiasConfig,
    IpsDebiasReport,
    RawRoomExposure,
)

# Reference channel-level quantile anchors (click logit scale) to align heterogeneous channels.
REFERENCE_QUANTILE_ANCHORS: dict[float, float] = {
    0.25: -0.35,
    0.50: 0.45,
    0.75: 1.25,
    0.90: 2.05,
}

CHANNEL_PRIOR_OFFSET: dict[str, float] = {
    "homepage_card": 0.18,
    "live_tab": 0.00,
    "search_tab": -0.12,
    "follow_tab": 0.25,
}


def estimate_position_propensity(
    exposure_position: int,
    observed_propensity: float | None,
    config: IpsDebiasConfig,
) -> tuple[float, bool]:
    """Resolve and safely clamp exposure propensity to avoid weight explosion."""
    pos = max(1, int(exposure_position))
    geometric_prior = config.position_decay_base ** (pos - 1)
    if observed_propensity is None or not math.isfinite(observed_propensity) or observed_propensity <= 0.0:
        raw_p = geometric_prior
        clipped = True
    else:
        raw_p = 0.7 * observed_propensity + 0.3 * geometric_prior
        clipped = False

    if raw_p < config.min_propensity:
        return config.min_propensity, True
    if raw_p > config.max_propensity:
        return config.max_propensity, True
    return raw_p, clipped


def compute_clipped_ips_weight(propensity: float, config: IpsDebiasConfig) -> tuple[float, bool]:
    """Compute inverse propensity weight with upper variance cap."""
    safe_p = max(config.min_propensity, min(config.max_propensity, propensity))
    raw_weight = 1.0 / safe_p
    if raw_weight > config.max_weight_clip:
        return config.max_weight_clip, True
    return raw_weight, False


def linear_quantile(sorted_values: list[float], q: float) -> float:
    """Compute exact linear-interpolated empirical quantile on sorted data."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    clamped_q = max(0.0, min(1.0, q))
    pos = clamped_q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def kish_effective_sample_size(weights: list[float]) -> float:
    """Compute Kish effective sample size ESS = (sum w)^2 / sum(w^2)."""
    if not weights:
        return 0.0
    total = sum(weights)
    sq_sum = sum(w * w for w in weights)
    if sq_sum <= 0.0:
        return 0.0
    return (total * total) / sq_sum


def piecewise_quantile_calibrate(
    value: float,
    source_quantiles: list[tuple[float, float]],
    channel: str,
) -> float:
    """Map channel click logit onto reference quantiles without collapsing extreme tails."""
    if not math.isfinite(value):
        return 0.0
    if len(source_quantiles) < 2:
        prior = CHANNEL_PRIOR_OFFSET.get(channel, 0.0)
        return value - prior

    xs = [pt[0] for pt in source_quantiles]
    ys = [pt[1] for pt in source_quantiles]
    span = xs[-1] - xs[0]
    if span <= 1e-9:
        prior = CHANNEL_PRIOR_OFFSET.get(channel, 0.0)
        return value - prior

    # Preserve tail linearity outside the empirical quantile span so extreme logits remain distinguishable.
    if value <= xs[0]:
        slope = (ys[1] - ys[0]) / max(1e-6, xs[1] - xs[0])
        slope = max(0.5, min(1.5, slope))
        return ys[0] + (value - xs[0]) * slope
    if value >= xs[-1]:
        slope = (ys[-1] - ys[-2]) / max(1e-6, xs[-1] - xs[-2])
        slope = max(0.5, min(1.5, slope))
        return ys[-1] + (value - xs[-1]) * slope

    for idx in range(len(xs) - 1):
        if xs[idx] <= value <= xs[idx + 1]:
            seg = xs[idx + 1] - xs[idx]
            if seg <= 1e-9:
                return ys[idx]
            ratio = (value - xs[idx]) / seg
            return ys[idx] + ratio * (ys[idx + 1] - ys[idx])
    return value


def build_channel_quantile_map(
    channel_values: list[float],
    target_quantiles: tuple[float, ...],
) -> tuple[list[tuple[float, float]], dict[str, float]]:
    """Build monotonic (source_q, target_q) control points for one traffic channel."""
    finite_sorted = sorted(v for v in channel_values if math.isfinite(v))
    anchors: dict[str, float] = {}
    pairs: list[tuple[float, float]] = []
    if len(finite_sorted) < 2:
        for q in target_quantiles:
            anchors[f"p{int(round(q * 100))}"] = finite_sorted[0] if finite_sorted else 0.0
        return pairs, anchors

    last_x = -math.inf
    for q in target_quantiles:
        src_val = linear_quantile(finite_sorted, q)
        ref_val = REFERENCE_QUANTILE_ANCHORS.get(q, q * 2.0 - 0.5)
        anchors[f"p{int(round(q * 100))}"] = round(src_val, 6)
        if src_val > last_x + 1e-9:
            pairs.append((src_val, ref_val))
            last_x = src_val
    return pairs, anchors


def run_ips_debiasing(
    exposures: list[RawRoomExposure],
    config: IpsDebiasConfig,
    use_channel_batch_calibration: bool = False,
) -> IpsDebiasReport:
    """Apply clipped IPS/SNIPS position debiasing and channel calibration across candidates.

    When use_channel_batch_calibration=False (default), per-item channel alignment uses
    deterministic channel priors so single-item and batched execution remain strictly invariant.
    When enabled, multi-channel empirical quantiles are aligned onto the reference quantile grid.
    """
    config.validate()
    if not exposures:
        return IpsDebiasReport(
            signals=(),
            channel_summaries=(),
            total_clipped=0,
            mean_effective_sample_size=0.0,
        )

    channel_groups: dict[str, list[RawRoomExposure]] = defaultdict(list)
    for item in exposures:
        if not item.is_padding:
            channel_groups[item.channel].append(item)

    channel_qmaps: dict[str, list[tuple[float, float]]] = {}
    channel_anchors_map: dict[str, dict[str, float]] = {}
    for ch, items in channel_groups.items():
        qpairs, anchors = build_channel_quantile_map(
            [it.raw_click_logit for it in items],
            config.channel_target_quantiles,
        )
        channel_qmaps[ch] = qpairs
        channel_anchors_map[ch] = anchors

    propensities: list[float] = []
    ips_weights: list[float] = []
    clipped_flags: list[bool] = []
    channel_weight_sums: dict[str, float] = defaultdict(float)
    channel_weight_counts: dict[str, int] = defaultdict(int)
    channel_weights_list: dict[str, list[float]] = defaultdict(list)
    channel_props_list: dict[str, list[float]] = defaultdict(list)
    channel_clipped_counts: dict[str, int] = defaultdict(int)

    for item in exposures:
        eff_p, p_clipped = estimate_position_propensity(
            item.exposure_position,
            item.observed_propensity,
            config,
        )
        ips_w, w_clipped = compute_clipped_ips_weight(eff_p, config)
        was_clipped = p_clipped or w_clipped
        propensities.append(eff_p)
        ips_weights.append(ips_w)
        clipped_flags.append(was_clipped)
        if not item.is_padding:
            channel_weight_sums[item.channel] += ips_w
            channel_weight_counts[item.channel] += 1
            channel_weights_list[item.channel].append(ips_w)
            channel_props_list[item.channel].append(eff_p)
            if was_clipped:
                channel_clipped_counts[item.channel] += 1

    signals: list[DebiasedRoomSignal] = []
    total_clipped = 0
    for item, eff_p, ips_w, was_clipped in zip(exposures, propensities, ips_weights, clipped_flags):
        if was_clipped and not item.is_padding:
            total_clipped += 1
        ch_sum = channel_weight_sums.get(item.channel, ips_w)
        ch_cnt = max(1, channel_weight_counts.get(item.channel, 1))
        snips_w = (ips_w * ch_cnt / ch_sum) if ch_sum > 0.0 else 1.0

        # Deterministic position bias correction factor normalized around slot 1 baseline.
        baseline_p = min(config.max_propensity, max(config.min_propensity, 1.0))
        position_bias_ratio = min(config.max_weight_clip, baseline_p / eff_p)
        pos_logit_adjustment = math.log(position_bias_ratio) * 0.25

        if use_channel_batch_calibration and not item.is_padding:
            q_calibrated = piecewise_quantile_calibrate(
                item.raw_click_logit,
                channel_qmaps.get(item.channel, []),
                item.channel,
            )
        else:
            q_calibrated = item.raw_click_logit - CHANNEL_PRIOR_OFFSET.get(item.channel, 0.0)

        calibrated_click_logit = q_calibrated + pos_logit_adjustment
        safe_gmv = max(0.0, item.expected_gmv)
        calibrated_gmv_signal = math.log1p(safe_gmv) * (1.0 + 0.12 * math.log(position_bias_ratio))

        signals.append(
            DebiasedRoomSignal(
                room_id=item.room_id,
                host_id=item.host_id,
                category=item.category,
                subcategory=item.subcategory,
                channel=item.channel,
                exposure_position=max(1, item.exposure_position),
                effective_propensity=round(eff_p, 6),
                ips_weight=round(ips_w, 6),
                snips_weight=round(snips_w, 6),
                raw_click_logit=item.raw_click_logit,
                calibrated_click_logit=calibrated_click_logit,
                watch_seconds=max(0.0, item.watch_seconds),
                expected_gmv=safe_gmv,
                calibrated_gmv_signal=calibrated_gmv_signal,
                interaction_rate=max(0.0, min(1.0, item.interaction_rate)),
                position_bias_ratio=round(position_bias_ratio, 6),
                was_clipped=was_clipped,
                is_newcomer=item.is_newcomer,
                newcomer_tier=item.newcomer_tier,
                stream_start_ts=item.stream_start_ts,
                relevance_label=item.relevance_label,
                is_padding=item.is_padding,
                extra_features=dict(item.extra_features),
            )
        )

    summaries: list[ChannelCalibrationSummary] = []
    for ch in sorted(channel_groups):
        w_list = channel_weights_list[ch]
        p_list = channel_props_list[ch]
        ess = kish_effective_sample_size(w_list)
        mean_p = sum(p_list) / len(p_list) if p_list else 0.0
        summaries.append(
            ChannelCalibrationSummary(
                channel=ch,
                sample_count=len(w_list),
                mean_propensity=round(mean_p, 6),
                effective_sample_size=round(ess, 6),
                clipped_count=channel_clipped_counts[ch],
                quantile_anchors=channel_anchors_map.get(ch, {}),
            )
        )

    mean_ess = (
        sum(s.effective_sample_size for s in summaries) / len(summaries)
        if summaries
        else 0.0
    )
    return IpsDebiasReport(
        signals=tuple(signals),
        channel_summaries=tuple(summaries),
        total_clipped=total_clipped,
        mean_effective_sample_size=round(mean_ess, 6),
    )
