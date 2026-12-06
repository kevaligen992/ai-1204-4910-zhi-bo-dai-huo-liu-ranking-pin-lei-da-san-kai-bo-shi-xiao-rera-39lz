"""Half-life broadcast decay curve and strict point-in-time future event filtering."""

from __future__ import annotations

import math
from collections import defaultdict

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.gmv_watch_ranker.contracts import RankedRoomCandidate

from .contracts import (
    DealFeedbackEvent,
    DecayedRoomCandidate,
    FreshnessEpochBatch,
    FreshnessPolicy,
)


def compute_half_life_factor(
    stream_start_ts: int,
    request_ts: int,
    policy: FreshnessPolicy,
) -> tuple[float, float, bool]:
    """Compute broadcast age (minutes), freshness multiplier, and future-start anomaly flag."""
    policy.validate()
    if stream_start_ts > request_ts:
        # Stream start timestamp lies in the future relative to request_ts.
        return 0.0, policy.min_decay_floor, True

    age_minutes = max(0.0, (request_ts - stream_start_ts) / 60.0)
    capped_age = min(age_minutes, policy.max_stream_age_minutes)
    if capped_age <= policy.warmup_grace_minutes:
        # Smooth ramp down from warmup_boost at t=0 to 1.0 at warmup_grace_minutes.
        if policy.warmup_grace_minutes <= 0.0:
            return capped_age, 1.0, False
        progress = capped_age / policy.warmup_grace_minutes
        factor = policy.warmup_boost - (policy.warmup_boost - 1.0) * progress
        return capped_age, factor, False

    elapsed_after_grace = capped_age - policy.warmup_grace_minutes
    raw_decay = math.pow(0.5, elapsed_after_grace / policy.half_life_minutes)
    factor = max(policy.min_decay_floor, min(1.0, raw_decay))
    return capped_age, factor, False


def filter_point_in_time_events(
    events: list[DealFeedbackEvent],
    request_ts: int,
    stream_start_ts: int,
    momentum_window_seconds: int,
) -> tuple[list[DealFeedbackEvent], list[DealFeedbackEvent]]:
    """Enforce strict causal cutoff event_ts <= request_ts to block future leakage."""
    valid: list[DealFeedbackEvent] = []
    leaked: list[DealFeedbackEvent] = []
    window_floor = max(stream_start_ts, request_ts - momentum_window_seconds)
    for ev in events:
        if ev.event_ts > request_ts:
            leaked.append(ev)
            continue
        if ev.event_ts < window_floor:
            continue
        valid.append(ev)
    return valid, leaked


def compute_deal_momentum_bonus(
    valid_events: list[DealFeedbackEvent],
    request_ts: int,
    momentum_window_seconds: int,
) -> float:
    """Compute recency-weighted live deal momentum bonus strictly from past events."""
    if not valid_events:
        return 0.0
    weighted_gmv = 0.0
    half_win = max(60.0, momentum_window_seconds / 2.0)
    for ev in valid_events:
        lag = max(0.0, float(request_ts - ev.event_ts))
        recency = math.pow(0.5, lag / half_win)
        gmv = max(0.0, ev.order_gmv)
        weight = 1.0 if ev.event_type == "order" else 0.25
        weighted_gmv += weight * math.log1p(gmv) * recency
    # Bounded smooth bonus in [0.0, 0.24].
    return 0.24 * (1.0 - math.exp(-weighted_gmv / 18.0))


def evaluate_freshness_batch(
    ranked_candidates: list[RankedRoomCandidate],
    feedback_events: list[DealFeedbackEvent],
    request_ts: int,
    policy: FreshnessPolicy,
    db: LiveSlateDatabase | None = None,
) -> FreshnessEpochBatch:
    """Apply half-life decay, block future events, and persist freshness epochs to SQLite WAL."""
    policy.validate()
    events_by_room: dict[str, list[DealFeedbackEvent]] = defaultdict(list)
    for ev in feedback_events:
        events_by_room[ev.room_id].append(ev)

    decayed_list: list[DecayedRoomCandidate] = []
    all_leaked_ids: list[str] = []
    total_valid = 0
    total_leaked = 0
    max_epoch = 0

    for cand in ranked_candidates:
        if cand.is_padding:
            continue
        age_min, freshness_factor, future_start = compute_half_life_factor(
            cand.stream_start_ts,
            request_ts,
            policy,
        )
        room_events = events_by_room.get(cand.room_id, [])
        valid_ev, leaked_ev = filter_point_in_time_events(
            room_events,
            request_ts=request_ts,
            stream_start_ts=cand.stream_start_ts,
            momentum_window_seconds=policy.momentum_window_seconds,
        )
        leaked_count = len(leaked_ev) + (1 if future_start else 0)
        total_valid += len(valid_ev)
        total_leaked += leaked_count
        all_leaked_ids.extend(ev.event_id for ev in leaked_ev)
        if future_start:
            all_leaked_ids.append(f"future_start:{cand.room_id}")

        momentum = (
            0.0
            if future_start
            else compute_deal_momentum_bonus(
                valid_ev,
                request_ts=request_ts,
                momentum_window_seconds=policy.momentum_window_seconds,
            )
        )
        decayed_score = cand.fused_score * freshness_factor + momentum

        epoch_ver = 1
        if db is not None:
            epoch_ver = db.upsert_freshness_epoch(
                room_id=cand.room_id,
                host_id=cand.host_id,
                stream_start_ts=cand.stream_start_ts,
                last_request_ts=request_ts,
                freshness_factor=round(freshness_factor, 6),
                valid_deal_count=len(valid_ev),
                leaked_future_events=leaked_count,
                updated_at=request_ts,
            )
        max_epoch = max(max_epoch, epoch_ver)

        decayed_list.append(
            DecayedRoomCandidate(
                room_id=cand.room_id,
                host_id=cand.host_id,
                category=cand.category,
                subcategory=cand.subcategory,
                channel=cand.channel,
                base_fused_score=cand.fused_score,
                stream_start_ts=cand.stream_start_ts,
                stream_age_minutes=round(age_min, 4),
                freshness_factor=round(freshness_factor, 6),
                momentum_bonus=round(momentum, 6),
                decayed_score=round(decayed_score, 8),
                valid_deal_count=len(valid_ev),
                leaked_future_events=leaked_count,
                epoch_version=epoch_ver,
                is_newcomer=cand.is_newcomer,
                newcomer_tier=cand.newcomer_tier,
                relevance_label=cand.relevance_label,
            )
        )

    decayed_list.sort(key=lambda c: (-c.decayed_score, c.room_id))
    return FreshnessEpochBatch(
        request_ts=request_ts,
        candidates=tuple(decayed_list),
        total_valid_events=total_valid,
        total_leaked_future_events=total_leaked,
        max_epoch_version=max_epoch,
        leaked_event_ids=tuple(sorted(all_leaked_ids)),
    )
