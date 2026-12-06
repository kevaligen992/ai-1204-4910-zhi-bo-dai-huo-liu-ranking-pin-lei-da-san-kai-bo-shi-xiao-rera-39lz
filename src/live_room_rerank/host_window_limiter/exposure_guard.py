"""Half-open [start, end) sliding exposure window engine with SQLite WAL persistence."""

from __future__ import annotations

from collections import defaultdict

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.stream_freshness_decay.contracts import DecayedRoomCandidate

from .contracts import (
    HostEligibilityDecision,
    HostExposureEvent,
    WindowFilterSummary,
    WindowQuotaRule,
)


def is_in_half_open_window(timestamp: int, window_start: int, window_end: int) -> bool:
    """Check strict half-open interval membership [window_start, window_end).

    Lower bound window_start is inclusive; upper bound window_end is exclusive so
    adjacent intervals [t0, t1) and [t1, t2) never double-count or drop boundary events.
    """
    return window_start <= timestamp < window_end


def resolve_aligned_slot(timestamp: int, slot_seconds: int) -> tuple[int, int]:
    """Map an integer timestamp into its unique half-open aligned slot [start, end)."""
    if slot_seconds <= 0:
        raise ValueError("slot_seconds must be > 0")
    slot_index = timestamp // slot_seconds
    slot_start = slot_index * slot_seconds
    return slot_start, slot_start + slot_seconds


def evaluate_host_window_eligibility(
    candidates: list[DecayedRoomCandidate],
    viewer_id: str,
    request_ts: int,
    rule: WindowQuotaRule,
    external_history: list[HostExposureEvent] | None = None,
    db: LiveSlateDatabase | None = None,
) -> WindowFilterSummary:
    """Filter candidates against per-host sliding window cap and cooldown using [start, end)."""
    rule.validate()
    window_start = request_ts - rule.window_seconds
    window_end = request_ts
    cooldown_start = request_ts - rule.cooldown_seconds

    host_events: dict[str, list[int]] = defaultdict(list)
    seen_keys: set[tuple[str, str, int]] = set()

    if db is not None:
        persisted = db.query_host_exposures(viewer_id=viewer_id)
        for row in persisted:
            key = (str(row["host_id"]), str(row["room_id"]), int(row["exposed_ts"]))
            if key not in seen_keys:
                seen_keys.add(key)
                host_events[key[0]].append(key[2])

    for ev in external_history or []:
        if ev.viewer_id != viewer_id:
            continue
        key = (ev.host_id, ev.room_id, ev.exposed_ts)
        if key not in seen_keys:
            seen_keys.add(key)
            host_events[ev.host_id].append(ev.exposed_ts)

    decisions: list[HostEligibilityDecision] = []
    eligible_count = 0
    blocked_cap = 0
    blocked_cooldown = 0

    for cand in candidates:
        timestamps = sorted(host_events.get(cand.host_id, ()))
        in_window = [
            ts for ts in timestamps if is_in_half_open_window(ts, window_start, window_end)
        ]
        in_cooldown = [
            ts
            for ts in timestamps
            if rule.cooldown_seconds > 0
            and is_in_half_open_window(ts, cooldown_start, window_end)
        ]
        last_ts = in_window[-1] if in_window else (timestamps[-1] if timestamps else None)

        if len(in_window) >= rule.max_exposures_per_window:
            eligible = False
            reason = "window_cap_reached"
            blocked_cap += 1
        elif in_cooldown:
            eligible = False
            reason = "cooldown_active"
            blocked_cooldown += 1
        else:
            eligible = True
            reason = "ok"
            eligible_count += 1

        decisions.append(
            HostEligibilityDecision(
                room_id=cand.room_id,
                host_id=cand.host_id,
                category=cand.category,
                subcategory=cand.subcategory,
                channel=cand.channel,
                decayed_score=cand.decayed_score,
                window_start_ts=window_start,
                window_end_ts=window_end,
                exposures_in_window=len(in_window),
                last_exposed_ts=last_ts,
                eligible=eligible,
                reject_reason=reason,
                is_newcomer=cand.is_newcomer,
                newcomer_tier=cand.newcomer_tier,
                relevance_label=cand.relevance_label,
                freshness_epoch_version=cand.epoch_version,
            )
        )

    window_version = db.max_host_window_version() if db is not None else 0
    return WindowFilterSummary(
        viewer_id=viewer_id,
        request_ts=request_ts,
        window_start_ts=window_start,
        window_end_ts=window_end,
        host_window_version=window_version,
        decisions=tuple(decisions),
        eligible_count=eligible_count,
        blocked_by_cap_count=blocked_cap,
        blocked_by_cooldown_count=blocked_cooldown,
    )


def persist_committed_exposures(
    db: LiveSlateDatabase,
    exposures: list[HostExposureEvent],
    window_seconds: int,
) -> int:
    """Persist committed slate host exposures with aligned [start, end) boundaries."""
    rows: list[dict[str, object]] = []
    for ev in exposures:
        slot_start, slot_end = resolve_aligned_slot(ev.exposed_ts, window_seconds)
        rows.append(
            {
                "host_id": ev.host_id,
                "viewer_id": ev.viewer_id,
                "room_id": ev.room_id,
                "exposed_ts": ev.exposed_ts,
                "window_start_ts": slot_start,
                "window_end_ts": slot_end,
                "slate_id": ev.slate_id,
            }
        )
    return db.insert_host_exposures(rows)
