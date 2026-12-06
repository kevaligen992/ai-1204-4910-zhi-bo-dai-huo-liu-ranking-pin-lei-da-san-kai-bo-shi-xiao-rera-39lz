"""Half-open [start, end) sliding exposure window engine with SQLite WAL persistence.

Temporal admission rule for the host frequency-control entry
------------------------------------------------------------
An exposure record counts toward frequency control only when its event time is
not later than the evaluation request moment and it has arrived by then:

* ``exposed_ts > request_ts``  -> future crossing record, always excluded
  (``excluded_future_after_request``);
* ``arrived_ts > request_ts``  -> late-arriving record for this evaluation,
  excluded (``excluded_late_arrival_after_request``);
* ``exposed_ts == request_ts`` -> the request instant is the exclusive end of the
  half-open window and is therefore not counted;
* records outside ``[request_ts - window_seconds, request_ts)`` are excluded by
  the strict half-open attribution.

Every submitted record is classified exactly once so the frequency entry can
emit a record-level conservation receipt.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.stream_freshness_decay.contracts import DecayedRoomCandidate

from .contracts import (
    ADMITTED_IN_WINDOW,
    DUPLICATE_RECORD,
    EXCLUDED_AT_REQUEST_BOUNDARY,
    EXCLUDED_FUTURE_AFTER_REQUEST,
    EXCLUDED_LATE_ARRIVAL,
    EXCLUDED_OUTSIDE_WINDOW,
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


def exposure_record_key(host_id: str, room_id: str, exposed_ts: int) -> str:
    """Stable dedup/audit key for one exposure fact."""
    return f"{host_id}|{room_id}|{exposed_ts}"


def classify_exposure_record(
    *,
    exposed_ts: int,
    request_ts: int,
    window_start: int,
    window_end: int,
    arrived_ts: int | None = None,
) -> tuple[str, str]:
    """Classify one exposure record for frequency-control admission.

    Returns ``(admission_code, human_readable_reason)``.  Future-dated records
    take precedence over late-arrival classification.
    """
    if exposed_ts > request_ts:
        return (
            EXCLUDED_FUTURE_AFTER_REQUEST,
            f"exposed_ts={exposed_ts} is later than request_ts={request_ts} (future crossing)",
        )
    if arrived_ts is not None and int(arrived_ts) > request_ts:
        return (
            EXCLUDED_LATE_ARRIVAL,
            f"arrived_ts={arrived_ts} arrived after request_ts={request_ts} (late record)",
        )
    if exposed_ts == request_ts:
        return (
            EXCLUDED_AT_REQUEST_BOUNDARY,
            "exposed_ts == request_ts is the exclusive end of [window_start, request_ts)",
        )
    if not is_in_half_open_window(exposed_ts, window_start, window_end):
        return (
            EXCLUDED_OUTSIDE_WINDOW,
            f"exposed_ts={exposed_ts} lies outside [{window_start}, {window_end})",
        )
    return ADMITTED_IN_WINDOW, "inside the half-open sliding window and not future/late"


def coerce_frequency_candidate(raw: Any, request_ts: int = 0) -> DecayedRoomCandidate:
    """Adapt a ``DecayedRoomCandidate`` or minimal ops JSON dict to M4's candidate."""
    if isinstance(raw, DecayedRoomCandidate):
        return raw
    if isinstance(raw, dict):
        score = float(raw.get("decayed_score", raw.get("base_fused_score", 0.0)))
        return DecayedRoomCandidate(
            room_id=str(raw["room_id"]),
            host_id=str(raw["host_id"]),
            category=str(raw.get("category", "unknown")),
            subcategory=str(raw.get("subcategory", "")),
            channel=str(raw.get("channel", "ops_console")),
            base_fused_score=float(raw.get("base_fused_score", score)),
            stream_start_ts=int(raw.get("stream_start_ts", request_ts)),
            stream_age_minutes=float(raw.get("stream_age_minutes", 0.0)),
            freshness_factor=float(raw.get("freshness_factor", 1.0)),
            momentum_bonus=float(raw.get("momentum_bonus", 0.0)),
            decayed_score=score,
            valid_deal_count=int(raw.get("valid_deal_count", 0)),
            leaked_future_events=int(raw.get("leaked_future_events", 0)),
            epoch_version=int(raw.get("epoch_version", 1)),
            is_newcomer=bool(raw.get("is_newcomer", True)),
            newcomer_tier=str(raw.get("newcomer_tier", raw.get("tier", "tier_default"))),
            relevance_label=int(raw.get("relevance_label", 1)),
        )
    # Duck-typed object carrying the candidate attributes.
    return DecayedRoomCandidate(
        room_id=str(getattr(raw, "room_id")),
        host_id=str(getattr(raw, "host_id")),
        category=str(getattr(raw, "category", "unknown")),
        subcategory=str(getattr(raw, "subcategory", "")),
        channel=str(getattr(raw, "channel", "ops_console")),
        base_fused_score=float(getattr(raw, "base_fused_score", getattr(raw, "decayed_score", 0.0))),
        stream_start_ts=int(getattr(raw, "stream_start_ts", request_ts)),
        stream_age_minutes=float(getattr(raw, "stream_age_minutes", 0.0)),
        freshness_factor=float(getattr(raw, "freshness_factor", 1.0)),
        momentum_bonus=float(getattr(raw, "momentum_bonus", 0.0)),
        decayed_score=float(getattr(raw, "decayed_score", 0.0)),
        valid_deal_count=int(getattr(raw, "valid_deal_count", 0)),
        leaked_future_events=int(getattr(raw, "leaked_future_events", 0)),
        epoch_version=int(getattr(raw, "epoch_version", 1)),
        is_newcomer=bool(getattr(raw, "is_newcomer", True)),
        newcomer_tier=str(getattr(raw, "newcomer_tier", getattr(raw, "tier", "tier_default"))),
        relevance_label=int(getattr(raw, "relevance_label", 1)),
    )


def collect_admitted_exposures(
    *,
    viewer_id: str,
    request_ts: int,
    rule: WindowQuotaRule,
    external_history: Sequence[HostExposureEvent] | None = None,
    db: LiveSlateDatabase | None = None,
) -> dict[str, Any]:
    """Merge persisted + external records, dedup, classify, and index admitted ts.

    Returns a bundle with ``admitted_ts_by_host``, ``audits`` (list of dicts),
    ``record_totals`` and the window bounds.  Only admitted records feed the
    frequency cap/cooldown math.
    """
    window_start = request_ts - rule.window_seconds
    window_end = request_ts

    # Ordered unique stream: each item is a normalized record dict.
    stream: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    duplicate_count = 0

    if db is not None:
        for row in db.query_host_exposures(viewer_id=viewer_id):
            key = exposure_record_key(
                str(row["host_id"]), str(row["room_id"]), int(row["exposed_ts"])
            )
            arrived = row.get("arrived_ts")
            stream.append(
                {
                    "key": key,
                    "host_id": str(row["host_id"]),
                    "room_id": str(row["room_id"]),
                    "exposed_ts": int(row["exposed_ts"]),
                    "arrived_ts": None if arrived is None else int(arrived),
                    "source": "sqlite",
                }
            )

    for ev in external_history or []:
        if ev.viewer_id != viewer_id:
            continue
        key = exposure_record_key(ev.host_id, ev.room_id, ev.exposed_ts)
        stream.append(
            {
                "key": key,
                "host_id": ev.host_id,
                "room_id": ev.room_id,
                "exposed_ts": int(ev.exposed_ts),
                "arrived_ts": ev.arrived_ts,
                "source": "external",
            }
        )

    admitted_ts_by_host: dict[str, list[int]] = defaultdict(list)
    audits: list[dict[str, Any]] = []
    totals = {
        "submitted": len(stream),
        "duplicate": 0,
        ADMITTED_IN_WINDOW: 0,
        EXCLUDED_FUTURE_AFTER_REQUEST: 0,
        EXCLUDED_LATE_ARRIVAL: 0,
        EXCLUDED_AT_REQUEST_BOUNDARY: 0,
        EXCLUDED_OUTSIDE_WINDOW: 0,
    }

    for rec in stream:
        key = rec["key"]
        if key in seen_keys:
            duplicate_count += 1
            totals["duplicate"] += 1
            audits.append(
                {
                    "record_key": key,
                    "host_id": rec["host_id"],
                    "viewer_id": viewer_id,
                    "room_id": rec["room_id"],
                    "exposed_ts": rec["exposed_ts"],
                    "arrived_ts": rec["arrived_ts"],
                    "admission": DUPLICATE_RECORD,
                    "reason": "duplicate (host_id, room_id, exposed_ts) after first occurrence",
                }
            )
            continue
        seen_keys.add(key)
        admission, reason = classify_exposure_record(
            exposed_ts=rec["exposed_ts"],
            request_ts=request_ts,
            window_start=window_start,
            window_end=window_end,
            arrived_ts=rec["arrived_ts"],
        )
        totals[admission] = int(totals.get(admission, 0)) + 1
        audits.append(
            {
                "record_key": key,
                "host_id": rec["host_id"],
                "viewer_id": viewer_id,
                "room_id": rec["room_id"],
                "exposed_ts": rec["exposed_ts"],
                "arrived_ts": rec["arrived_ts"],
                "admission": admission,
                "reason": reason,
            }
        )
        if admission == ADMITTED_IN_WINDOW:
            admitted_ts_by_host[rec["host_id"]].append(rec["exposed_ts"])

    for host_id in admitted_ts_by_host:
        admitted_ts_by_host[host_id].sort()

    unique_count = len(seen_keys)
    totals["unique"] = unique_count
    return {
        "window_start": window_start,
        "window_end": window_end,
        "admitted_ts_by_host": dict(admitted_ts_by_host),
        "audits": audits,
        "record_totals": totals,
        "excluded_future_keys": [
            a["record_key"] for a in audits if a["admission"] == EXCLUDED_FUTURE_AFTER_REQUEST
        ],
        "excluded_late_keys": [
            a["record_key"] for a in audits if a["admission"] == EXCLUDED_LATE_ARRIVAL
        ],
    }


def decide_candidate_window(
    cand: DecayedRoomCandidate,
    timestamps: Sequence[int],
    request_ts: int,
    rule: WindowQuotaRule,
    window_start: int,
    window_end: int,
) -> HostEligibilityDecision:
    """Apply cap + cooldown rules for one candidate against admitted timestamps."""
    in_window = [ts for ts in timestamps if is_in_half_open_window(ts, window_start, window_end)]
    cooldown_start = request_ts - rule.cooldown_seconds
    in_cooldown = [
        ts
        for ts in timestamps
        if rule.cooldown_seconds > 0
        and is_in_half_open_window(ts, cooldown_start, window_end)
    ]
    last_ts = in_window[-1] if in_window else (sorted(timestamps)[-1] if timestamps else None)

    if len(in_window) >= rule.max_exposures_per_window:
        eligible = False
        reason = "window_cap_reached"
    elif in_cooldown:
        eligible = False
        reason = "cooldown_active"
    else:
        eligible = True
        reason = "ok"

    return HostEligibilityDecision(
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


def evaluate_host_window_eligibility(
    candidates: list[DecayedRoomCandidate],
    viewer_id: str,
    request_ts: int,
    rule: WindowQuotaRule,
    external_history: list[HostExposureEvent] | None = None,
    db: LiveSlateDatabase | None = None,
) -> WindowFilterSummary:
    """Filter candidates against per-host sliding window cap and cooldown using [start, end).

    Future-dated (``exposed_ts > request_ts``) and late-arriving records are
    excluded before any cap/cooldown counting and audited in the summary.
    """
    rule.validate()
    bundle = collect_admitted_exposures(
        viewer_id=viewer_id,
        request_ts=request_ts,
        rule=rule,
        external_history=external_history,
        db=db,
    )
    window_start = bundle["window_start"]
    window_end = bundle["window_end"]
    admitted_by_host: dict[str, list[int]] = bundle["admitted_ts_by_host"]

    decisions: list[HostEligibilityDecision] = []
    eligible_count = 0
    blocked_cap = 0
    blocked_cooldown = 0

    for cand in candidates:
        decision = decide_candidate_window(
            cand,
            admitted_by_host.get(cand.host_id, ()),
            request_ts,
            rule,
            window_start,
            window_end,
        )
        if decision.eligible:
            eligible_count += 1
        elif decision.reject_reason == "window_cap_reached":
            blocked_cap += 1
        else:
            blocked_cooldown += 1
        decisions.append(decision)

    window_version = db.max_host_window_version() if db is not None else 0
    totals = bundle["record_totals"]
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
        excluded_future_count=int(totals.get(EXCLUDED_FUTURE_AFTER_REQUEST, 0)),
        excluded_late_count=int(totals.get(EXCLUDED_LATE_ARRIVAL, 0)),
        excluded_record_keys=tuple(
            bundle["excluded_future_keys"] + bundle["excluded_late_keys"]
        ),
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
                "arrived_ts": ev.arrived_ts,
                "window_start_ts": slot_start,
                "window_end_ts": slot_end,
                "slate_id": ev.slate_id,
            }
        )
    return db.insert_host_exposures(rows)
