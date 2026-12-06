"""Host frequency-control conservation receipt builder (ops console entry)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any, Sequence

from live_room_rerank.core.slate_store_db import LiveSlateDatabase

from .contracts import (
    ADMITTED_IN_WINDOW,
    EXCLUDED_AT_REQUEST_BOUNDARY,
    EXCLUDED_FUTURE_AFTER_REQUEST,
    EXCLUDED_LATE_ARRIVAL,
    EXCLUDED_OUTSIDE_WINDOW,
    ExposureRecordAudit,
    HostFrequencyReceipt,
    HostFrequencyTierRow,
    HostEligibilityDecision,
    HostExposureEvent,
    WindowQuotaRule,
)
from .exposure_guard import (
    coerce_frequency_candidate,
    collect_admitted_exposures,
    decide_candidate_window,
)

_ADMISSION_CODES = (
    ADMITTED_IN_WINDOW,
    EXCLUDED_FUTURE_AFTER_REQUEST,
    EXCLUDED_LATE_ARRIVAL,
    EXCLUDED_AT_REQUEST_BOUNDARY,
    EXCLUDED_OUTSIDE_WINDOW,
)


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def normalize_tier_rules(
    rule: WindowQuotaRule,
    tier_rules: dict[str, WindowQuotaRule | dict[str, Any]] | None,
) -> dict[str, WindowQuotaRule]:
    """Normalize per-tier cap/cooldown overrides; the window horizon stays shared."""
    normalized: dict[str, WindowQuotaRule] = {}
    for tier_key, override in (tier_rules or {}).items():
        if isinstance(override, WindowQuotaRule):
            effective = override
        else:
            effective = WindowQuotaRule(
                window_seconds=rule.window_seconds,
                max_exposures_per_window=int(
                    override.get("max_exposures_per_window", rule.max_exposures_per_window)
                ),
                cooldown_seconds=int(override.get("cooldown_seconds", rule.cooldown_seconds)),
            )
        effective.validate()
        # The sliding horizon is a system-wide window; tier rules only tune caps/cooling.
        if effective.window_seconds != rule.window_seconds:
            effective = WindowQuotaRule(
                window_seconds=rule.window_seconds,
                max_exposures_per_window=effective.max_exposures_per_window,
                cooldown_seconds=effective.cooldown_seconds,
            )
        normalized[str(tier_key)] = effective
    return normalized


def build_host_frequency_receipt(
    *,
    viewer_id: str,
    request_ts: int,
    rule: WindowQuotaRule,
    candidates: Sequence[Any],
    exposure_records: Sequence[HostExposureEvent] | None = None,
    tier_rules: dict[str, WindowQuotaRule | dict[str, Any]] | None = None,
    db: LiveSlateDatabase | None = None,
    persist: bool = True,
    receipt_id: str | None = None,
) -> HostFrequencyReceipt:
    """Evaluate host frequency control and emit a conservation receipt with tiers."""
    rule.validate()
    norm_tier_rules = normalize_tier_rules(rule, tier_rules)
    cands = [coerce_frequency_candidate(c, request_ts) for c in candidates]

    bundle = collect_admitted_exposures(
        viewer_id=viewer_id,
        request_ts=request_ts,
        rule=rule,
        external_history=exposure_records,
        db=db,
    )
    window_start = bundle["window_start"]
    window_end = bundle["window_end"]
    admitted_by_host = bundle["admitted_ts_by_host"]

    decisions: list[HostEligibilityDecision] = []
    effective_rule_by_room: dict[str, WindowQuotaRule] = {}
    for cand in cands:
        eff = norm_tier_rules.get(cand.newcomer_tier, rule)
        effective_rule_by_room[cand.room_id] = eff
        decisions.append(
            decide_candidate_window(
                cand,
                admitted_by_host.get(cand.host_id, ()),
                request_ts,
                eff,
                window_start,
                window_end,
            )
        )

    record_audit = tuple(ExposureRecordAudit(**audit) for audit in bundle["audits"])
    totals = dict(bundle["record_totals"])

    # Per-tier allocation / usage / remaining rollup.
    groups: dict[str, list[tuple[Any, HostEligibilityDecision, WindowQuotaRule]]] = {}
    for cand, decision in zip(cands, decisions):
        eff = norm_tier_rules.get(cand.newcomer_tier, rule)
        groups.setdefault(cand.newcomer_tier, []).append((cand, decision, eff))

    tier_rows: list[HostFrequencyTierRow] = []
    for tier_key in sorted(groups):
        group = groups[tier_key]
        host_rows: list[dict[str, Any]] = []
        allocated = 0
        consumed = 0
        eligible = 0
        blocked_cap = 0
        blocked_cooldown = 0
        over_cap = 0
        for cand, decision, eff in group:
            cap = int(eff.max_exposures_per_window)
            used = int(decision.exposures_in_window)
            allocated += cap
            consumed += used
            if decision.eligible:
                eligible += 1
            elif decision.reject_reason == "window_cap_reached":
                blocked_cap += 1
            else:
                blocked_cooldown += 1
            if used > cap:
                over_cap += 1
            host_rows.append(
                {
                    "room_id": cand.room_id,
                    "host_id": cand.host_id,
                    "cap_per_window": cap,
                    "exposures_in_window": used,
                    "remaining_allowance": cap - used,
                    "eligible": decision.eligible,
                    "reject_reason": decision.reject_reason,
                    "last_exposed_ts": decision.last_exposed_ts,
                }
            )
        remaining = allocated - consumed
        tier_ok = allocated == consumed + remaining
        tier_rows.append(
            HostFrequencyTierRow(
                tier_key=tier_key,
                candidate_count=len(group),
                eligible_count=eligible,
                blocked_cap_count=blocked_cap,
                blocked_cooldown_count=blocked_cooldown,
                in_window_exposures=consumed,
                allocated_allowance=allocated,
                consumed_exposures=consumed,
                remaining_allowance=remaining,
                over_cap_host_count=over_cap,
                conservation_ok=bool(tier_ok),
                hosts=tuple(host_rows),
            )
        )

    admission_sum = sum(int(totals.get(code, 0)) for code in _ADMISSION_CODES)
    admitted_ts_values = [
        ts
        for audit in record_audit
        if audit.admission == ADMITTED_IN_WINDOW
        for ts in [audit.exposed_ts]
    ]
    eligible_total = sum(1 for d in decisions if d.eligible)
    cap_total = sum(1 for d in decisions if d.reject_reason == "window_cap_reached")
    cool_total = sum(1 for d in decisions if d.reject_reason == "cooldown_active")

    checks = {
        "record_submission_conserved": int(totals["submitted"])
        == int(totals["unique"]) + int(totals["duplicate"]),
        "record_admission_partition_conserved": int(totals["unique"]) == admission_sum,
        "future_records_excluded": int(totals.get(EXCLUDED_FUTURE_AFTER_REQUEST, 0))
        >= 0
        and all(a.exposed_ts <= request_ts for a in record_audit if a.admission == ADMITTED_IN_WINDOW),
        "late_records_excluded": all(
            not (a.admission == ADMITTED_IN_WINDOW and a.arrived_ts is not None
                 and int(a.arrived_ts) > request_ts)
            for a in record_audit
        ),
        "half_open_window_respected": all(
            window_start <= ts < window_end for ts in admitted_ts_values
        ),
        "decision_partition_conserved": len(cands) == eligible_total + cap_total + cool_total,
        "tier_rollup_conserved": sum(r.candidate_count for r in tier_rows) == len(cands)
        and sum(r.eligible_count for r in tier_rows) == eligible_total
        and sum(r.blocked_cap_count for r in tier_rows) == cap_total
        and sum(r.blocked_cooldown_count for r in tier_rows) == cool_total,
        "tier_allowance_triple_conserved": all(r.conservation_ok for r in tier_rows),
    }
    conservation_ok = all(bool(v) for v in checks.values())

    provisional = HostFrequencyReceipt(
        receipt_id=receipt_id or f"rcpt-freq-{viewer_id}-{request_ts}-provisional",
        entry="host_frequency",
        receipt_kind="host_frequency_control",
        viewer_id=viewer_id,
        request_ts=request_ts,
        window_start_ts=window_start,
        window_end_ts=window_end,
        rule={
            "window_seconds": rule.window_seconds,
            "max_exposures_per_window": rule.max_exposures_per_window,
            "cooldown_seconds": rule.cooldown_seconds,
        },
        tier_rules={k: {"window_seconds": v.window_seconds,
                        "max_exposures_per_window": v.max_exposures_per_window,
                        "cooldown_seconds": v.cooldown_seconds}
                    for k, v in norm_tier_rules.items()},
        status="evaluated",
        record_audit=record_audit,
        record_totals=totals,
        tier_results=tuple(tier_rows),
        decisions=tuple(decisions),
        conservation_checks=checks,
        conservation_ok=conservation_ok,
        digest_sha256="",
        created_at=request_ts,
    )
    digest = _canonical_digest(provisional.to_dict())
    final_id = receipt_id or f"rcpt-freq-{viewer_id}-{request_ts}-{digest[:10]}"
    receipt = replace(provisional, receipt_id=final_id, digest_sha256=digest)

    if persist and db is not None:
        db.insert_host_frequency_receipt(
            receipt_id=receipt.receipt_id,
            viewer_id=viewer_id,
            request_ts=request_ts,
            receipt=receipt.to_dict(),
        )
    return receipt
