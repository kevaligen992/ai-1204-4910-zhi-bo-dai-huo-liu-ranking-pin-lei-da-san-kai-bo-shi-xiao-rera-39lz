"""Cross-module live slate reconciliation, conservation audit, and replay verification."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from live_room_rerank.category_dpp_reranker.contracts import RerankedLiveSlate
from live_room_rerank.category_dpp_reranker.service import CategoryDppRerankerService
from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.gmv_watch_ranker.service import GmvWatchRankerService
from live_room_rerank.host_window_limiter.contracts import HostExposureEvent
from live_room_rerank.host_window_limiter.service import HostWindowLimiterService
from live_room_rerank.newcomer_slot_booster.contracts import (
    NewcomerQuotaBucket,
    QuotaDecrementReceipt,
)
from live_room_rerank.newcomer_slot_booster.service import NewcomerSlotBoosterService
from live_room_rerank.position_ips_debiaser.service import PositionIpsDebiasService
from live_room_rerank.stream_freshness_decay.service import StreamFreshnessDecayService

from .contracts import (
    ConservationAudit,
    ReplayAuditReport,
    SlateCommitRecord,
    SlatePipelineInput,
)


def compute_canonical_digest(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 digest over canonical JSON representation."""
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def build_slate_id(request_id: str, viewer_id: str, request_ts: int) -> str:
    """Construct a deterministic human-readable slate identifier."""
    suffix = hashlib.sha256(f"{request_id}|{viewer_id}|{request_ts}".encode("utf-8")).hexdigest()[:8]
    return f"slate-{request_id}-{suffix}"


def reconcile_slate_conservation(
    slate: RerankedLiveSlate,
    quota_receipt: QuotaDecrementReceipt,
    leaked_count: int,
    host_blocked_count: int,
    diversity_ok: bool,
) -> ConservationAudit:
    """Check slot conservation, host uniqueness, and exact newcomer quota reconciliation."""
    notes: list[str] = []
    sum_cats = sum(slate.category_counts.values())
    slot_count_match = len(slate.entries) == sum_cats
    if not slot_count_match:
        notes.append(f"Slate length {len(slate.entries)} != category sum {sum_cats}")

    hosts = [e.host_id for e in slate.entries]
    unique_hosts = len(hosts) == len(set(hosts))
    if not unique_hosts:
        notes.append("Duplicate host_id detected inside single committed slate")

    quota_usage_matches = (
        quota_receipt.consumed_delta_by_bucket == slate.newcomer_usage_by_bucket
        and sum(slate.newcomer_usage_by_bucket.values()) == slate.newcomer_slots_filled
    )
    if not quota_usage_matches:
        notes.append("Committed newcomer quota decrement diverges from slate filled buckets")

    if not quota_receipt.conservation_ok:
        notes.append("Quota ledger conservation check failed (allocated != consumed + remaining)")

    if not diversity_ok:
        notes.append("Category sliding window had to relax due to narrow candidate pool")

    all_passed = (
        slot_count_match
        and unique_hosts
        and quota_receipt.conservation_ok
        and quota_usage_matches
    )
    return ConservationAudit(
        slot_count_match=slot_count_match,
        unique_hosts_in_slate=unique_hosts,
        quota_conservation_ok=quota_receipt.conservation_ok,
        quota_usage_matches_slate=quota_usage_matches,
        diversity_ok=diversity_ok,
        temporal_leak_blocked_count=leaked_count,
        host_window_blocked_count=host_blocked_count,
        all_passed=all_passed,
        notes=tuple(notes),
    )


def execute_rerank_pipeline_and_commit(
    pipeline_input: SlatePipelineInput,
    db: LiveSlateDatabase,
    ips_service: PositionIpsDebiasService,
    ranker_service: GmvWatchRankerService,
    freshness_service: StreamFreshnessDecayService,
    limiter_service: HostWindowLimiterService,
    booster_service: NewcomerSlotBoosterService,
    reranker_service: CategoryDppRerankerService,
) -> SlateCommitRecord:
    """Execute full M1 -> M2 -> M3 -> M4 -> M6 -> M5 -> M7 stateful propagation and commit."""
    # M1: Position bias IPS debiasing & multi-channel calibration
    ips_report = ips_service.debias_candidates(
        list(pipeline_input.candidates),
        use_channel_batch_calibration=pipeline_input.use_channel_batch_calibration,
    )
    ips_diag = ips_service.diagnose_position_bias(list(ips_report.signals))

    # M2: Multi-objective click/watch/GMV ranking
    ranking_res = ranker_service.score_candidates(list(ips_report.signals))

    # M3: Broadcast freshness half-life decay + future leakage guard (persists freshness_epochs)
    freshness_res = freshness_service.apply_freshness_decay(
        ranked_candidates=list(ranking_res.candidates),
        feedback_events=list(pipeline_input.feedback_events),
        request_ts=pipeline_input.request_ts,
    )

    # M4: Host sliding exposure window & cooldown eligibility filter
    window_summary = limiter_service.filter_eligible_rooms(
        candidates=list(freshness_res.candidates),
        viewer_id=pipeline_input.viewer_id,
        request_ts=pipeline_input.request_ts,
        external_history=list(pipeline_input.external_host_exposures),
    )
    host_blocked_count = (
        window_summary.blocked_by_cap_count + window_summary.blocked_by_cooldown_count
    )

    # M6: Cold-start newcomer quota apportionment & candidate boost
    buckets = list(pipeline_input.quota_buckets)
    if not buckets:
        tiers = sorted({d.newcomer_tier for d in window_summary.decisions if d.is_newcomer})
        if tiers:
            buckets = [NewcomerQuotaBucket(bucket_key=t, weight=1.0) for t in tiers]

    quota_plan = booster_service.allocate_and_boost(
        plan_id=pipeline_input.plan_id,
        decisions=list(window_summary.decisions),
        buckets=buckets,
        request_ts=pipeline_input.request_ts,
        total_reserved_slots=pipeline_input.total_reserved_slots,
    )

    # M5: Category sliding-window DPP diversity rerank respecting newcomer quotas
    reranked_slate = reranker_service.rerank_slate(
        candidates=list(quota_plan.candidates),
        remaining_newcomer_by_bucket=quota_plan.remaining_by_bucket,
        slate_size_override=pipeline_input.slate_size,
    )
    diversity_audit = reranker_service.verify_window_diversity(list(reranked_slate.entries))

    # Feedback 1: Decrement consumed newcomer quotas transactionally in SQLite WAL
    quota_receipt = booster_service.commit_quota_usage(
        plan_id=pipeline_input.plan_id,
        usage_by_bucket=reranked_slate.newcomer_usage_by_bucket,
        request_ts=pipeline_input.request_ts,
    )

    # Feedback 2: Persist committed slate exposures to host_exposure_windows in SQLite WAL
    slate_id = build_slate_id(
        pipeline_input.request_id, pipeline_input.viewer_id, pipeline_input.request_ts
    )
    new_exposures = [
        HostExposureEvent(
            host_id=entry.host_id,
            viewer_id=pipeline_input.viewer_id,
            room_id=entry.room_id,
            exposed_ts=pipeline_input.request_ts,
            slate_id=slate_id,
        )
        for entry in reranked_slate.entries
    ]
    new_window_version = limiter_service.record_host_exposures(new_exposures)

    # Reconcile conservation & persist commit record
    conservation = reconcile_slate_conservation(
        slate=reranked_slate,
        quota_receipt=quota_receipt,
        leaked_count=freshness_res.total_leaked_future_events,
        host_blocked_count=host_blocked_count,
        diversity_ok=bool(diversity_audit["diversity_ok"]),
    )

    canonical_payload = {
        "slate_id": slate_id,
        "request_id": pipeline_input.request_id,
        "viewer_id": pipeline_input.viewer_id,
        "request_ts": pipeline_input.request_ts,
        "plan_id": pipeline_input.plan_id,
        "freshness_epoch_max": freshness_res.max_epoch_version,
        "host_window_version": new_window_version,
        "quota_version": quota_receipt.quota_version,
        "slate": reranked_slate.to_dict(),
        "conservation": conservation.to_dict(),
        "quota_receipt": quota_receipt.to_dict(),
        "leaked_event_ids": list(freshness_res.leaked_event_ids),
    }
    digest = compute_canonical_digest(canonical_payload)

    db.insert_slate_commit(
        {
            "slate_id": slate_id,
            "request_id": pipeline_input.request_id,
            "viewer_id": pipeline_input.viewer_id,
            "request_ts": pipeline_input.request_ts,
            "plan_id": pipeline_input.plan_id,
            "freshness_epoch_max": freshness_res.max_epoch_version,
            "host_window_version": new_window_version,
            "quota_version": quota_receipt.quota_version,
            "slate_size": len(reranked_slate.entries),
            "newcomer_slots_filled": reranked_slate.newcomer_slots_filled,
            "conservation_passed": conservation.all_passed,
            "digest_sha256": digest,
            "payload": canonical_payload,
            "created_at": pipeline_input.request_ts,
        }
    )

    return SlateCommitRecord(
        slate_id=slate_id,
        request_id=pipeline_input.request_id,
        viewer_id=pipeline_input.viewer_id,
        request_ts=pipeline_input.request_ts,
        plan_id=pipeline_input.plan_id,
        freshness_epoch_max=freshness_res.max_epoch_version,
        host_window_version=new_window_version,
        quota_version=quota_receipt.quota_version,
        slate=reranked_slate,
        conservation=conservation,
        quota_receipt=quota_receipt,
        ips_diagnostics=ips_diag,
        batch_feature_stats=ranking_res.feature_stats,
        leaked_event_ids=freshness_res.leaked_event_ids,
        digest_sha256=digest,
    )


def verify_persisted_slate_replay(
    slate_id: str,
    db: LiveSlateDatabase,
    booster_service: NewcomerSlotBoosterService,
) -> ReplayAuditReport:
    """Reload a committed slate from SQLite WAL and verify its SHA-256 digest and conservation."""
    stored = db.fetch_slate_commit(slate_id)
    if stored is None:
        return ReplayAuditReport(
            slate_id=slate_id,
            found=False,
            stored_digest="",
            recomputed_digest="",
            digest_match=False,
            conservation_passed=False,
            stored_quota_version=0,
            current_quota_snapshot={},
        )
    recomputed = compute_canonical_digest(stored["payload"])
    quota_snap = booster_service.get_quota_snapshot(str(stored["plan_id"]))
    return ReplayAuditReport(
        slate_id=slate_id,
        found=True,
        stored_digest=str(stored["digest_sha256"]),
        recomputed_digest=recomputed,
        digest_match=(recomputed == str(stored["digest_sha256"])),
        conservation_passed=bool(stored["conservation_passed"]),
        stored_quota_version=int(stored["quota_version"]),
        current_quota_snapshot=quota_snap,
    )
