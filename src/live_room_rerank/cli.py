"""Command-line interface for live_room_rerank (demo, degraded, rerank, quota, ledger)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from live_room_rerank.core.slate_store_db import LiveSlateDatabase, load_rerank_policy
from live_room_rerank.host_window_limiter.contracts import HostExposureEvent
from live_room_rerank.live_slate_ledger.contracts import SlatePipelineInput
from live_room_rerank.live_slate_ledger.service import LiveSlateLedgerService
from live_room_rerank.newcomer_slot_booster.contracts import NewcomerQuotaBucket
from live_room_rerank.position_ips_debiaser.contracts import RawRoomExposure
from live_room_rerank.stream_freshness_decay.contracts import DealFeedbackEvent


def _resolve_sample_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / "sample_data"
    if candidate.is_dir():
        return candidate
    return Path.cwd() / "sample_data"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def run_demo_command(db_path: str = ":memory:") -> dict[str, Any]:
    """Run two sequential normal viewer requests showing state propagation across M1..M7."""
    sample_dir = _resolve_sample_dir()
    candidates_raw = _load_json(sample_dir / "live_room_candidates.json")["candidates"]
    requests_raw = _load_json(sample_dir / "viewer_feed_requests.json")["requests"]
    history_raw = _load_json(sample_dir / "host_exposure_history.json")
    quota_raw = _load_json(sample_dir / "newcomer_quota_plan.json")

    candidates = tuple(RawRoomExposure.from_dict(c) for c in candidates_raw)
    feedback = tuple(DealFeedbackEvent.from_dict(e) for e in history_raw["deal_feedback_events"])
    seed_exposures = tuple(
        HostExposureEvent.from_dict(e) for e in history_raw["host_exposures"]
    )
    quota_buckets = tuple(NewcomerQuotaBucket.from_dict(b) for b in quota_raw["buckets"])
    plan_id = str(quota_raw["plan_id"])
    total_reserved = int(quota_raw["total_reserved_slots"])

    ledger = LiveSlateLedgerService.from_db_path(db_path=db_path)
    commits: list[dict[str, Any]] = []
    replays: list[dict[str, Any]] = []
    for idx, req in enumerate(requests_raw):
        pipeline_in = SlatePipelineInput(
            request_id=str(req["request_id"]),
            viewer_id=str(req["viewer_id"]),
            request_ts=int(req["request_ts"]),
            plan_id=plan_id,
            candidates=candidates,
            feedback_events=feedback,
            external_host_exposures=seed_exposures if idx == 0 else (),
            quota_buckets=quota_buckets,
            total_reserved_slots=total_reserved,
            slate_size=int(req.get("slate_size", 8)),
        )
        rec = ledger.execute_and_commit_slate(pipeline_in)
        replay = ledger.replay_and_audit(rec.slate_id)
        commits.append(rec.to_dict())
        replays.append(replay.to_dict())

    final_quota = ledger.booster_service.get_quota_snapshot(plan_id)
    freshness_epochs = ledger.freshness_service.load_freshness_epochs()
    ledger.db.close()
    return {
        "mode": "demo",
        "request_count": len(commits),
        "commits": commits,
        "replays": replays,
        "final_quota_snapshot": final_quota,
        "freshness_epoch_count": len(freshness_epochs),
    }


def run_degraded_command(db_path: str = ":memory:") -> dict[str, Any]:
    """Run dirty/stress batch covering extreme logits, Welford offset, future leak, zero labels, and batch invariance."""
    sample_dir = _resolve_sample_dir()
    stress = _load_json(sample_dir / "degraded_stress_batch.json")
    candidates = [RawRoomExposure.from_dict(c) for c in stress["candidates"]]
    feedback = [DealFeedbackEvent.from_dict(e) for e in stress["feedback_events"]]
    exposures = [HostExposureEvent.from_dict(e) for e in stress["host_exposures"]]
    buckets = [NewcomerQuotaBucket.from_dict(b) for b in stress["quota_buckets"]]

    ledger = LiveSlateLedgerService.from_db_path(db_path=db_path)

    # Check batch=1 vs padded batch=6 invariance on the designated target room.
    ips_full = ledger.ips_service.debias_candidates(candidates)
    target_id = str(stress["invariance_target_room_id"])
    target_sig = next(s for s in ips_full.signals if s.room_id == target_id)
    invariance_report = ledger.ranker_service.verify_batch_invariance(
        target=target_sig,
        full_batch=list(ips_full.signals),
    )

    # Check Welford stability on constant & large-offset columns.
    offset_stats, offset_z = ledger.ranker_service.standardize_column(
        "large_offset_gmv",
        [float(v) for v in stress["large_offset_feature"]],
    )
    const_stats, const_z = ledger.ranker_service.standardize_column(
        "constant_feature",
        [float(v) for v in stress["constant_feature"]],
    )

    # Run full commit on degraded batch (extreme logits ±400, future click/order leak, all-zero positives).
    pipeline_in = SlatePipelineInput(
        request_id=str(stress["request_id"]),
        viewer_id=str(stress["viewer_id"]),
        request_ts=int(stress["request_ts"]),
        plan_id=str(stress["plan_id"]),
        candidates=tuple(candidates),
        feedback_events=tuple(feedback),
        external_host_exposures=tuple(exposures),
        quota_buckets=tuple(buckets),
        total_reserved_slots=int(stress["total_reserved_slots"]),
        slate_size=int(stress["slate_size"]),
    )
    commit = ledger.execute_and_commit_slate(pipeline_in)
    all_finite = all(
        math.isfinite(e.base_boosted_score) and math.isfinite(e.marginal_gain)
        for e in commit.slate.entries
    )
    ledger.db.close()
    return {
        "mode": "degraded",
        "all_scores_finite": all_finite,
        "batch_invariance": invariance_report.to_dict(),
        "welford_large_offset": {
            "stats": offset_stats.to_dict(),
            "z_scores": [round(z, 6) for z in offset_z],
        },
        "welford_constant_feature": {
            "stats": const_stats.to_dict(),
            "z_scores": const_z,
        },
        "leaked_future_events_blocked": len(commit.leaked_event_ids),
        "leaked_event_ids": list(commit.leaked_event_ids),
        "zero_positive_metrics": commit.slate.metrics.to_dict(),
        "conservation": commit.conservation.to_dict(),
        "slate_id": commit.slate_id,
    }


def run_rerank_command(args: argparse.Namespace) -> dict[str, Any]:
    """Run one rerank request from JSON input file or default sample_data."""
    if args.input:
        payload = _load_json(Path(args.input))
        pipeline_in = SlatePipelineInput.from_dict(payload)
    else:
        sample_dir = _resolve_sample_dir()
        cands = _load_json(sample_dir / "live_room_candidates.json")["candidates"]
        reqs = _load_json(sample_dir / "viewer_feed_requests.json")["requests"]
        hist = _load_json(sample_dir / "host_exposure_history.json")
        qplan = _load_json(sample_dir / "newcomer_quota_plan.json")
        req = reqs[0]
        pipeline_in = SlatePipelineInput.from_dict(
            {
                "request_id": args.request_id or req["request_id"],
                "viewer_id": args.viewer_id or req["viewer_id"],
                "request_ts": args.request_ts if args.request_ts is not None else req["request_ts"],
                "plan_id": qplan["plan_id"],
                "candidates": cands,
                "feedback_events": hist["deal_feedback_events"],
                "external_host_exposures": hist["host_exposures"],
                "quota_buckets": qplan["buckets"],
                "total_reserved_slots": qplan["total_reserved_slots"],
                "slate_size": args.slate_size or req.get("slate_size", 8),
            }
        )
    ledger = LiveSlateLedgerService.from_db_path(db_path=args.db_path)
    commit = ledger.execute_and_commit_slate(pipeline_in)
    exported_to: str | None = None
    if args.export_path:
        exported_to = str(ledger.export_audit_snapshot(commit.slate_id, args.export_path))
    ledger.db.close()
    result = commit.to_dict()
    if exported_to:
        result["exported_path"] = exported_to
    return result


def run_quota_command(args: argparse.Namespace) -> dict[str, Any]:
    """Inspect persisted newcomer quota ledger or preview Hamilton apportionment."""
    db = LiveSlateDatabase(db_path=args.db_path)
    policy = load_rerank_policy()
    ledger = LiveSlateLedgerService(db=db, policy=policy)
    if args.preview:
        sample_dir = _resolve_sample_dir()
        qplan = _load_json(sample_dir / "newcomer_quota_plan.json")
        buckets = [NewcomerQuotaBucket.from_dict(b) for b in qplan["buckets"]]
        total = args.total_slots if args.total_slots is not None else int(qplan["total_reserved_slots"])
        res = ledger.booster_service.preview_hamilton_apportionment(buckets, total)
    else:
        res = ledger.booster_service.get_quota_snapshot(args.plan_id)
    db.close()
    return res


def run_ledger_command(args: argparse.Namespace) -> dict[str, Any]:
    """List recent slate commits or replay & verify one committed slate."""
    ledger = LiveSlateLedgerService.from_db_path(db_path=args.db_path)
    if args.slate_id:
        commit = ledger.get_commit_record(args.slate_id)
        replay = ledger.replay_and_audit(args.slate_id)
        res = {"commit": commit, "replay": replay.to_dict()}
    else:
        commits = ledger.list_recent_commits(limit=args.limit)
        res = {"count": len(commits), "commits": commits}
    ledger.db.close()
    return res


def build_parser() -> argparse.ArgumentParser:
    default_db = os.environ.get("LIVE_RERANK_DB_PATH", ":memory:")
    parser = argparse.ArgumentParser(
        prog="live_room_rerank",
        description="Live commerce feed fine ranking, freshness decay, and diversity reranking CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end demo requests with state propagation.")
    p_demo.add_argument("--db-path", default=":memory:")

    p_deg = sub.add_parser("degraded", help="Run degraded stress batch verifying all numerical & leak guards.")
    p_deg.add_argument("--db-path", default=":memory:")

    p_rerank = sub.add_parser("rerank", help="Execute a single live feed reranking request.")
    p_rerank.add_argument("--input", help="Path to JSON SlatePipelineInput file.")
    p_rerank.add_argument("--request-id", default=None)
    p_rerank.add_argument("--viewer-id", default=None)
    p_rerank.add_argument("--request-ts", type=int, default=None)
    p_rerank.add_argument("--slate-size", type=int, default=None)
    p_rerank.add_argument("--db-path", default=default_db)
    p_rerank.add_argument("--export-path", default=None)

    p_quota = sub.add_parser("quota", help="Inspect or preview newcomer quota apportionment.")
    p_quota.add_argument("--plan-id", default="plan-2026-11-prime")
    p_quota.add_argument("--preview", action="store_true")
    p_quota.add_argument("--total-slots", type=int, default=None)
    p_quota.add_argument("--db-path", default=default_db)

    p_ledger = sub.add_parser("ledger", help="List committed slates or replay a slate by ID.")
    p_ledger.add_argument("--slate-id", default=None)
    p_ledger.add_argument("--limit", type=int, default=20)
    p_ledger.add_argument("--db-path", default=default_db)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        output = run_demo_command(db_path=args.db_path)
    elif args.command == "degraded":
        output = run_degraded_command(db_path=args.db_path)
    elif args.command == "rerank":
        output = run_rerank_command(args)
    elif args.command == "quota":
        output = run_quota_command(args)
    elif args.command == "ledger":
        output = run_ledger_command(args)
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
