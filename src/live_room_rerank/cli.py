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
from live_room_rerank.newcomer_slot_booster.contracts import (
    NewcomerQuotaBucket,
    ReductionTargetBelowConsumedError,
    StalePlanVersionError,
)
from live_room_rerank.ops_console.service import OpsConsoleService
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


def run_ops_demo_command(db_path: str = ":memory:") -> dict[str, Any]:
    """Demonstrate the ops console reduction caliber, CAS, rejection and frequency guard."""
    sample_dir = _resolve_sample_dir()
    qplan = _load_json(sample_dir / "newcomer_quota_plan.json")
    buckets = [NewcomerQuotaBucket.from_dict(b) for b in qplan["buckets"]]
    plan_id = str(qplan["plan_id"])
    base_ts = 1764840000

    ops = OpsConsoleService.from_db_path(db_path=db_path)
    # Seed the plan at total=5 with the sample tier mix, then simulate consumed usage.
    ops.booster.allocate_and_boost(
        plan_id=plan_id,
        decisions=[],
        buckets=buckets,
        request_ts=base_ts,
        total_reserved_slots=int(qplan["total_reserved_slots"]),
    )
    ops.booster.commit_quota_usage(
        plan_id=plan_id,
        usage_by_bucket={"tier_seed": 1, "tier_growth": 1},
        request_ts=base_ts + 10,
    )
    snapshot_before = ops.get_plan_snapshot(plan_id)
    current_version = int(snapshot_before["plan_version"])

    # 1) Plan entry: target 1 < consumed total 2 -> default consumed-floor emergency stop-loss.
    floor_receipt = ops.reduce_plan_budget(
        {
            "plan_id": plan_id,
            "request_ts": base_ts + 20,
            "target_total": 1,
            "expected_version": current_version,
            "buckets": [b.to_dict() for b in buckets],
            "operator": "ops-demo",
        }
    ).to_dict()

    # 2) Stale concurrent submission carrying the pre-reduction version -> rejected (409 class).
    stale_result: dict[str, Any]
    try:
        ops.reduce_plan_budget(
            {
                "plan_id": plan_id,
                "request_ts": base_ts + 30,
                "target_total": 0,
                "expected_version": current_version,
                "buckets": [b.to_dict() for b in buckets],
            }
        )
        stale_result = {"rejected": False, "error": "stale submission was unexpectedly accepted"}
    except StalePlanVersionError as exc:
        stale_result = {
            "rejected": True,
            "error_code": "stale_plan_version",
            "error": str(exc),
            "expected_version": exc.expected_version,
            "current_version": exc.current_version,
        }

    # 3) Strict reject caliber on a second plan whose target is below consumed.
    strict_buckets = [
        NewcomerQuotaBucket("tier_seed", weight=0.5, min_slots=1, max_slots=3),
        NewcomerQuotaBucket("tier_growth", weight=0.5, min_slots=1, max_slots=3),
    ]
    ops.booster.allocate_and_boost(
        plan_id="plan-ops-strict-demo",
        decisions=[],
        buckets=strict_buckets,
        request_ts=base_ts,
        total_reserved_slots=3,
    )
    ops.booster.commit_quota_usage(
        "plan-ops-strict-demo", {"tier_seed": 1}, base_ts + 10
    )
    strict_result: dict[str, Any]
    try:
        ops.reduce_plan_budget(
            {
                "plan_id": "plan-ops-strict-demo",
                "request_ts": base_ts + 20,
                "target_total": 0,
                "mode": "reject_below_consumed",
                "buckets": [b.to_dict() for b in strict_buckets],
            }
        )
        strict_result = {"rejected": False, "error": "strict order was unexpectedly applied"}
    except ReductionTargetBelowConsumedError as exc:
        strict_result = {
            "rejected": True,
            "error_code": "reduction_target_below_consumed",
            "error": str(exc),
            "receipt": exc.receipt.to_dict() if exc.receipt is not None else None,
        }
    strict_snapshot = ops.get_plan_snapshot("plan-ops-strict-demo")

    # 4) Host frequency entry: future-dated and late-arriving records must not count.
    freq_request = _load_json(sample_dir / "ops_host_frequency_request.json")
    frequency_receipt = ops.host_frequency_receipt(freq_request)

    orders = ops.list_plan_reduction_orders(plan_id, limit=10)
    ops.db.close()
    return {
        "mode": "ops-demo",
        "settled_caliber": {
            "default_mode": ops.default_reduction_mode,
            "caliber": (
                "consumed per tier is a hard floor; target>=consumed redistributes the "
                "discretionary remainder by original weights via Largest Remainder; "
                "target<consumed floors at consumed total under floor_at_consumed "
                "(emergency stop-loss) or is rejected under reject_below_consumed; "
                "plan version CAS rejects stale rewrites."
            ),
        },
        "plan_snapshot_before": snapshot_before,
        "plan_floor_reduction_receipt": floor_receipt,
        "stale_submission": stale_result,
        "strict_reject": strict_result,
        "strict_plan_snapshot_after_reject": strict_snapshot,
        "host_frequency_receipt": frequency_receipt,
        "reduction_orders": orders,
    }


def run_ops_reduce_command(args: argparse.Namespace) -> dict[str, Any]:
    """Submit one plan-entry reduction order from a JSON input file or CLI flags."""
    ops = OpsConsoleService.from_db_path(db_path=args.db_path)
    sample_dir = _resolve_sample_dir()
    qplan = _load_json(sample_dir / "newcomer_quota_plan.json")
    if args.input:
        payload = _load_json(Path(args.input))
    else:
        payload: dict[str, Any] = {
            "plan_id": args.plan_id or qplan["plan_id"],
            "request_ts": args.request_ts,
            "mode": args.mode,
            "operator": args.operator,
            "dry_run": args.dry_run,
        }
        if args.target_total is not None:
            payload["target_total"] = args.target_total
        if args.reduce_by is not None:
            payload["reduce_by"] = args.reduce_by
        if args.expected_version is not None:
            payload["expected_version"] = args.expected_version
        buckets_file = Path(args.buckets_file) if args.buckets_file else sample_dir / "newcomer_quota_plan.json"
        payload["buckets"] = _load_json(buckets_file)["buckets"] if buckets_file.exists() else []

    if args.seed_sample:
        seed_buckets = [NewcomerQuotaBucket.from_dict(b) for b in payload.get("buckets", [])]
        if not seed_buckets:
            seed_buckets = [NewcomerQuotaBucket.from_dict(b) for b in qplan["buckets"]]
            payload["buckets"] = qplan["buckets"]
        seed_ts = int(payload.get("request_ts", args.request_ts)) - 100
        ops.booster.allocate_and_boost(
            plan_id=str(payload["plan_id"]),
            decisions=[],
            buckets=seed_buckets,
            request_ts=seed_ts,
            total_reserved_slots=int(qplan.get("total_reserved_slots", 5)),
        )
        if args.seed_usage:
            usage = json.loads(args.seed_usage)
            ops.booster.commit_quota_usage(str(payload["plan_id"]), usage, seed_ts + 10)

    receipt = ops.reduce_plan_budget(payload)
    orders = ops.list_plan_reduction_orders(receipt.plan_id, limit=5)
    ops.db.close()
    return {"receipt": receipt.to_dict(), "recent_orders": orders}


def run_ops_frequency_command(args: argparse.Namespace) -> dict[str, Any]:
    """Run the host frequency-control entry from a JSON request file or record files."""
    ops = OpsConsoleService.from_db_path(db_path=args.db_path)
    if args.input:
        payload = _load_json(Path(args.input))
    else:
        exposures = _load_json(Path(args.exposures_file)) if args.exposures_file else []
        if isinstance(exposures, dict):
            exposures = exposures.get("exposures", [])
        hosts = _load_json(Path(args.hosts_file)) if args.hosts_file else []
        if isinstance(hosts, dict):
            hosts = hosts.get("candidates", hosts.get("hosts", []))
        payload = {
            "viewer_id": args.viewer_id,
            "request_ts": args.request_ts,
            "exposures": exposures,
            "candidates": hosts,
        }
        if args.window_seconds is not None:
            payload["window_seconds"] = args.window_seconds
        if args.max_exposures is not None:
            payload["max_exposures_per_window"] = args.max_exposures
        if args.cooldown_seconds is not None:
            payload["cooldown_seconds"] = args.cooldown_seconds
    receipt = ops.host_frequency_receipt(payload)
    ops.db.close()
    return receipt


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

    p_ops_demo = sub.add_parser(
        "ops-demo",
        help="Demo the ops console reduction caliber, CAS stale rejection, strict reject and frequency guard.",
    )
    p_ops_demo.add_argument("--db-path", default=":memory:")

    p_ops_reduce = sub.add_parser(
        "ops-reduce", help="Plan entry: reduce a newcomer quota plan and print the conservation receipt."
    )
    p_ops_reduce.add_argument("--input", help="Path to an OpsPlanReductionCommand JSON file.")
    p_ops_reduce.add_argument("--plan-id", default="plan-2026-11-prime")
    p_ops_reduce.add_argument("--request-ts", type=int, default=1764840000)
    p_ops_reduce.add_argument("--target-total", type=int, default=None)
    p_ops_reduce.add_argument("--reduce-by", type=int, default=None)
    p_ops_reduce.add_argument("--expected-version", type=int, default=None)
    p_ops_reduce.add_argument(
        "--mode", choices=["floor_at_consumed", "reject_below_consumed"], default="floor_at_consumed"
    )
    p_ops_reduce.add_argument("--operator", default="cli-ops")
    p_ops_reduce.add_argument("--dry-run", action="store_true")
    p_ops_reduce.add_argument("--buckets-file", default=None)
    p_ops_reduce.add_argument("--seed-sample", action="store_true", help="Seed the sample plan before reducing.")
    p_ops_reduce.add_argument("--seed-usage", default=None, help='JSON usage, e.g. \'{"tier_seed": 1}\'.')
    p_ops_reduce.add_argument("--db-path", default=default_db)

    p_ops_freq = sub.add_parser(
        "ops-frequency", help="Host frequency entry: build the conservation receipt with late/future guard."
    )
    p_ops_freq.add_argument("--input", help="Path to an OpsHostFrequencyCommand JSON file.")
    p_ops_freq.add_argument("--viewer-id", default="viewer_8821")
    p_ops_freq.add_argument("--request-ts", type=int, default=1764840000)
    p_ops_freq.add_argument("--exposures-file", default=None)
    p_ops_freq.add_argument("--hosts-file", default=None)
    p_ops_freq.add_argument("--window-seconds", type=int, default=None)
    p_ops_freq.add_argument("--max-exposures", type=int, default=None)
    p_ops_freq.add_argument("--cooldown-seconds", type=int, default=None)
    p_ops_freq.add_argument("--db-path", default=default_db)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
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
        elif args.command == "ops-demo":
            output = run_ops_demo_command(db_path=args.db_path)
        elif args.command == "ops-reduce":
            output = run_ops_reduce_command(args)
        elif args.command == "ops-frequency":
            output = run_ops_frequency_command(args)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except StalePlanVersionError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_code": "stale_plan_version",
                    "error": str(exc),
                    "plan_id": exc.plan_id,
                    "expected_version": exc.expected_version,
                    "current_version": exc.current_version,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 3
    except ReductionTargetBelowConsumedError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_code": "reduction_target_below_consumed",
                    "error": str(exc),
                    "plan_id": exc.plan_id,
                    "receipt": exc.receipt.to_dict() if exc.receipt is not None else None,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 4
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
