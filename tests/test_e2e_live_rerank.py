"""End-to-end integration tests covering full pipeline, CLI commands, and HTTP API dispatch."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from live_room_rerank import cli
from live_room_rerank.api import LiveRerankHttpApp


SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestEndToEndLiveRerank(unittest.TestCase):
    def test_cli_demo_executes_full_stateful_pipeline(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["demo"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "demo")
        self.assertEqual(data["request_count"], 2)
        self.assertTrue(data["commits"][0]["conservation"]["all_passed"])
        self.assertTrue(data["commits"][1]["conservation"]["all_passed"])
        self.assertTrue(data["replays"][0]["digest_match"])
        self.assertTrue(data["replays"][1]["digest_match"])
        self.assertGreater(data["freshness_epoch_count"], 0)

    def test_cli_degraded_passes_all_numerical_and_leak_guards(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["degraded"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "degraded")
        self.assertTrue(data["all_scores_finite"])
        self.assertTrue(data["batch_invariance"]["is_invariant"])
        self.assertEqual(data["batch_invariance"]["abs_diff"], 0.0)
        self.assertEqual(data["welford_constant_feature"]["z_scores"], [0.0, 0.0, 0.0, 0.0])
        self.assertGreaterEqual(data["leaked_future_events_blocked"], 3)
        self.assertFalse(data["zero_positive_metrics"]["has_positive_labels"])
        self.assertEqual(data["zero_positive_metrics"]["ndcg_at_k"], 0.0)
        self.assertTrue(data["conservation"]["all_passed"])

    def test_cli_rerank_quota_and_ledger_with_persistent_sqlite_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "cli_e2e.sqlite3")
            export_file = str(Path(tmp) / "slate_export.json")

            out1 = io.StringIO()
            with redirect_stdout(out1):
                self.assertEqual(
                    cli.main(["rerank", "--db-path", db_file, "--export-path", export_file]),
                    0,
                )
            commit = json.loads(out1.getvalue())
            slate_id = commit["slate_id"]
            self.assertTrue(Path(export_file).is_file())

            out2 = io.StringIO()
            with redirect_stdout(out2):
                self.assertEqual(
                    cli.main(["quota", "--db-path", db_file, "--plan-id", "plan-2026-11-prime"]),
                    0,
                )
            quota_snap = json.loads(out2.getvalue())
            self.assertEqual(quota_snap["total_allocated"], 5)

            out3 = io.StringIO()
            with redirect_stdout(out3):
                self.assertEqual(
                    cli.main(["ledger", "--db-path", db_file, "--slate-id", slate_id]),
                    0,
                )
            ledger_res = json.loads(out3.getvalue())
            self.assertTrue(ledger_res["replay"]["digest_match"])

    def test_http_dispatch_healthz_and_routes(self) -> None:
        app = LiveRerankHttpApp(db_path=":memory:")
        status, body = app.dispatch("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

        r_status, r_body = app.dispatch("GET", "/routes")
        self.assertEqual(r_status, 200)
        paths = {route["path"] for route in r_body["routes"]}
        self.assertIn("/api/v1/rerank", paths)
        self.assertIn("/api/v1/ledger/<slate_id>/replay", paths)

    def test_http_dispatch_full_rerank_ledger_and_replay_flow(self) -> None:
        app = LiveRerankHttpApp(db_path=":memory:")
        cands = json.loads((SAMPLE_DIR / "live_room_candidates.json").read_text(encoding="utf-8"))["candidates"]
        hist = json.loads((SAMPLE_DIR / "host_exposure_history.json").read_text(encoding="utf-8"))
        qplan = json.loads((SAMPLE_DIR / "newcomer_quota_plan.json").read_text(encoding="utf-8"))

        payload = {
            "request_id": "http_req_01",
            "viewer_id": "viewer_http_1",
            "request_ts": 1764835200,
            "plan_id": qplan["plan_id"],
            "candidates": cands,
            "feedback_events": hist["deal_feedback_events"],
            "external_host_exposures": hist["host_exposures"],
            "quota_buckets": qplan["buckets"],
            "total_reserved_slots": qplan["total_reserved_slots"],
            "slate_size": 8,
        }
        status, commit = app.dispatch("POST", "/api/v1/rerank", payload)
        self.assertEqual(status, 200)
        self.assertTrue(commit["conservation"]["all_passed"])
        slate_id = commit["slate_id"]

        l_status, l_body = app.dispatch("GET", "/api/v1/ledger")
        self.assertEqual(l_status, 200)
        self.assertEqual(l_body["count"], 1)

        d_status, d_body = app.dispatch("GET", f"/api/v1/ledger/{slate_id}")
        self.assertEqual(d_status, 200)
        self.assertEqual(d_body["slate_id"], slate_id)

        rep_status, rep_body = app.dispatch("POST", f"/api/v1/ledger/{slate_id}/replay")
        self.assertEqual(rep_status, 200)
        self.assertTrue(rep_body["digest_match"])

        q_status, q_body = app.dispatch("GET", f"/api/v1/quota/{qplan['plan_id']}")
        self.assertEqual(q_status, 200)
        self.assertEqual(q_body["total_allocated"], 5)

    def test_http_dispatch_invariance_quota_preview_and_404(self) -> None:
        app = LiveRerankHttpApp(db_path=":memory:")
        stress = json.loads((SAMPLE_DIR / "degraded_stress_batch.json").read_text(encoding="utf-8"))

        inv_status, inv_body = app.dispatch(
            "POST",
            "/api/v1/rank/invariance",
            {
                "candidates": stress["candidates"],
                "target_room_id": stress["invariance_target_room_id"],
            },
        )
        self.assertEqual(inv_status, 200)
        self.assertTrue(inv_body["is_invariant"])

        qp_status, qp_body = app.dispatch(
            "POST",
            "/api/v1/quota/preview",
            {"buckets": stress["quota_buckets"], "total_slots": 7},
        )
        self.assertEqual(qp_status, 200)
        self.assertEqual(qp_body["sum_allocated"], 7)

        nf_status, _ = app.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(nf_status, 404)


if __name__ == "__main__":
    unittest.main()
