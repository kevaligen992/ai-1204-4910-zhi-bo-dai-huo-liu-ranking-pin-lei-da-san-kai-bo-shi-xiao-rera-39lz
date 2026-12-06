"""Stdlib ThreadingHTTPServer API and pure dispatch router for live_room_rerank."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from live_room_rerank.core.slate_store_db import LiveSlateDatabase, load_rerank_policy
from live_room_rerank.live_slate_ledger.contracts import SlatePipelineInput
from live_room_rerank.live_slate_ledger.service import LiveSlateLedgerService
from live_room_rerank.newcomer_slot_booster.contracts import NewcomerQuotaBucket
from live_room_rerank.position_ips_debiaser.contracts import RawRoomExposure


ROUTE_MANIFEST: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness probe and active policy version"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/rerank", "summary": "Execute M1..M7 rerank pipeline and commit slate"},
    {"method": "POST", "path": "/api/v1/debias/diagnose", "summary": "Run M1 IPS position bias debiasing diagnostics"},
    {"method": "POST", "path": "/api/v1/rank/invariance", "summary": "Verify M2 single-vs-padded batch invariance"},
    {"method": "POST", "path": "/api/v1/quota/preview", "summary": "Preview M6 Largest Remainder quota apportionment"},
    {"method": "GET", "path": "/api/v1/quota/<plan_id>", "summary": "Inspect persisted newcomer quota ledger"},
    {"method": "GET", "path": "/api/v1/ledger", "summary": "List recent committed live slates"},
    {"method": "GET", "path": "/api/v1/ledger/<slate_id>", "summary": "Retrieve one committed slate record"},
    {"method": "POST", "path": "/api/v1/ledger/<slate_id>/replay", "summary": "Replay & verify SHA-256 digest and conservation"},
]


class LiveRerankHttpApp:
    """Pure request dispatcher reusable in unit tests and ThreadingHTTPServer."""

    def __init__(
        self,
        db_path: str = ":memory:",
        policy_path: str | None = None,
    ) -> None:
        self.db = LiveSlateDatabase(db_path=db_path)
        self.policy = load_rerank_policy(policy_path=policy_path)
        self.ledger = LiveSlateLedgerService(db=self.db, policy=self.policy)

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request synchronously and return (status_code, json_body)."""
        verb = method.upper()
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        body = payload or {}

        try:
            if verb == "GET" and path == "/healthz":
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "live_room_rerank",
                    "policy_version": self.policy.get("policy_version", "unknown"),
                }

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": ROUTE_MANIFEST}

            if verb == "POST" and path == "/api/v1/rerank":
                pipeline_in = SlatePipelineInput.from_dict(body)
                commit = self.ledger.execute_and_commit_slate(pipeline_in)
                return HTTPStatus.OK, commit.to_dict()

            if verb == "POST" and path == "/api/v1/debias/diagnose":
                exposures = [RawRoomExposure.from_dict(c) for c in body.get("candidates", [])]
                calibrate = bool(body.get("use_channel_batch_calibration", True))
                report = self.ledger.ips_service.debias_candidates(
                    exposures, use_channel_batch_calibration=calibrate
                )
                diag = self.ledger.ips_service.diagnose_position_bias(list(report.signals))
                return HTTPStatus.OK, {"report": report.to_dict(), "diagnostics": diag}

            if verb == "POST" and path == "/api/v1/rank/invariance":
                exposures = [RawRoomExposure.from_dict(c) for c in body.get("candidates", [])]
                target_id = str(body["target_room_id"])
                ips_rep = self.ledger.ips_service.debias_candidates(exposures)
                target_sig = next(
                    (s for s in ips_rep.signals if s.room_id == target_id),
                    None,
                )
                if target_sig is None:
                    return HTTPStatus.NOT_FOUND, {"error": f"Unknown target_room_id: {target_id}"}
                inv = self.ledger.ranker_service.verify_batch_invariance(
                    target=target_sig, full_batch=list(ips_rep.signals)
                )
                return HTTPStatus.OK, inv.to_dict()

            if verb == "POST" and path == "/api/v1/quota/preview":
                buckets = [NewcomerQuotaBucket.from_dict(b) for b in body.get("buckets", [])]
                total_slots = int(body.get("total_slots", 2))
                res = self.ledger.booster_service.preview_hamilton_apportionment(
                    buckets, total_slots
                )
                return HTTPStatus.OK, res

            if verb == "GET" and path.startswith("/api/v1/quota/"):
                plan_id = path[len("/api/v1/quota/") :]
                return HTTPStatus.OK, self.ledger.booster_service.get_quota_snapshot(plan_id)

            if verb == "GET" and path == "/api/v1/ledger":
                limit = int(query.get("limit", ["20"])[0])
                commits = self.ledger.list_recent_commits(limit=limit)
                return HTTPStatus.OK, {"count": len(commits), "commits": commits}

            if verb == "POST" and path.startswith("/api/v1/ledger/") and path.endswith("/replay"):
                slate_id = path[len("/api/v1/ledger/") : -len("/replay")]
                rep = self.ledger.replay_and_audit(slate_id)
                code = HTTPStatus.OK if rep.found else HTTPStatus.NOT_FOUND
                return code, rep.to_dict()

            if verb == "GET" and path.startswith("/api/v1/ledger/"):
                slate_id = path[len("/api/v1/ledger/") :]
                rec = self.ledger.get_commit_record(slate_id)
                if rec is None:
                    return HTTPStatus.NOT_FOUND, {"error": f"Slate not found: {slate_id}"}
                return HTTPStatus.OK, rec

            return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {verb} {path}"}
        except (KeyError, ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except Exception as exc:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}


_DEFAULT_APP: LiveRerankHttpApp | None = None


def dispatch(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    app: LiveRerankHttpApp | None = None,
) -> tuple[int, dict[str, Any]]:
    """Module-level pure dispatch helper for HTTP requests."""
    global _DEFAULT_APP
    if app is not None:
        return app.dispatch(method, path, payload)
    if _DEFAULT_APP is None:
        _DEFAULT_APP = LiveRerankHttpApp(
            db_path=os.environ.get("LIVE_RERANK_DB_PATH", ":memory:")
        )
    return _DEFAULT_APP.dispatch(method, path, payload)


def _make_handler(app: LiveRerankHttpApp) -> type[BaseHTTPRequestHandler]:
    class LiveRerankRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status, data = app.dispatch("GET", self.path, None)
            self._send_json(status, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return
            status, data = app.dispatch("POST", self.path, payload)
            self._send_json(status, data)

        def log_message(self, format: str, *args: object) -> None:
            return

    return LiveRerankRequestHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | None = None,
) -> tuple[ThreadingHTTPServer, LiveRerankHttpApp]:
    resolved_db = db_path or os.environ.get("LIVE_RERANK_DB_PATH", "data/live_room_rerank.sqlite3")
    app = LiveRerankHttpApp(db_path=resolved_db)
    server = ThreadingHTTPServer((host, port), _make_handler(app))
    return server, app


def main() -> None:
    host = os.environ.get("LIVE_RERANK_HOST", "0.0.0.0")
    port = int(os.environ.get("LIVE_RERANK_PORT", "8000"))
    server, _ = create_server(host=host, port=port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
