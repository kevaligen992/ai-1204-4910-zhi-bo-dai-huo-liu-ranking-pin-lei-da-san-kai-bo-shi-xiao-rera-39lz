"""SQLite WAL state persistence and atomic JSON export for live room reranking."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


DEFAULT_POLICY_REL_PATH = Path("configs/live_rerank_policy.json")


class OptimisticVersionConflict(RuntimeError):
    """Raised when a conditional write loses the plan-level version CAS race."""

    def __init__(self, scope: str, expected_version: int | None, current_version: int) -> None:
        self.scope = scope
        self.expected_version = expected_version
        self.current_version = current_version
        super().__init__(
            f"Stale write on {scope}: expected_version={expected_version}, "
            f"current_version={current_version}"
        )


def atomic_write_json(target_path: str | Path, payload: dict[str, Any]) -> Path:
    """Persist JSON via same-directory temporary file and os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.stem}_",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dest


def load_rerank_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Load reranking thresholds and weights from JSON config."""
    candidates: list[Path] = []
    if policy_path is not None:
        candidates.append(Path(policy_path))
    env_path = os.environ.get("LIVE_RERANK_POLICY_PATH")
    if env_path:
        candidates.append(Path(env_path))
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / DEFAULT_POLICY_REL_PATH)
    candidates.append(Path.cwd() / DEFAULT_POLICY_REL_PATH)
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"Unable to locate live rerank policy JSON in {[str(p) for p in candidates]}"
    )


class LiveSlateDatabase:
    """Thread-safe SQLite WAL repository shared across stateful rerank modules."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = ":memory:" if self._is_memory else str(Path(db_path))
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._shared_conn: sqlite3.Connection | None = None
        if self._is_memory:
            self._shared_conn = self._open_connection()
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Provide an atomic SQLite transaction context."""
        if self._shared_conn is not None:
            conn = self._shared_conn
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return
        conn = self._open_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS freshness_epochs (
                    room_id TEXT PRIMARY KEY,
                    host_id TEXT NOT NULL,
                    stream_start_ts INTEGER NOT NULL,
                    last_request_ts INTEGER NOT NULL,
                    freshness_factor REAL NOT NULL,
                    valid_deal_count INTEGER NOT NULL,
                    leaked_future_events INTEGER NOT NULL,
                    epoch_version INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS host_exposure_windows (
                    exposure_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    host_id TEXT NOT NULL,
                    viewer_id TEXT NOT NULL,
                    room_id TEXT NOT NULL,
                    exposed_ts INTEGER NOT NULL,
                    arrived_ts INTEGER,
                    window_start_ts INTEGER NOT NULL,
                    window_end_ts INTEGER NOT NULL,
                    window_version INTEGER NOT NULL,
                    slate_id TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_host_exp_lookup
                    ON host_exposure_windows (host_id, viewer_id, exposed_ts);

                CREATE TABLE IF NOT EXISTS newcomer_quota_ledgers (
                    plan_id TEXT NOT NULL,
                    bucket_key TEXT NOT NULL,
                    allocated_slots INTEGER NOT NULL,
                    consumed_slots INTEGER NOT NULL,
                    remaining_slots INTEGER NOT NULL,
                    quota_version INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (plan_id, bucket_key)
                );

                CREATE TABLE IF NOT EXISTS quota_plan_revisions (
                    plan_id TEXT PRIMARY KEY,
                    current_version INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    last_receipt_id TEXT
                );

                CREATE TABLE IF NOT EXISTS quota_budget_reduction_orders (
                    receipt_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    entry TEXT NOT NULL,
                    status TEXT NOT NULL,
                    policy_mode TEXT NOT NULL,
                    expected_version INTEGER,
                    version_before INTEGER NOT NULL,
                    version_after INTEGER NOT NULL,
                    requested_target_total INTEGER,
                    reduce_by INTEGER,
                    consumed_floor_total INTEGER NOT NULL,
                    effective_target_total INTEGER NOT NULL,
                    floor_triggered INTEGER NOT NULL,
                    request_ts INTEGER NOT NULL,
                    operator TEXT NOT NULL,
                    receipt_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_quota_reduction_plan
                    ON quota_budget_reduction_orders (plan_id, created_at);

                CREATE TABLE IF NOT EXISTS host_frequency_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    viewer_id TEXT NOT NULL,
                    request_ts INTEGER NOT NULL,
                    receipt_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_host_frequency_viewer
                    ON host_frequency_receipts (viewer_id, created_at);

                CREATE TABLE IF NOT EXISTS slate_commit_records (
                    slate_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    viewer_id TEXT NOT NULL,
                    request_ts INTEGER NOT NULL,
                    plan_id TEXT NOT NULL,
                    freshness_epoch_max INTEGER NOT NULL,
                    host_window_version INTEGER NOT NULL,
                    quota_version INTEGER NOT NULL,
                    slate_size INTEGER NOT NULL,
                    newcomer_slots_filled INTEGER NOT NULL,
                    conservation_passed INTEGER NOT NULL,
                    digest_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                """
            )
            self._ensure_column(conn, "host_exposure_windows", "arrived_ts", "INTEGER")

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, column: str, decl: str) -> None:
        """Add a column to a legacy table created by an older schema snapshot."""
        columns = {str(row["name"]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    def upsert_freshness_epoch(
        self,
        room_id: str,
        host_id: str,
        stream_start_ts: int,
        last_request_ts: int,
        freshness_factor: float,
        valid_deal_count: int,
        leaked_future_events: int,
        updated_at: int,
    ) -> int:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT epoch_version FROM freshness_epochs WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            next_version = 1 if row is None else int(row["epoch_version"]) + 1
            conn.execute(
                """
                INSERT INTO freshness_epochs (
                    room_id, host_id, stream_start_ts, last_request_ts,
                    freshness_factor, valid_deal_count, leaked_future_events,
                    epoch_version, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(room_id) DO UPDATE SET
                    host_id = excluded.host_id,
                    stream_start_ts = excluded.stream_start_ts,
                    last_request_ts = excluded.last_request_ts,
                    freshness_factor = excluded.freshness_factor,
                    valid_deal_count = excluded.valid_deal_count,
                    leaked_future_events = excluded.leaked_future_events,
                    epoch_version = excluded.epoch_version,
                    updated_at = excluded.updated_at
                """,
                (
                    room_id,
                    host_id,
                    stream_start_ts,
                    last_request_ts,
                    freshness_factor,
                    valid_deal_count,
                    leaked_future_events,
                    next_version,
                    updated_at,
                ),
            )
            return next_version

    def fetch_freshness_epochs(self, room_ids: list[str] | None = None) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            if room_ids:
                placeholders = ",".join("?" for _ in room_ids)
                rows = conn.execute(
                    f"SELECT * FROM freshness_epochs WHERE room_id IN ({placeholders}) ORDER BY room_id",
                    tuple(room_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM freshness_epochs ORDER BY room_id"
                ).fetchall()
            return [dict(r) for r in rows]

    def insert_host_exposures(self, records: list[dict[str, Any]]) -> int:
        if not records:
            return self.max_host_window_version()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(window_version), 0) AS ver FROM host_exposure_windows"
            ).fetchone()
            next_version = int(row["ver"]) + 1
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO host_exposure_windows (
                        host_id, viewer_id, room_id, exposed_ts, arrived_ts,
                        window_start_ts, window_end_ts, window_version, slate_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec["host_id"],
                        rec["viewer_id"],
                        rec["room_id"],
                        int(rec["exposed_ts"]),
                        None if rec.get("arrived_ts") is None else int(rec["arrived_ts"]),
                        int(rec["window_start_ts"]),
                        int(rec["window_end_ts"]),
                        next_version,
                        rec["slate_id"],
                    ),
                )
            return next_version

    def max_host_window_version(self) -> int:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(window_version), 0) AS ver FROM host_exposure_windows"
            ).fetchone()
            return int(row["ver"])

    def query_host_exposures(
        self,
        viewer_id: str,
        host_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            if host_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM host_exposure_windows
                    WHERE viewer_id = ? AND host_id = ?
                    ORDER BY exposed_ts ASC, exposure_id ASC
                    """,
                    (viewer_id, host_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM host_exposure_windows
                    WHERE viewer_id = ?
                    ORDER BY exposed_ts ASC, exposure_id ASC
                    """,
                    (viewer_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def save_quota_plan(
        self,
        plan_id: str,
        bucket_allocations: dict[str, int],
        updated_at: int,
    ) -> int:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(quota_version), 0) AS ver FROM newcomer_quota_ledgers WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
            next_version = int(row["ver"]) + 1
            for bucket_key, allocated in sorted(bucket_allocations.items()):
                existing = conn.execute(
                    "SELECT consumed_slots FROM newcomer_quota_ledgers WHERE plan_id = ? AND bucket_key = ?",
                    (plan_id, bucket_key),
                ).fetchone()
                consumed = int(existing["consumed_slots"]) if existing else 0
                remaining = max(0, int(allocated) - consumed)
                conn.execute(
                    """
                    INSERT INTO newcomer_quota_ledgers (
                        plan_id, bucket_key, allocated_slots, consumed_slots,
                        remaining_slots, quota_version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(plan_id, bucket_key) DO UPDATE SET
                        allocated_slots = excluded.allocated_slots,
                        remaining_slots = excluded.remaining_slots,
                        quota_version = excluded.quota_version,
                        updated_at = excluded.updated_at
                    """,
                    (plan_id, bucket_key, int(allocated), consumed, remaining, next_version, updated_at),
                )
            return next_version

    def decrement_quota_buckets(
        self,
        plan_id: str,
        usage_by_bucket: dict[str, int],
        updated_at: int,
    ) -> tuple[int, dict[str, dict[str, int]]]:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(quota_version), 0) AS ver FROM newcomer_quota_ledgers WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
            next_version = int(row["ver"]) + 1
            snapshot: dict[str, dict[str, int]] = {}
            for bucket_key, delta in sorted(usage_by_bucket.items()):
                if delta < 0:
                    raise ValueError(f"Negative quota decrement for bucket {bucket_key}: {delta}")
                cur = conn.execute(
                    "SELECT allocated_slots, consumed_slots, remaining_slots FROM newcomer_quota_ledgers WHERE plan_id = ? AND bucket_key = ?",
                    (plan_id, bucket_key),
                ).fetchone()
                if cur is None:
                    raise KeyError(f"Unknown newcomer quota bucket: {plan_id}/{bucket_key}")
                remaining = int(cur["remaining_slots"])
                if delta > remaining:
                    raise ValueError(
                        f"Quota overrun on {plan_id}/{bucket_key}: requested={delta}, remaining={remaining}"
                    )
                new_consumed = int(cur["consumed_slots"]) + delta
                new_remaining = remaining - delta
                conn.execute(
                    """
                    UPDATE newcomer_quota_ledgers
                    SET consumed_slots = ?, remaining_slots = ?, quota_version = ?, updated_at = ?
                    WHERE plan_id = ? AND bucket_key = ?
                    """,
                    (new_consumed, new_remaining, next_version, updated_at, plan_id, bucket_key),
                )
                snapshot[bucket_key] = {
                    "allocated_slots": int(cur["allocated_slots"]),
                    "consumed_slots": new_consumed,
                    "remaining_slots": new_remaining,
                }
            all_rows = conn.execute(
                "SELECT bucket_key, allocated_slots, consumed_slots, remaining_slots FROM newcomer_quota_ledgers WHERE plan_id = ? ORDER BY bucket_key",
                (plan_id,),
            ).fetchall()
            for r in all_rows:
                snapshot[str(r["bucket_key"])] = {
                    "allocated_slots": int(r["allocated_slots"]),
                    "consumed_slots": int(r["consumed_slots"]),
                    "remaining_slots": int(r["remaining_slots"]),
                }
            return next_version, snapshot

    def fetch_quota_ledger(self, plan_id: str) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT plan_id, bucket_key, allocated_slots, consumed_slots,
                       remaining_slots, quota_version, updated_at
                FROM newcomer_quota_ledgers
                WHERE plan_id = ?
                ORDER BY bucket_key ASC
                """,
                (plan_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def load_quota_plan_context(self, plan_id: str) -> dict[str, Any]:
        """Load all tier rows plus the authoritative plan-level version anchor."""
        with self.transaction() as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT plan_id, bucket_key, allocated_slots, consumed_slots,
                           remaining_slots, quota_version, updated_at
                    FROM newcomer_quota_ledgers
                    WHERE plan_id = ?
                    ORDER BY bucket_key ASC
                    """,
                    (plan_id,),
                ).fetchall()
            ]
            rev = conn.execute(
                "SELECT current_version FROM quota_plan_revisions WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
            ledger_version = max((int(r["quota_version"]) for r in rows), default=0)
            revision_version = int(rev["current_version"]) if rev is not None else 0
            anchor = max(ledger_version, revision_version)
            return {"rows": rows, "anchor_version": anchor}

    def apply_quota_reduction_cas(
        self,
        *,
        plan_id: str,
        expected_version: int | None,
        version_before: int,
        version_after: int,
        tier_updates: list[dict[str, Any]],
        receipt: dict[str, Any],
        request_ts: int,
        operator: str,
        status: str,
        policy_mode: str,
        requested_target_total: int | None,
        reduce_by: int | None,
        consumed_floor_total: int,
        effective_target_total: int,
        floor_triggered: bool,
        receipt_id: str,
    ) -> int:
        """Apply a tier allocation reduction in one WAL transaction with plan version CAS.

        Raises :class:`OptimisticVersionConflict` when ``expected_version`` is stale;
        the caller's transaction context rolls back every ledger/revision/audit write.
        """
        with self.transaction() as conn:
            # Acquire the write lock up front so the version check and the rewrite
            # are serialized against concurrent reducers on file-backed WAL DBs.
            conn.execute("BEGIN IMMEDIATE")
            rev = conn.execute(
                "SELECT current_version FROM quota_plan_revisions WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
            ledger_row = conn.execute(
                "SELECT COALESCE(MAX(quota_version), 0) AS ver FROM newcomer_quota_ledgers WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
            ledger_version = int(ledger_row["ver"])
            revision_version = int(rev["current_version"]) if rev is not None else 0
            anchor = max(ledger_version, revision_version)
            if expected_version is not None and int(expected_version) != anchor:
                raise OptimisticVersionConflict(plan_id, expected_version, anchor)
            if expected_version is None and version_before != anchor:
                # Without a CAS token we still refuse to silently overwrite a newer
                # plan that changed after the receipt's snapshot was taken.
                raise OptimisticVersionConflict(plan_id, version_before, anchor)

            if rev is None:
                conn.execute(
                    """
                    INSERT INTO quota_plan_revisions (
                        plan_id, current_version, updated_at, last_receipt_id
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (plan_id, version_after, int(request_ts), receipt_id),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE quota_plan_revisions
                    SET current_version = ?, updated_at = ?, last_receipt_id = ?
                    WHERE plan_id = ? AND current_version = ?
                    """,
                    (version_after, int(request_ts), receipt_id, plan_id, anchor),
                )
                if cursor.rowcount != 1:
                    raise OptimisticVersionConflict(plan_id, expected_version, anchor)

            for upd in tier_updates:
                bucket_key = str(upd["bucket_key"])
                cur = conn.execute(
                    """
                    SELECT consumed_slots FROM newcomer_quota_ledgers
                    WHERE plan_id = ? AND bucket_key = ?
                    """,
                    (plan_id, bucket_key),
                ).fetchone()
                if cur is None:
                    raise KeyError(f"Unknown newcomer quota bucket: {plan_id}/{bucket_key}")
                conn.execute(
                    """
                    UPDATE newcomer_quota_ledgers
                    SET allocated_slots = ?, remaining_slots = ?,
                        quota_version = ?, updated_at = ?
                    WHERE plan_id = ? AND bucket_key = ?
                    """,
                    (
                        int(upd["allocated_slots"]),
                        int(upd["remaining_slots"]),
                        version_after,
                        int(request_ts),
                        plan_id,
                        bucket_key,
                    ),
                )

            conn.execute(
                """
                INSERT INTO quota_budget_reduction_orders (
                    receipt_id, plan_id, entry, status, policy_mode,
                    expected_version, version_before, version_after,
                    requested_target_total, reduce_by, consumed_floor_total,
                    effective_target_total, floor_triggered, request_ts,
                    operator, receipt_json, created_at
                ) VALUES (?, ?, 'plan', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt_id,
                    plan_id,
                    status,
                    policy_mode,
                    None if expected_version is None else int(expected_version),
                    version_before,
                    version_after,
                    None if requested_target_total is None else int(requested_target_total),
                    None if reduce_by is None else int(reduce_by),
                    int(consumed_floor_total),
                    int(effective_target_total),
                    1 if floor_triggered else 0,
                    int(request_ts),
                    operator,
                    json.dumps(receipt, ensure_ascii=False, sort_keys=True),
                    int(request_ts),
                ),
            )
            return version_after

    def list_quota_reduction_orders(self, plan_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT receipt_id, plan_id, status, policy_mode, expected_version,
                       version_before, version_after, requested_target_total, reduce_by,
                       consumed_floor_total, effective_target_total, floor_triggered,
                       request_ts, operator, created_at
                FROM quota_budget_reduction_orders
                WHERE plan_id = ?
                ORDER BY created_at DESC, receipt_id DESC
                LIMIT ?
                """,
                (plan_id, int(limit)),
            ).fetchall()
            items = [dict(r) for r in rows]
            for item in items:
                item["floor_triggered"] = bool(item["floor_triggered"])
            return items

    def get_quota_reduction_order(self, receipt_id: str) -> dict[str, Any] | None:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM quota_budget_reduction_orders WHERE receipt_id = ?",
                (receipt_id,),
            ).fetchone()
            if row is None:
                return None
            item = dict(row)
            item["floor_triggered"] = bool(item["floor_triggered"])
            item["receipt"] = json.loads(item.pop("receipt_json"))
            return item

    def insert_host_frequency_receipt(
        self,
        receipt_id: str,
        viewer_id: str,
        request_ts: int,
        receipt: dict[str, Any],
    ) -> None:
        with self.transaction() as conn:
            # Receipt ids are content-addressed (viewer + request_ts + digest);
            # identical re-evaluations are idempotent audit writes.
            conn.execute(
                """
                INSERT INTO host_frequency_receipts (
                    receipt_id, viewer_id, request_ts, receipt_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(receipt_id) DO NOTHING
                """,
                (
                    receipt_id,
                    viewer_id,
                    int(request_ts),
                    json.dumps(receipt, ensure_ascii=False, sort_keys=True),
                    int(request_ts),
                ),
            )

    def list_host_frequency_receipts(self, viewer_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT receipt_id, viewer_id, request_ts, created_at
                FROM host_frequency_receipts
                WHERE viewer_id = ?
                ORDER BY created_at DESC, receipt_id DESC
                LIMIT ?
                """,
                (viewer_id, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_slate_commit(self, commit_row: dict[str, Any]) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO slate_commit_records (
                    slate_id, request_id, viewer_id, request_ts, plan_id,
                    freshness_epoch_max, host_window_version, quota_version,
                    slate_size, newcomer_slots_filled, conservation_passed,
                    digest_sha256, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    commit_row["slate_id"],
                    commit_row["request_id"],
                    commit_row["viewer_id"],
                    int(commit_row["request_ts"]),
                    commit_row["plan_id"],
                    int(commit_row["freshness_epoch_max"]),
                    int(commit_row["host_window_version"]),
                    int(commit_row["quota_version"]),
                    int(commit_row["slate_size"]),
                    int(commit_row["newcomer_slots_filled"]),
                    1 if commit_row["conservation_passed"] else 0,
                    commit_row["digest_sha256"],
                    json.dumps(commit_row["payload"], ensure_ascii=False, sort_keys=True),
                    int(commit_row["created_at"]),
                ),
            )

    def fetch_slate_commit(self, slate_id: str) -> dict[str, Any] | None:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM slate_commit_records WHERE slate_id = ?",
                (slate_id,),
            ).fetchone()
            if row is None:
                return None
            item = dict(row)
            item["conservation_passed"] = bool(item["conservation_passed"])
            item["payload"] = json.loads(item.pop("payload_json"))
            return item

    def list_slate_commits(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT slate_id, request_id, viewer_id, request_ts, plan_id,
                       freshness_epoch_max, host_window_version, quota_version,
                       slate_size, newcomer_slots_filled, conservation_passed,
                       digest_sha256, created_at
                FROM slate_commit_records
                ORDER BY created_at DESC, slate_id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["conservation_passed"] = bool(item["conservation_passed"])
                out.append(item)
            return out

    def close(self) -> None:
        if self._shared_conn is not None:
            self._shared_conn.close()
            self._shared_conn = None
