"""Public contracts for the live operations console (运营盘) budget control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from live_room_rerank.newcomer_slot_booster.contracts import (
    REDUCTION_MODE_FLOOR_AT_CONSUMED,
    REDUCTION_MODES,
    NewcomerQuotaBucket,
)


def _coerce_bucket(raw: Any) -> NewcomerQuotaBucket:
    if isinstance(raw, NewcomerQuotaBucket):
        return raw
    return NewcomerQuotaBucket.from_dict(raw)


@dataclass(frozen=True)
class OpsPlanReductionCommand:
    """Plan-entry reduction order for a live newcomer guarantee budget plan."""

    plan_id: str
    request_ts: int
    target_total: int | None = None
    reduce_by: int | None = None
    expected_version: int | None = None
    mode: str = REDUCTION_MODE_FLOOR_AT_CONSUMED
    operator: str = "ops-console"
    dry_run: bool = False
    buckets: tuple[NewcomerQuotaBucket, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any], default_mode: str | None = None) -> "OpsPlanReductionCommand":
        mode = str(raw.get("mode") or raw.get("policy_mode") or default_mode
                   or REDUCTION_MODE_FLOOR_AT_CONSUMED)
        if mode not in REDUCTION_MODES:
            raise ValueError(f"Unknown reduction mode: {mode}")
        buckets = tuple(_coerce_bucket(b) for b in (raw.get("buckets", []) or []))
        target = raw.get("target_total", raw.get("new_total", raw.get("target_slots")))
        reduce_by = raw.get("reduce_by", raw.get("reduction_amount"))
        expected = raw.get("expected_version", raw.get("base_version", raw.get("version")))
        return cls(
            plan_id=str(raw["plan_id"]),
            request_ts=int(raw["request_ts"]),
            target_total=None if target is None else int(target),
            reduce_by=None if reduce_by is None else int(reduce_by),
            expected_version=None if expected is None else int(expected),
            mode=mode,
            operator=str(raw.get("operator", raw.get("operator_id", "ops-console"))),
            dry_run=bool(raw.get("dry_run", False)),
            buckets=buckets,
        )


@dataclass(frozen=True)
class OpsHostFrequencyCommand:
    """Host frequency-control entry evaluation command with exposure records."""

    viewer_id: str
    request_ts: int
    candidates: tuple[dict[str, Any], ...] = ()
    exposures: tuple[dict[str, Any], ...] = ()
    window_seconds: int | None = None
    max_exposures_per_window: int | None = None
    cooldown_seconds: int | None = None
    tier_rules: dict[str, dict[str, Any]] | None = None
    persist: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "OpsHostFrequencyCommand":
        tier_rules_raw = raw.get("tier_rules") or {}
        return cls(
            viewer_id=str(raw["viewer_id"]),
            request_ts=int(raw["request_ts"]),
            candidates=tuple(raw.get("candidates", raw.get("hosts", [])) or []),
            exposures=tuple(raw.get("exposures", raw.get("exposure_records", raw.get("records", []))) or []),
            window_seconds=None if raw.get("window_seconds") is None else int(raw["window_seconds"]),
            max_exposures_per_window=(
                None
                if raw.get("max_exposures_per_window") is None
                else int(raw["max_exposures_per_window"])
            ),
            cooldown_seconds=None if raw.get("cooldown_seconds") is None else int(raw["cooldown_seconds"]),
            tier_rules={str(k): dict(v) for k, v in tier_rules_raw.items()} if tier_rules_raw else None,
            persist=bool(raw.get("persist", True)),
        )
