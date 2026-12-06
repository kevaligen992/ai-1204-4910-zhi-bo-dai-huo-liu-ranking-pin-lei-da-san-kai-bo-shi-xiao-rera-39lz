"""Public data contracts for M1 position bias IPS debiasing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RawRoomExposure:
    """Raw live room candidate before position bias correction."""

    room_id: str
    host_id: str
    category: str
    subcategory: str
    channel: str
    exposure_position: int
    observed_propensity: float | None
    raw_click_logit: float
    watch_seconds: float
    expected_gmv: float
    interaction_rate: float
    is_newcomer: bool = False
    newcomer_tier: str = "standard"
    stream_start_ts: int = 0
    relevance_label: int = 0
    is_padding: bool = False
    extra_features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RawRoomExposure":
        propensity = raw.get("observed_propensity")
        return cls(
            room_id=str(raw["room_id"]),
            host_id=str(raw["host_id"]),
            category=str(raw["category"]),
            subcategory=str(raw.get("subcategory", raw["category"])),
            channel=str(raw.get("channel", "live_tab")),
            exposure_position=int(raw.get("exposure_position", 1)),
            observed_propensity=None if propensity is None else float(propensity),
            raw_click_logit=float(raw.get("raw_click_logit", 0.0)),
            watch_seconds=float(raw.get("watch_seconds", 0.0)),
            expected_gmv=float(raw.get("expected_gmv", 0.0)),
            interaction_rate=float(raw.get("interaction_rate", 0.0)),
            is_newcomer=bool(raw.get("is_newcomer", False)),
            newcomer_tier=str(raw.get("newcomer_tier", "standard")),
            stream_start_ts=int(raw.get("stream_start_ts", 0)),
            relevance_label=int(raw.get("relevance_label", 0)),
            is_padding=bool(raw.get("is_padding", False)),
            extra_features={
                str(k): float(v) for k, v in (raw.get("extra_features") or {}).items()
            },
        )


@dataclass(frozen=True)
class IpsDebiasConfig:
    """Configuration bounds for IPS propensity clipping and quantile alignment."""

    min_propensity: float = 0.08
    max_propensity: float = 0.98
    max_weight_clip: float = 8.5
    position_decay_base: float = 0.84
    channel_target_quantiles: tuple[float, ...] = (0.25, 0.5, 0.75, 0.9)

    def validate(self) -> None:
        if not (0.0 < self.min_propensity < self.max_propensity <= 1.0):
            raise ValueError("Propensity bounds must satisfy 0 < min < max <= 1")
        if self.max_weight_clip < 1.0:
            raise ValueError("max_weight_clip must be >= 1.0")
        if not (0.1 <= self.position_decay_base <= 1.0):
            raise ValueError("position_decay_base must lie in [0.1, 1.0]")


@dataclass(frozen=True)
class ChannelCalibrationSummary:
    """Per-channel propensity and effective sample size diagnostics."""

    channel: str
    sample_count: int
    mean_propensity: float
    effective_sample_size: float
    clipped_count: int
    quantile_anchors: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DebiasedRoomSignal:
    """Position-debiased and channel-calibrated live room signal."""

    room_id: str
    host_id: str
    category: str
    subcategory: str
    channel: str
    exposure_position: int
    effective_propensity: float
    ips_weight: float
    snips_weight: float
    raw_click_logit: float
    calibrated_click_logit: float
    watch_seconds: float
    expected_gmv: float
    calibrated_gmv_signal: float
    interaction_rate: float
    position_bias_ratio: float
    was_clipped: bool
    is_newcomer: bool
    newcomer_tier: str
    stream_start_ts: int
    relevance_label: int
    is_padding: bool = False
    extra_features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IpsDebiasReport:
    """Batch output from M1 IPS debiasing and channel calibration."""

    signals: tuple[DebiasedRoomSignal, ...]
    channel_summaries: tuple[ChannelCalibrationSummary, ...]
    total_clipped: int
    mean_effective_sample_size: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "signals": [s.to_dict() for s in self.signals],
            "channel_summaries": [c.to_dict() for c in self.channel_summaries],
            "total_clipped": self.total_clipped,
            "mean_effective_sample_size": self.mean_effective_sample_size,
        }
