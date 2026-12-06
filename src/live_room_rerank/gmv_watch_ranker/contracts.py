"""Public data contracts for M2 multi-objective GMV/watch/click fine ranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class MultiTaskWeights:
    """Multi-objective ranking fusion weights and fixed reference standardization stats."""

    click_weight: float = 0.32
    watch_weight: float = 0.28
    gmv_weight: float = 0.40
    temperature: float = 1.15
    min_std_epsilon: float = 1e-9
    reference_stats: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "click_logit": {"mean": 0.45, "std": 1.25},
            "watch_seconds_norm": {"mean": 0.0, "std": 1.0},
            "gmv_log_score": {"mean": 2.4, "std": 1.1},
            "interaction_rate": {"mean": 0.18, "std": 0.09},
        }
    )

    def validate(self) -> None:
        total = self.click_weight + self.watch_weight + self.gmv_weight
        if total <= 0.0:
            raise ValueError("Multi-task weights sum must be positive")
        if self.temperature <= 0.0:
            raise ValueError("Softmax temperature must be > 0")
        if self.min_std_epsilon <= 0.0:
            raise ValueError("min_std_epsilon must be > 0")


@dataclass(frozen=True)
class WelfordRunningStats:
    """Numerically stable single-pass Welford statistics for one feature column."""

    feature_name: str
    count: int
    mean: float
    variance: float
    std: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RankedRoomCandidate:
    """Multi-objective ranked live room candidate emitted by M2."""

    room_id: str
    host_id: str
    category: str
    subcategory: str
    channel: str
    click_prob: float
    watch_score: float
    gmv_score: float
    stabilized_logit: float
    fused_score: float
    batch_softmax_share: float
    z_features: dict[str, float]
    is_newcomer: bool
    newcomer_tier: str
    stream_start_ts: int
    relevance_label: int
    is_padding: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchInvarianceReport:
    """Verification report checking single-item vs padded-batch score invariance."""

    room_id: str
    single_score: float
    batched_score: float
    abs_diff: float
    is_invariant: bool
    active_batch_size: int
    padded_batch_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RankingBatchResult:
    """Output bundle from M2 including ranked rooms and batch Welford diagnostics."""

    candidates: tuple[RankedRoomCandidate, ...]
    feature_stats: tuple[WelfordRunningStats, ...]
    logsumexp_normalizer: float
    padded_dropped: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidates": [c.to_dict() for c in self.candidates],
            "feature_stats": [s.to_dict() for s in self.feature_stats],
            "logsumexp_normalizer": self.logsumexp_normalizer,
            "padded_dropped": self.padded_dropped,
        }
