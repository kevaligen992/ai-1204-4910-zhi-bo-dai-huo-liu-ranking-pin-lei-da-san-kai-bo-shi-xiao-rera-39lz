"""Service facade for M1 position bias IPS debiasing and channel quantile calibration."""

from __future__ import annotations

from typing import Any

from .contracts import (
    DebiasedRoomSignal,
    IpsDebiasConfig,
    IpsDebiasReport,
    RawRoomExposure,
)
from .ips_calibrator import (
    build_channel_quantile_map,
    kish_effective_sample_size,
    run_ips_debiasing,
)


class PositionIpsDebiasService:
    """Public service entrypoint for position IPS debiasing and diagnostics."""

    def __init__(self, config: IpsDebiasConfig | None = None) -> None:
        self.config = config or IpsDebiasConfig()
        self.config.validate()

    @classmethod
    def from_policy(cls, policy: dict[str, Any]) -> "PositionIpsDebiasService":
        sec = policy.get("ips_debias") or {}
        quantiles = tuple(float(q) for q in sec.get("channel_target_quantiles", (0.25, 0.5, 0.75, 0.9)))
        cfg = IpsDebiasConfig(
            min_propensity=float(sec.get("min_propensity", 0.08)),
            max_propensity=float(sec.get("max_propensity", 0.98)),
            max_weight_clip=float(sec.get("max_weight_clip", 8.5)),
            position_decay_base=float(sec.get("position_decay_base", 0.84)),
            channel_target_quantiles=quantiles,
        )
        return cls(cfg)

    def debias_candidates(
        self,
        exposures: list[RawRoomExposure],
        use_channel_batch_calibration: bool = False,
    ) -> IpsDebiasReport:
        """Debias exposure positions and align multi-channel click/GMV signals."""
        return run_ips_debiasing(
            exposures=exposures,
            config=self.config,
            use_channel_batch_calibration=use_channel_batch_calibration,
        )

    def calibrate_channel_quantiles(
        self,
        exposures: list[RawRoomExposure],
    ) -> IpsDebiasReport:
        """Execute full empirical multi-channel quantile calibration mode."""
        return run_ips_debiasing(
            exposures=exposures,
            config=self.config,
            use_channel_batch_calibration=True,
        )

    def diagnose_position_bias(
        self,
        signals: list[DebiasedRoomSignal],
    ) -> dict[str, Any]:
        """Compute summary diagnostics of position weights, clipping rate, and ESS."""
        active = [s for s in signals if not s.is_padding]
        if not active:
            return {
                "active_count": 0,
                "clipped_count": 0,
                "clipped_ratio": 0.0,
                "max_ips_weight": 0.0,
                "min_effective_propensity": 0.0,
                "overall_ess": 0.0,
            }
        weights = [s.ips_weight for s in active]
        clipped = sum(1 for s in active if s.was_clipped)
        by_channel: dict[str, list[float]] = {}
        for s in active:
            by_channel.setdefault(s.channel, []).append(s.calibrated_click_logit)
        channel_quantiles = {
            ch: build_channel_quantile_map(vals, self.config.channel_target_quantiles)[1]
            for ch, vals in sorted(by_channel.items())
        }
        return {
            "active_count": len(active),
            "clipped_count": clipped,
            "clipped_ratio": round(clipped / len(active), 6),
            "max_ips_weight": round(max(weights), 6),
            "min_effective_propensity": round(min(s.effective_propensity for s in active), 6),
            "overall_ess": round(kish_effective_sample_size(weights), 6),
            "channel_quantiles": channel_quantiles,
        }
