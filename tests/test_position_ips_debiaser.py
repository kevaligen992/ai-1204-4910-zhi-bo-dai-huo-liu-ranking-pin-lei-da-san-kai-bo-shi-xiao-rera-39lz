"""Unit tests for M1 position_ips_debiaser including  propensity clipping and quantile calibration."""

from __future__ import annotations

import math
import unittest

from live_room_rerank.position_ips_debiaser.contracts import (
    IpsDebiasConfig,
    RawRoomExposure,
)
from live_room_rerank.position_ips_debiaser.service import PositionIpsDebiasService


def _make_exposure(
    room_id: str,
    channel: str = "live_tab",
    pos: int = 1,
    propensity: float | None = 0.8,
    logit: float = 1.0,
    gmv: float = 1500.0,
    is_padding: bool = False,
) -> RawRoomExposure:
    return RawRoomExposure(
        room_id=room_id,
        host_id=f"host_{room_id}",
        category="beauty",
        subcategory="serum",
        channel=channel,
        exposure_position=pos,
        observed_propensity=propensity,
        raw_click_logit=logit,
        watch_seconds=180.0,
        expected_gmv=gmv,
        interaction_rate=0.22,
        is_padding=is_padding,
    )


class TestPositionIpsDebiaser(unittest.TestCase):
    def setUp(self) -> None:
        self.config = IpsDebiasConfig(
            min_propensity=0.10,
            max_propensity=0.95,
            max_weight_clip=6.0,
            position_decay_base=0.85,
        )
        self.service = PositionIpsDebiasService(self.config)

    def test_propensity_clipping_blocks_weight_explosion(self) -> None:
        """tiny/zero/missing propensity must be clipped so IPS weights stay bounded."""
        exposures = [
            _make_exposure("r_tiny", pos=15, propensity=0.0001, logit=1.1),
            _make_exposure("r_zero", pos=10, propensity=0.0, logit=0.9),
            _make_exposure("r_none", pos=8, propensity=None, logit=0.7),
            _make_exposure("r_high", pos=1, propensity=0.999, logit=1.5),
        ]
        report = self.service.debias_candidates(exposures)
        self.assertEqual(len(report.signals), 4)
        for sig in report.signals:
            self.assertGreaterEqual(sig.effective_propensity, self.config.min_propensity)
            self.assertLessEqual(sig.effective_propensity, self.config.max_propensity)
            self.assertLessEqual(sig.ips_weight, self.config.max_weight_clip)
            self.assertTrue(math.isfinite(sig.calibrated_click_logit))
        self.assertGreaterEqual(report.total_clipped, 3)

    def test_lower_slot_receives_higher_debias_compensation_than_top_slot(self) -> None:
        """deeper exposure positions with lower propensity receive larger IPS lift."""
        top = _make_exposure("r_top", pos=1, propensity=0.92, logit=1.0)
        deep = _make_exposure("r_deep", pos=6, propensity=0.30, logit=1.0)
        report = self.service.debias_candidates([top, deep])
        by_id = {s.room_id: s for s in report.signals}
        self.assertGreater(by_id["r_deep"].ips_weight, by_id["r_top"].ips_weight)
        self.assertGreater(
            by_id["r_deep"].calibrated_click_logit,
            by_id["r_top"].calibrated_click_logit,
        )

    def test_multi_channel_quantile_calibration_aligns_shifted_channels(self) -> None:
        """systematically inflated channel logits align toward reference quantiles."""
        exposures = [
            _make_exposure("h1", channel="homepage_card", pos=2, propensity=0.7, logit=4.0),
            _make_exposure("h2", channel="homepage_card", pos=2, propensity=0.7, logit=5.0),
            _make_exposure("h3", channel="homepage_card", pos=2, propensity=0.7, logit=6.0),
            _make_exposure("h4", channel="homepage_card", pos=2, propensity=0.7, logit=7.0),
            _make_exposure("s1", channel="search_tab", pos=2, propensity=0.7, logit=-1.0),
            _make_exposure("s2", channel="search_tab", pos=2, propensity=0.7, logit=0.0),
            _make_exposure("s3", channel="search_tab", pos=2, propensity=0.7, logit=1.0),
            _make_exposure("s4", channel="search_tab", pos=2, propensity=0.7, logit=2.0),
        ]
        report = self.service.calibrate_channel_quantiles(exposures)
        by_id = {s.room_id: s for s in report.signals}
        # Median items h2/h3 vs s2/s3 should converge closely after quantile alignment.
        diff_after = abs(
            by_id["h2"].calibrated_click_logit - by_id["s2"].calibrated_click_logit
        )
        self.assertLess(diff_after, 0.25)
        self.assertEqual(len(report.channel_summaries), 2)

    def test_snips_weights_average_to_one_per_channel(self) -> None:
        exposures = [
            _make_exposure("a1", channel="live_tab", pos=1, propensity=0.9),
            _make_exposure("a2", channel="live_tab", pos=3, propensity=0.5),
            _make_exposure("a3", channel="live_tab", pos=6, propensity=0.25),
        ]
        report = self.service.debias_candidates(exposures)
        mean_snips = sum(s.snips_weight for s in report.signals) / len(report.signals)
        self.assertAlmostEqual(mean_snips, 1.0, places=4)

    def test_padding_items_excluded_from_channel_statistics_and_diagnostics(self) -> None:
        exposures = [
            _make_exposure("real_1", channel="live_tab", pos=2, propensity=0.7, logit=1.2),
            _make_exposure("real_2", channel="live_tab", pos=3, propensity=0.5, logit=0.8),
            _make_exposure("pad_1", channel="live_tab", pos=99, propensity=0.001, logit=99.0, is_padding=True),
        ]
        report = self.service.debias_candidates(exposures)
        diag = self.service.diagnose_position_bias(list(report.signals))
        self.assertEqual(diag["active_count"], 2)
        self.assertEqual(report.channel_summaries[0].sample_count, 2)
        self.assertGreater(diag["overall_ess"], 1.0)

    def test_empty_input_and_invalid_config_validation(self) -> None:
        empty = self.service.debias_candidates([])
        self.assertEqual(empty.signals, ())
        self.assertEqual(empty.mean_effective_sample_size, 0.0)
        with self.assertRaises(ValueError):
            PositionIpsDebiasService(IpsDebiasConfig(min_propensity=0.9, max_propensity=0.5))


if __name__ == "__main__":
    unittest.main()
