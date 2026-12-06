"""M4: Host sliding exposure window frequency limiter with half-open [start, end) semantics."""

from .contracts import (
    ADMITTED_IN_WINDOW,
    DUPLICATE_RECORD,
    EXCLUDED_AT_REQUEST_BOUNDARY,
    EXCLUDED_FUTURE_AFTER_REQUEST,
    EXCLUDED_LATE_ARRIVAL,
    EXCLUDED_OUTSIDE_WINDOW,
    ExposureRecordAudit,
    HostEligibilityDecision,
    HostExposureEvent,
    HostFrequencyReceipt,
    HostFrequencyTierRow,
    WindowFilterSummary,
    WindowQuotaRule,
)
from .exposure_guard import (
    classify_exposure_record,
    coerce_frequency_candidate,
    collect_admitted_exposures,
    evaluate_host_window_eligibility,
    exposure_record_key,
    is_in_half_open_window,
    persist_committed_exposures,
    resolve_aligned_slot,
)
from .frequency_receipt import build_host_frequency_receipt, normalize_tier_rules
from .service import HostWindowLimiterService

__all__ = [
    "ADMITTED_IN_WINDOW",
    "DUPLICATE_RECORD",
    "EXCLUDED_AT_REQUEST_BOUNDARY",
    "EXCLUDED_FUTURE_AFTER_REQUEST",
    "EXCLUDED_LATE_ARRIVAL",
    "EXCLUDED_OUTSIDE_WINDOW",
    "ExposureRecordAudit",
    "HostEligibilityDecision",
    "HostExposureEvent",
    "HostFrequencyReceipt",
    "HostFrequencyTierRow",
    "HostWindowLimiterService",
    "WindowFilterSummary",
    "WindowQuotaRule",
    "build_host_frequency_receipt",
    "classify_exposure_record",
    "coerce_frequency_candidate",
    "collect_admitted_exposures",
    "evaluate_host_window_eligibility",
    "exposure_record_key",
    "is_in_half_open_window",
    "normalize_tier_rules",
    "persist_committed_exposures",
    "resolve_aligned_slot",
]
