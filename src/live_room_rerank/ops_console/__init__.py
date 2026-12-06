"""M8? Operations console (运营盘): mid-live newcomer budget reduction and host frequency receipts."""

from .contracts import OpsHostFrequencyCommand, OpsPlanReductionCommand
from .service import OpsConsoleService

# Descriptive alias for callers that prefer the full "Operations" spelling.
OperationsConsoleService = OpsConsoleService

__all__ = [
    "OpsConsoleService",
    "OperationsConsoleService",
    "OpsHostFrequencyCommand",
    "OpsPlanReductionCommand",
]
