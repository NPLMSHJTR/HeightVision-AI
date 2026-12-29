"""Unified Desktop API facade for HeightVision AI."""

from heightvision_core.api.desktop_api import (
    API_VERSION,
    RELEASE_VERSION,
    UI_MEASUREMENT_BADGES,
    HeightVisionDesktopAPI,
    classify_measurement_badge,
    configure_desktop_logging,
)

__all__ = [
    "API_VERSION",
    "RELEASE_VERSION",
    "UI_MEASUREMENT_BADGES",
    "HeightVisionDesktopAPI",
    "classify_measurement_badge",
    "configure_desktop_logging",
]
