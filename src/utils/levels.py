"""Shared alert-level definition used by every module."""
from enum import IntEnum


class AlertLevel(IntEnum):
    ALERT = 0      # normal monitoring
    WARNING = 1
    DROWSY = 2
    CRITICAL = 3


LEVEL_COLOURS = {  # used by dashboard + documentation of ESP32 colours
    AlertLevel.ALERT: "#22c55e",
    AlertLevel.WARNING: "#eab308",
    AlertLevel.DROWSY: "#f97316",
    AlertLevel.CRITICAL: "#ef4444",
}
