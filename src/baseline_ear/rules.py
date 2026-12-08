"""Temporal drowsiness rules shared by the EAR pipeline and the CNN pipeline.

These rules are OUR project adaptation (thresholds are in EarConfig); they are not copied
from one paper. Input is only temporal statistics, never raw EAR or CNN probabilities.
"""
from __future__ import annotations

from src.utils.config import EarConfig
from src.utils.levels import AlertLevel


def classify_eye_drowsiness(closure_s: float, perclos: float, blinks_in_window: int,
                            long_blinks_in_window: int, cfg: EarConfig) -> tuple[AlertLevel, list[str]]:
    level = AlertLevel.ALERT
    reasons: list[str] = []

    def raise_to(l: AlertLevel, why: str):
        nonlocal level
        if l > level:
            level = l
        reasons.append(why)

    if closure_s >= cfg.critical_closure_s:
        raise_to(AlertLevel.CRITICAL, f"Eyes closed {closure_s:.1f}s")
    elif closure_s >= cfg.microsleep_s:
        raise_to(AlertLevel.DROWSY, f"Possible microsleep ({closure_s:.1f}s closure)")

    if perclos >= cfg.perclos_critical:
        raise_to(AlertLevel.CRITICAL, f"PERCLOS {perclos:.0%}")
    elif perclos >= cfg.perclos_drowsy:
        raise_to(AlertLevel.DROWSY, f"High PERCLOS {perclos:.0%}")
    elif perclos >= cfg.perclos_warning:
        raise_to(AlertLevel.WARNING, f"Elevated PERCLOS {perclos:.0%}")

    if blinks_in_window >= cfg.abnormal_blink_count:
        raise_to(AlertLevel.WARNING, f"Abnormal blink rate ({blinks_in_window} in {cfg.blink_window_s:.0f}s)")
    if long_blinks_in_window >= cfg.abnormal_long_blinks:
        raise_to(AlertLevel.WARNING, f"Repeated long blinks ({long_blinks_in_window})")
    return level, reasons
