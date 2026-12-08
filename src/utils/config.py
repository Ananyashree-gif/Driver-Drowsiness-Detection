"""Configuration: defaults live here, user overrides live in ``config.json`` (project root).

Every threshold used by the application is a field below, so nothing is hidden in code.
Only keys that exist in the dataclasses are accepted from config.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, asdict, is_dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.json"


@dataclass
class EarConfig:
    ear_threshold_default: float = 0.20     # Magan et al. (2022) reference value
    calibration_ratio: float = 0.75         # ADAPTATION: threshold = ratio * driver's open-eye EAR
    calibration_seconds: float = 5.0
    min_closure_s: float = 0.08             # shorter dips are treated as landmark noise
    microsleep_s: float = 0.50              # Magan et al.: closure > 500 ms
    critical_closure_s: float = 1.5         # ADAPTATION (project rule)
    long_blink_s: float = 0.30
    perclos_window_s: float = 30.0          # configurable (literature often uses 60 s)
    perclos_min_span_s: float = 5.0         # do not report PERCLOS until this much data exists
    perclos_warning: float = 0.15
    perclos_drowsy: float = 0.25
    perclos_critical: float = 0.40
    blink_window_s: float = 30.0
    abnormal_blink_count: int = 15          # >= this many blinks in the window (~30/min)
    abnormal_long_blinks: int = 3           # >= this many long blinks in the window


@dataclass
class YawnConfig:
    method: str = "paper"                   # "paper" (single ratio) or "six_point" (earlier prototype)
    mar_threshold_paper: float = 0.55       # ASSUMPTION: Florez reports "55"; scale unclear
    duration_paper_s: float = 5.0           # Florez: >= 5 s (long for a demo; configurable)
    mar_threshold_six_point: float = 0.60   # earlier prototype
    duration_six_point_s: float = 0.8


@dataclass
class HeadConfig:
    enabled: bool = True
    smoothing: float = 0.4                  # EMA factor (0..1, higher = less smoothing)
    nod_deg: float = 15.0                   # pitch drop (down) vs neutral that counts as a nod
    nod_recover_s: float = 2.0              # head must come back within this time to be a "nod"
    down_deg: float = 25.0                  # excessive downward tilt
    down_s: float = 1.0
    down_drowsy_s: float = 3.0
    yaw_deg: float = 35.0                   # looking away
    look_away_s: float = 2.0
    roll_deg: float = 30.0


@dataclass
class PresenceConfig:
    margin: float = 0.01                    # landmark closer than this to the frame edge = partially outside
    warning_s: float = 1.5
    drowsy_s: float = 4.0
    critical_s: float = 8.0


@dataclass
class CnnConfig:
    model_path: str = "models/cnn_eye.keras"
    meta_path: str = "models/cnn_eye_meta.json"
    closed_probability_threshold: float = 0.5
    roi_margin: float = 1.6                 # ROI side = eye-corner distance * margin
    mirror_left_eye: bool = True            # ASSUMPTION: left eye mirrored to look like a right eye


@dataclass
class AlertConfig:
    recover_s: float = 3.0                  # WARNING auto-clears after this long without a cause
    voice_cooldown_s: float = 12.0
    max_voice_cycles: int = 4
    drowsy_to_critical_s: float = 20.0      # unanswered DROWSY escalates to CRITICAL
    emergency_after_s: float = 20.0         # unanswered CRITICAL triggers the SIMULATED notification
    verify_seconds: float = 5.0
    verify_min_face_ratio: float = 0.9
    verify_min_open_ratio: float = 0.85
    verify_max_closure_s: float = 1.0
    volume: float = 0.6                     # 0..1 alarm amplitude
    duck_volume: float = 0.0                # volume multiplier while listening (0 = silent)
    audio_max_seconds: float = 90.0


@dataclass
class VoiceConfig:
    enabled: bool = True
    backend: str = "google"                 # "google" needs INTERNET; "sphinx" is offline (needs pocketsphinx)
    language: str = "en-IN"
    microphone_index: int = -1              # -1 = system default
    ambient_calibration_s: float = 1.0
    listen_timeout_s: float = 8.0           # time allowed for the driver to START speaking
    phrase_time_limit_s: float = 5.0
    max_attempts: int = 3
    question: str = "Are you feeling sleepy? Please say YES or NO."
    retry_prompt: str = "Sorry, I did not catch that. Please say YES or NO."
    tts_rate: int = 160


@dataclass
class EmergencyConfig:
    contact_name: str = ""
    contact_phone: str = ""
    location_text: str = ""                 # free text, e.g. "Demo location (simulated)"
    simulation_mode: bool = True            # ALWAYS true in this prototype; nothing is ever sent


@dataclass
class HardwareConfig:
    enabled: bool = False
    port: str = ""                          # e.g. COM5
    baudrate: int = 115200


@dataclass
class AppConfig:
    camera_index: int = 0
    active_model: str = "ear"               # which model drives the alert system: "ear" or "cnn"
    mar_enabled: bool = True
    ear: EarConfig = field(default_factory=EarConfig)
    yawn: YawnConfig = field(default_factory=YawnConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    presence: PresenceConfig = field(default_factory=PresenceConfig)
    cnn: CnnConfig = field(default_factory=CnnConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    emergency: EmergencyConfig = field(default_factory=EmergencyConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)


def _merge(obj, data: dict):
    """Copy known keys from ``data`` into dataclass ``obj`` (unknown keys are ignored)."""
    for f in fields(obj):
        if f.name not in data:
            continue
        cur = getattr(obj, f.name)
        if is_dataclass(cur) and isinstance(data[f.name], dict):
            _merge(cur, data[f.name])
        else:
            try:
                setattr(obj, f.name, type(cur)(data[f.name]))
            except (TypeError, ValueError):
                pass
    return obj


def load_config(path: Path | str | None = None) -> AppConfig:
    cfg = AppConfig()
    p = Path(path) if path else CONFIG_PATH
    if p.exists():
        try:
            _merge(cfg, json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass  # fall back to defaults rather than crashing the demo
    return cfg


def save_config(cfg: AppConfig, path: Path | str | None = None) -> Path:
    p = Path(path) if path else CONFIG_PATH
    p.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return p


def project_path(rel: str) -> Path:
    """Resolve a project-relative path (never an absolute local path)."""
    return PROJECT_ROOT / rel
