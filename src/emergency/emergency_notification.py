"""Emergency notification SIMULATION.

This module deliberately contains NO code that sends SMS, places calls or reads GPS. It only
builds the message that WOULD be sent and records it. Contact details are stored locally in
data/emergency_contact.json (git-ignored); nothing is hard-coded.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

from src.utils.config import EmergencyConfig, project_path

CONTACT_FILE = "data/emergency_contact.json"


@dataclass
class SimulatedNotification:
    timestamp: str
    contact_name: str
    contact_phone: str
    location: str
    message: str
    simulated: bool = True


class EmergencyNotifier:
    def __init__(self, cfg: EmergencyConfig | None = None, contact_file: str | Path | None = None):
        self.cfg = cfg or EmergencyConfig()
        self.path = Path(contact_file) if contact_file else project_path(CONTACT_FILE)
        self.history: list[SimulatedNotification] = []
        self.load()

    def load(self):
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                for k in ("contact_name", "contact_phone", "location_text"):
                    setattr(self.cfg, k, str(d.get(k, "")))
            except (OSError, json.JSONDecodeError):
                pass

    def save(self, name: str, phone: str, location: str):
        self.cfg.contact_name, self.cfg.contact_phone, self.cfg.location_text = name, phone, location
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"contact_name": name, "contact_phone": phone,
                                         "location_text": location}, indent=2), encoding="utf-8")

    def build_message(self, reason: str = "") -> str:
        name = self.cfg.contact_name or "[contact not configured]"
        loc = self.cfg.location_text or "[location not configured]"
        why = f" Reason: {reason}." if reason else ""
        return (f"[SIMULATION - NOT SENT] To {name}: the driver appears unresponsive and may be "
                f"drowsy.{why} Last known location: {loc}. Please try to contact the driver.")

    def trigger(self, reason: str = "") -> SimulatedNotification:
        """Record what would be sent. Never transmits anything."""
        n = SimulatedNotification(datetime.now().isoformat(timespec="seconds"),
                                  self.cfg.contact_name, self.cfg.contact_phone,
                                  self.cfg.location_text, self.build_message(reason))
        self.history.append(n)
        return n
