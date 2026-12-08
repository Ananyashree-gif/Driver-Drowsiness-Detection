"""Optional ESP32 LED demonstration over serial. The app works fine without it.

Protocol (one ASCII line per update, 115200 baud):  ``LEVEL:<0-3>\\n``
    0 = green, 1 = yellow, 2 = orange, 3 = red.  Example firmware: hardware_firmware/esp32_led/
"""
from __future__ import annotations

from src.utils.levels import AlertLevel
from src.utils.logger import get_logger

log = get_logger("esp32")


def list_serial_ports() -> list[str]:
    try:
        from serial.tools import list_ports
        return [p.device for p in list_ports.comports()]
    except ImportError:
        return []


class ESP32Controller:
    def __init__(self, port: str = "", baudrate: int = 115200, serial_factory=None):
        self.port, self.baudrate = port, baudrate
        self._factory = serial_factory
        self._ser = None
        self.enabled = False
        self.status = "Disabled"
        self._last = None

    def enable(self, flag: bool = True) -> str:
        self.enabled = flag
        if not flag:
            self.close(); self.status = "Disabled"
        else:
            self.connect()
        return self.status

    def connect(self) -> bool:
        if not self.port:
            self.status = "No port configured"; return False
        try:
            factory = self._factory
            if factory is None:
                import serial
                factory = serial.Serial
            self._ser = factory(self.port, self.baudrate, timeout=1)
            self.status = f"Connected ({self.port})"
            return True
        except Exception as exc:     # missing pyserial, wrong port, busy port...
            self._ser = None
            self.status = f"Not connected: {exc}"
            log.warning(self.status)
            return False

    def set_level(self, level: AlertLevel) -> bool:
        if not self.enabled or self._ser is None:
            return False
        if self._last == int(level):
            return True
        try:
            self._ser.write(f"LEVEL:{int(level)}\n".encode("ascii"))
            self._last = int(level)
            return True
        except Exception as exc:
            self.status = f"Write failed: {exc}"
            self._ser = None
            return False

    def close(self):
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
        self._ser = None
