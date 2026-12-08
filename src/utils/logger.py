"""Small logging helper (console + logs/app.log)."""
import logging
from logging.handlers import RotatingFileHandler

from src.utils.config import PROJECT_ROOT

_configured = False


def get_logger(name: str = "driver_monitor") -> logging.Logger:
    global _configured
    log = logging.getLogger(name)
    if not _configured:
        root = logging.getLogger("driver_monitor")
        root.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
        try:
            (PROJECT_ROOT / "logs").mkdir(exist_ok=True)
            fh = RotatingFileHandler(PROJECT_ROOT / "logs" / "app.log", maxBytes=500_000, backupCount=2)
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError:
            pass
        _configured = True
    return log
