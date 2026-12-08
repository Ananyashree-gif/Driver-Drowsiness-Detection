"""Right-hand status widgets: driver status, alert panel, model comparison."""
import tkinter as tk

from src.utils.levels import AlertLevel, LEVEL_COLOURS

BG, CARD, FG, MUTED = "#0b1020", "#131a33", "#e2e8f0", "#94a3b8"
CYAN, PURPLE = "#22d3ee", "#a78bfa"


def card(master, title):
    f = tk.Frame(master, bg=CARD, highlightbackground="#312e81", highlightthickness=1)
    tk.Label(f, text=title, bg=CARD, fg=CYAN, font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=8, pady=(6, 2))
    return f


class StatusPanel(tk.Frame):
    """Driver status + alert panel + model comparison."""

    def __init__(self, master):
        super().__init__(master, bg=BG)
        self.vars: dict[str, tk.StringVar] = {}

        # --- driver status
        c = card(self, "DRIVER STATUS"); c.pack(fill="x", pady=4)
        self.level_lbl = tk.Label(c, text="STOPPED", font=("Segoe UI", 24, "bold"), bg=CARD, fg=MUTED)
        self.level_lbl.pack(pady=2)
        grid = tk.Frame(c, bg=CARD); grid.pack(fill="x", padx=8, pady=4)
        for i, (key, name) in enumerate([("ear", "EAR"), ("mar", "MAR"), ("perclos", "PERCLOS"),
                                         ("blinks", "Blinks"), ("eye", "CNN eye state"),
                                         ("head", "Head"), ("yawns", "Yawns")]):
            self._row(grid, key, name, i // 2, (i % 2) * 2)

        # --- alert panel
        c = card(self, "ALERT SYSTEM"); c.pack(fill="x", pady=4)
        g = tk.Frame(c, bg=CARD); g.pack(fill="x", padx=8, pady=4)
        for i, (key, name) in enumerate([("alevel", "Warning level"), ("astate", "State"),
                                         ("reason", "Reason"), ("voice", "Voice response"),
                                         ("verify", "Camera verification"), ("emerg", "Emergency (SIM)")]):
            self._row(g, key, name, i, 0, wrap=330)

        # --- model comparison
        c = card(self, "MODEL COMPARISON"); c.pack(fill="x", pady=4)
        g = tk.Frame(c, bg=CARD); g.pack(fill="x", padx=8, pady=4)
        for i, (key, name) in enumerate([("m_ear", "EAR model"), ("m_cnn", "CNN model"),
                                         ("m_pred", "Predictions"), ("m_fps", "FPS / inference"),
                                         ("m_eval", "Evaluation")]):
            self._row(g, key, name, i, 0, wrap=330)

    def _row(self, parent, key, name, r, col, wrap=140):
        tk.Label(parent, text=name + ":", bg=CARD, fg=MUTED, font=("Segoe UI", 9)).grid(row=r, column=col, sticky="nw", padx=(0, 4))
        v = tk.StringVar(value="-")
        self.vars[key] = v
        tk.Label(parent, textvariable=v, bg=CARD, fg=FG, font=("Consolas", 9), wraplength=wrap,
                 justify="left").grid(row=r, column=col + 1, sticky="nw", padx=(0, 12))

    def set(self, key, value):
        self.vars[key].set(value)

    def set_level(self, level: AlertLevel | None):
        if level is None:
            self.level_lbl.configure(text="STOPPED", fg=MUTED)
        else:
            self.level_lbl.configure(text=level.name, fg=LEVEL_COLOURS[level])
