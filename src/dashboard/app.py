"""Tkinter dashboard. Camera + detection run in a worker thread; the UI thread only reads a queue."""
from __future__ import annotations

import csv
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import cv2

from src.alerts.alert_manager import AlertManager
from src.alerts.audio_alert import AudioAlert
from src.alerts.voice_assistant import VoiceAssistant, list_microphones
from src.cnn_model.model_loader import load_cnn
from src.cnn_model.predict import CnnDetector, CnnEyeClassifier
from src.dashboard.camera_panel import CameraPanel
from src.dashboard.status_panel import BG, CARD, CYAN, FG, MUTED, PURPLE, StatusPanel
from src.emergency.emergency_notification import EmergencyNotifier
from src.engine import MonitorEngine
from src.hardware.esp32_controller import ESP32Controller, list_serial_ports
from src.utils.config import load_config, project_path, save_config
from src.utils.levels import AlertLevel
from src.utils.logger import get_logger

log = get_logger("dashboard")
DISCLAIMER = ("This application is an academic driver-monitoring prototype for demonstration and "
              "research purposes only. It is not a certified vehicle safety system and must not be "
              "relied upon while driving.")


class DashboardApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.cfg = load_config()
        root.title("AI-Based Smart Vehicle Safety and Driver Monitoring System")
        root.configure(bg=BG)
        root.geometry("1280x860")

        # ---- backends -----------------------------------------------------------
        self.cnn_res = load_cnn(self.cfg.cnn)
        det = CnnDetector(CnnEyeClassifier(self.cnn_res.model) if self.cnn_res.ready else None,
                          self.cnn_res.status, self.cfg.cnn, self.cfg.ear)
        self.engine = MonitorEngine(self.cfg, det)
        self.audio = AudioAlert(self.cfg.alerts.volume, self.cfg.alerts.duck_volume,
                                self.cfg.alerts.audio_max_seconds)
        self.voice = VoiceAssistant(self.cfg.voice, self.audio, on_status=self._voice_status)
        self.emergency = EmergencyNotifier(self.cfg.emergency)
        self.hardware = ESP32Controller(self.cfg.hardware.port, self.cfg.hardware.baudrate)
        self.events_q: queue.Queue = queue.Queue()
        self.alerts = AlertManager(self.cfg.alerts, self.audio, self.voice, self.emergency,
                                   self.hardware, on_event=self.events_q.put,
                                   voice_enabled=self.cfg.voice.enabled)
        self.ui_q: queue.Queue = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._voice_text = "Idle"
        self._last_cleared = 0
        self._build_ui()
        self._poll()
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---- UI construction --------------------------------------------------------
    def _build_ui(self):
        r = self.root
        tk.Label(r, text="DRIVER MONITORING DASHBOARD", bg=BG, fg=CYAN,
                 font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=12, pady=(8, 0))
        body = tk.Frame(r, bg=BG); body.pack(fill="both", expand=True, padx=10, pady=4)
        left = tk.Frame(body, bg=BG); left.pack(side="left", fill="both")
        self.camera = CameraPanel(left); self.camera.pack()
        self._build_controls(left)
        self.status = StatusPanel(body); self.status.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self._build_history(r)
        tk.Label(r, text=DISCLAIMER, bg="#1e1b4b", fg="#fde68a", wraplength=1240,
                 font=("Segoe UI", 8)).pack(fill="x", side="bottom")
        self._refresh_static()

    def _btn(self, parent, text, cmd, colour=PURPLE):
        return tk.Button(parent, text=text, command=cmd, bg=colour, fg="white", relief="flat",
                         activebackground=CYAN, font=("Segoe UI", 9, "bold"), padx=8, pady=3)

    def _build_controls(self, parent):
        f = tk.Frame(parent, bg=BG); f.pack(fill="x", pady=6)
        row1, row2 = tk.Frame(f, bg=BG), tk.Frame(f, bg=BG)
        row1.pack(fill="x"); row2.pack(fill="x", pady=4)
        for text, cmd, col in [("Start", self.start, "#16a34a"), ("Stop", self.stop, "#dc2626"),
                               ("Calibrate eyes", self.calibrate, PURPLE),
                               ("I'm awake (manual ack)", self.alerts.acknowledge_manual, "#0891b2"),
                               ("Emergency demo", self.emergency_demo, "#b45309"),
                               ("Settings", self.open_settings, "#475569")]:
            self._btn(row1, text, cmd, col).pack(side="left", padx=3)
        self.v_voice = tk.BooleanVar(value=self.cfg.voice.enabled)
        self.v_head = tk.BooleanVar(value=self.cfg.head.enabled)
        self.v_hw = tk.BooleanVar(value=self.cfg.hardware.enabled)
        for text, var, cmd in [("Voice", self.v_voice, self._toggle_voice),
                               ("Head movement", self.v_head, self._toggle_head),
                               ("ESP32 hardware", self.v_hw, self._toggle_hw)]:
            tk.Checkbutton(row2, text=text, variable=var, command=cmd, bg=BG, fg=FG, selectcolor=CARD,
                           activebackground=BG, activeforeground=CYAN).pack(side="left", padx=6)

    def _build_history(self, parent):
        f = tk.Frame(parent, bg=BG); f.pack(fill="x", padx=10, pady=4)
        tk.Label(f, text="EVENT HISTORY", bg=BG, fg=CYAN, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        style = ttk.Style(); style.theme_use("clam")
        style.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=FG, rowheight=20)
        style.configure("Treeview.Heading", background="#1e1b4b", foreground=CYAN)
        cols = ("time", "event", "level", "ack", "verification")
        self.tree = ttk.Treeview(f, columns=cols, show="headings", height=5)
        for c, w in zip(cols, (140, 330, 90, 160, 260)):
            self.tree.heading(c, text=c.capitalize()); self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="x")

    # ---- controls ---------------------------------------------------------------
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self._log_event({"event": "Monitoring started", "level": "ALERT", "ack": "", "verification": ""})

    def stop(self):
        self._stop.set()
        self.audio.stop()
        self.camera.clear()
        self.status.set_level(None)

    def calibrate(self):
        self.engine.start_calibration()
        messagebox.showinfo("Calibration", f"Look at the camera with eyes naturally open for "
                            f"{self.cfg.ear.calibration_seconds:.0f} seconds.")

    def emergency_demo(self):
        self.alerts.trigger_emergency_demo()
        n = self.emergency.history[-1] if self.emergency.history else None
        messagebox.showinfo("Emergency demonstration (SIMULATION)",
                            (n.message if n else "No notifier") + "\n\nNothing was sent.")

    def _toggle_voice(self):
        self.alerts.voice_enabled = self.cfg.voice.enabled = self.v_voice.get()

    def _toggle_head(self):
        self.engine.head_enabled = self.v_head.get()

    def _toggle_hw(self):
        self.cfg.hardware.enabled = self.v_hw.get()
        self.hardware.enable(self.v_hw.get())
        self._refresh_static()

    def _voice_status(self, msg):          # called from the voice thread: only store text
        self._voice_text = msg

    def open_settings(self):
        win = tk.Toplevel(self.root); win.title("Settings"); win.configure(bg=CARD)
        fields = [("Camera index", "camera_index", self.cfg), ("Active model (ear/cnn)", "active_model", self.cfg),
                  ("EAR default threshold", "ear_threshold_default", self.cfg.ear),
                  ("PERCLOS window (s)", "perclos_window_s", self.cfg.ear),
                  ("MAR method (paper/six_point)", "method", self.cfg.yawn),
                  ("MAR threshold (paper)", "mar_threshold_paper", self.cfg.yawn),
                  ("Nod angle (deg)", "nod_deg", self.cfg.head),
                  ("Voice backend (google/sphinx)", "backend", self.cfg.voice),
                  ("Microphone index (-1 default)", "microphone_index", self.cfg.voice),
                  ("ESP32 port (e.g. COM5)", "port", self.cfg.hardware)]
        vars_ = []
        for i, (label, attr, obj) in enumerate(fields):
            tk.Label(win, text=label, bg=CARD, fg=FG).grid(row=i, column=0, sticky="w", padx=8, pady=2)
            v = tk.StringVar(value=str(getattr(obj, attr))); vars_.append((v, attr, obj))
            tk.Entry(win, textvariable=v, width=22).grid(row=i, column=1, padx=8)
        n = len(fields)
        c = self.emergency.cfg
        ev = [tk.StringVar(value=c.contact_name), tk.StringVar(value=c.contact_phone), tk.StringVar(value=c.location_text)]
        for j, lab in enumerate(["Emergency contact name", "Contact phone", "Location text (SIMULATED)"]):
            tk.Label(win, text=lab, bg=CARD, fg=FG).grid(row=n + j, column=0, sticky="w", padx=8, pady=2)
            tk.Entry(win, textvariable=ev[j], width=22).grid(row=n + j, column=1, padx=8)
        mics = list_microphones()
        tk.Label(win, text="Mics: " + (", ".join(f"{i}:{m[:25]}" for i, m in mics[:5]) or "none found"),
                 bg=CARD, fg=MUTED, wraplength=380, justify="left").grid(row=n + 3, column=0, columnspan=2, padx=8)
        tk.Label(win, text="Ports: " + (", ".join(list_serial_ports()) or "none"), bg=CARD,
                 fg=MUTED).grid(row=n + 4, column=0, columnspan=2)

        def apply():
            for v, attr, obj in vars_:
                try:
                    setattr(obj, attr, type(getattr(obj, attr))(v.get()))
                except ValueError:
                    messagebox.showerror("Invalid value", f"{attr}: {v.get()!r}"); return
            self.emergency.save(*(x.get() for x in ev))
            save_config(self.cfg)
            messagebox.showinfo("Saved", "Settings saved to config.json. Restart monitoring/app to apply all of them.")
            win.destroy()
        self._btn(win, "Save", apply, "#16a34a").grid(row=n + 5, column=0, columnspan=2, pady=8)

    # ---- worker thread ----------------------------------------------------------
    def _worker(self):
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0
        cap = cv2.VideoCapture(self.cfg.camera_index, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cfg.camera_index)
        if not cap.isOpened():
            self.ui_q.put({"error": "Webcam could not be opened (check camera index / other apps)."})
            return
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.ui_q.put({"error": "Camera frame read failed."}); break
                frame = cv2.flip(frame, 1)
                now = time.time()
                out = self.engine.process_frame(frame, now)
                snap = self.alerts.update(out.level, out.reasons, out.presence.present,
                                          out.eyes_closed, now)
                if snap.cleared_count != self._last_cleared:      # alarm cleared: forget old PERCLOS
                    self._last_cleared = snap.cleared_count
                    self.engine.reset_temporal()
                try:
                    self.ui_q.put_nowait({"out": out, "snap": snap})
                except queue.Full:
                    pass                                         # UI is behind: drop the frame
        except Exception as exc:
            log.exception("worker crashed")
            self.ui_q.put({"error": f"Processing error: {exc}"})
        finally:
            cap.release()

    # ---- UI polling (main thread only) ------------------------------------------------
    def _poll(self):
        try:
            while True:
                item = self.ui_q.get_nowait()
                if "error" in item:
                    self._stop.set(); self.camera.clear(item["error"])
                    self.status.set_level(None)
                else:
                    self._render(item["out"], item["snap"])
        except queue.Empty:
            pass
        try:
            while True:
                self._log_event(self.events_q.get_nowait())
        except queue.Empty:
            pass
        self.root.after(30, self._poll)

    def _render(self, o, s):
        self.camera.show(o.frame)
        st = self.status
        st.set_level(s.level if s.level > o.level else o.level)
        e = o.ear
        st.set("ear", f"{e.ear:.3f} (thr {e.threshold:.2f}{', calibrating' if e.calibrating else ', calibrated' if e.calibrated else ''})")
        st.set("mar", "-" if o.mar is None else f"{o.mar:.2f}{'  YAWNING' if o.yawning else ''}")
        st.set("perclos", f"{e.perclos:.0%}")
        st.set("blinks", f"{e.blink_count} (microsleeps {e.microsleep_count})")
        st.set("eye", (f"closed {o.cnn.p_closed:.2f} / open {o.cnn.p_open:.2f}" if o.cnn.trained
                       and o.cnn.face_found else o.cnn.status))
        st.set("head", f"{o.head.status} (p{o.head.pitch:+.0f} y{o.head.yaw:+.0f})" if o.head.available else "N/A / off")
        st.set("yawns", str(o.yawn_count))
        st.set("alevel", s.level.name); st.set("astate", s.state.value)
        st.set("reason", "; ".join(s.reasons or o.reasons) or "-")
        st.set("voice", self._voice_text if self.alerts.voice_enabled else "Voice disabled")
        st.set("verify", f"{s.verification_status} {s.verification_message}".strip())
        st.set("emerg", s.emergency_message or "-")
        st.set("m_ear", f"{e.level.name}" + (" (calibrated)" if e.calibrated else ""))
        st.set("m_cnn", o.cnn.level.name if o.cnn.trained else o.cnn.status)
        st.set("m_pred", f"EAR: {'closed' if e.eyes_closed else 'open' if e.eyes_closed is not None else 'no face'} | "
                         f"CNN: {('closed' if o.cnn.eyes_closed else 'open') if o.cnn.trained and o.cnn.eyes_closed is not None else 'n/a'}")
        st.set("m_fps", f"{o.fps:.1f} FPS / {o.inference_ms:.0f} ms")

    def _refresh_static(self):
        self.status.set("m_eval", self._eval_text())
        self.status.set("m_cnn", self.cnn_res.status)
        self.status.set("m_ear", "ready")

    def _eval_text(self):
        p = project_path("reports/comparison.csv")
        if not p.exists():
            return "Evaluation not available"
        try:
            rows = list(csv.DictReader(open(p, encoding="utf-8")))
            return " | ".join(f"{r['model']}: acc {float(r['accuracy']):.2f} f1 {float(r['f1']):.2f}"
                              if r.get("status") == "ok" else f"{r['model']}: not available" for r in rows)
        except Exception:
            return "Evaluation not available"

    def _log_event(self, ev: dict):
        self.tree.insert("", 0, values=(datetime.now().strftime("%H:%M:%S"), ev.get("event", ""),
                                        ev.get("level", ""), ev.get("ack", ""), ev.get("verification", "")))
        for iid in self.tree.get_children()[200:]:
            self.tree.delete(iid)

    def on_close(self):
        self._stop.set(); self.audio.stop(); self.hardware.close()
        self.root.after(200, self.root.destroy)


def run() -> int:
    root = tk.Tk()
    DashboardApp(root)
    root.mainloop()
    return 0
