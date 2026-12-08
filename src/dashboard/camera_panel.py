"""Live camera panel: shows the annotated frame inside a Tkinter label."""
import tkinter as tk

import cv2
from PIL import Image, ImageTk

BG = "#0b1020"


class CameraPanel(tk.Frame):
    def __init__(self, master, width=640, height=480):
        super().__init__(master, bg=BG, highlightbackground="#22d3ee", highlightthickness=1)
        self.w, self.h = width, height
        self.label = tk.Label(self, bg="black", text="Camera stopped", fg="#94a3b8", width=80, height=24)
        self.label.pack(padx=2, pady=2)
        self._img = None

    def show(self, frame_bgr):
        if frame_bgr is None:
            return
        frame = cv2.resize(frame_bgr, (self.w, self.h))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._img = ImageTk.PhotoImage(Image.fromarray(rgb))   # keep a reference
        self.label.configure(image=self._img, text="", width=self.w, height=self.h)

    def clear(self, text="Camera stopped"):
        self._img = None
        self.label.configure(image="", text=text, width=80, height=24)
