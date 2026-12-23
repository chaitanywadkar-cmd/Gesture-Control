import csv
import os
from datetime import datetime

import cv2

from config import LOG_PATH


class UsageLogger:
    """Writes every action to a CSV so analyze_usage.py can build reports."""

    HEADER = ["timestamp", "session", "mode", "engine", "gesture", "action", "confidence"]

    def __init__(self, path=LOG_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new_file = not os.path.exists(path)
        self._f = open(path, "a", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        if new_file:
            self._w.writerow(self.HEADER)
        self.session = datetime.now().strftime("%Y%m%d_%H%M%S")

    def log(self, mode, engine, gesture, action, conf):
        self._w.writerow([datetime.now().isoformat(timespec="seconds"), self.session,
                          mode, engine, gesture, action, round(conf, 3)])
        self._f.flush()

    def close(self):
        self._f.close()


def put(frame, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _bar(frame, x, y, w, h, frac, color, label):
    cv2.rectangle(frame, (x, y), (x + w, y + h), (110, 110, 110), 1)
    cv2.rectangle(frame, (x, y), (x + int(w * frac), y + h), color, -1)
    put(frame, label, (x, y - 4), 0.4)


def draw_hud(frame, s):
    """s: dict with mode, engine, fps, locked, gesture, conf, progress,
    lock_progress, action, action_age."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 84), (w, h), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    color = (80, 80, 255) if s["locked"] else (120, 255, 120)
    state = "LOCKED" if s["locked"] else "ACTIVE"
    put(frame, f"MODE: {s['mode']}   ENGINE: {s['engine']}   FPS: {s['fps']:.0f}   {state}",
        (10, h - 62), 0.55, color)
    put(frame, f"Gesture: {s['gesture']} ({s['conf'] * 100:.0f}%)", (10, h - 38), 0.6)
    if s["action"] and s["action_age"] < 1.5:
        put(frame, f"Action: {s['action']}", (w // 2 - 40, h - 38), 0.6, (0, 215, 255))
    put(frame, "[1]Media [2]Mouse [3]Paint [C]Engine [L]Lock [Q]Quit | ROCK = next mode | hold FIST = lock",
        (10, h - 12), 0.42, (200, 200, 200))

    bx = w - 190
    _bar(frame, bx, h - 72, 180, 8, s["progress"], (120, 255, 120), "hold")
    _bar(frame, bx, h - 48, 180, 8, s["lock_progress"], (80, 80, 255), "lock")

    if s["locked"]:
        put(frame, "LOCKED - hold FIST to unlock", (w // 2 - 170, 110), 0.8, (80, 80, 255), 2)
