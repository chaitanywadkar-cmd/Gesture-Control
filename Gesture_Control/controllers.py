import os
import time
from datetime import datetime

import cv2
import numpy as np
import pyautogui

from config import (
    MOUSE_MARGIN, MOUSE_SMOOTHING, PINCH_ON, PINCH_OFF, DRAG_HOLD, SCROLL_GAIN,
    TOOLBAR_H, BRUSH_SIZE, ERASER_SIZE, MOVING_SPEED,
)
from gestures import SwipeDetector


class BaseController:
    name = "BASE"
    repeat = set()      # gestures that keep firing while held
    moving = False      # True while the hand moves fast (blocks static gestures)

    def __init__(self):
        self.actions = {}   # gesture -> (label, function)

    def update(self, hand, gesture, frame):
        """Called every frame a hand is visible. May return an action label."""
        return None

    def render(self, frame):
        """Called every frame (hand or not) to draw mode-specific overlays."""

    def reset(self):
        """Called when leaving the mode or locking."""
        self.moving = False


# ---------------------------------------------------------------- MEDIA
class MediaController(BaseController):
    name = "MEDIA"
    repeat = {"THUMBS UP", "PEACE"}

    def __init__(self):
        super().__init__()
        self.swipe = SwipeDetector()
        self.actions = {
            "OPEN PALM": ("Play/Pause", lambda: pyautogui.press("playpause")),
            "THUMBS UP": ("Volume Up", lambda: pyautogui.press("volumeup", presses=3)),
            "PEACE":     ("Volume Down", lambda: pyautogui.press("volumedown", presses=3)),
            "POINTING":  ("Forward", lambda: pyautogui.press("right")),
            "THREE":     ("Rewind", lambda: pyautogui.press("left")),
            "FOUR":      ("Fullscreen", lambda: pyautogui.press("f")),
            "PINKY":     ("Mute", lambda: pyautogui.press("volumemute")),
        }

    def update(self, hand, gesture, frame):
        if gesture != "OPEN PALM":
            self.swipe.clear()
            self.moving = False
            return None
        direction = self.swipe.update(hand.lm[0].x)
        self.moving = self.swipe.speed > MOVING_SPEED
        if direction == "SWIPE_RIGHT":
            pyautogui.press("nexttrack")
            return "Next track (swipe)"
        if direction == "SWIPE_LEFT":
            pyautogui.press("prevtrack")
            return "Previous track (swipe)"
        return None

    def reset(self):
        super().reset()
        self.swipe.clear()


# ---------------------------------------------------------------- MOUSE
class MouseController(BaseController):
    name = "MOUSE"

    def __init__(self):
        super().__init__()
        self.sw, self.sh = pyautogui.size()
        self.pos = None
        self.pinch_active = False
        self.pinch_start = 0.0
        self.dragging = False
        self.last_rclick = 0.0
        self.last_y = None

    def _move(self, hand):
        m = MOUSE_MARGIN
        tx = float(np.interp(hand.lm[8].x, [m, 1 - m], [0, self.sw]))
        ty = float(np.interp(hand.lm[8].y, [m, 1 - m], [0, self.sh]))
        tx = min(max(tx, 3), self.sw - 4)   # stay away from the fail-safe corner
        ty = min(max(ty, 3), self.sh - 4)
        if self.pos is None:
            self.pos = (tx, ty)
        else:
            self.pos = (self.pos[0] + (tx - self.pos[0]) / MOUSE_SMOOTHING,
                        self.pos[1] + (ty - self.pos[1]) / MOUSE_SMOOTHING)
        pyautogui.moveTo(int(self.pos[0]), int(self.pos[1]))

    def _release_drag(self):
        if self.dragging:
            pyautogui.mouseUp()
            self.dragging = False

    def update(self, hand, gesture, frame):
        now = time.time()
        label = None

        if gesture == "FIST":                      # idle: lets you reposition your hand
            self._release_drag()
            self.pinch_active = False
            self.last_y = None
            return None

        if gesture == "PEACE":                     # scroll with two fingers
            y = hand.lm[8].y
            if self.last_y is not None:
                dy = self.last_y - y
                if abs(dy) > 0.004:
                    pyautogui.scroll(int(dy * SCROLL_GAIN))
            self.last_y = y
            return None
        self.last_y = None

        # left click / drag with thumb + index pinch
        ratio = hand.pinch(4, 8)
        pinching = ratio < (PINCH_OFF if self.pinch_active else PINCH_ON)
        if pinching:
            if not self.pinch_active:
                self.pinch_active = True
                self.pinch_start = now
            if not self.dragging and now - self.pinch_start > DRAG_HOLD:
                pyautogui.mouseDown()
                self.dragging = True
                label = "Drag start"
        elif self.pinch_active:
            self.pinch_active = False
            if self.dragging:
                pyautogui.mouseUp()
                self.dragging = False
                label = "Drop"
            else:
                pyautogui.click()
                label = "Left click"

        # right click with thumb + middle pinch
        if (not pinching and hand.pinch(4, 12) < PINCH_ON
                and now - self.last_rclick > 0.8):
            pyautogui.rightClick()
            self.last_rclick = now
            label = "Right click"

        # keep the cursor still during a short pinch so clicks land accurately
        if not (pinching and not self.dragging):
            self._move(hand)
        return label

    def render(self, frame):
        h, w = frame.shape[:2]
        m = MOUSE_MARGIN
        cv2.rectangle(frame, (int(w * m), int(h * m)), (int(w * (1 - m)), int(h * (1 - m))),
                      (255, 200, 0), 2)

    def reset(self):
        super().reset()
        self._release_drag()
        self.pinch_active = False
        self.pos = None
        self.last_y = None


# ---------------------------------------------------------------- PAINT
class PaintController(BaseController):
    name = "PAINT"
    COLORS = [("Blue", (255, 0, 0)), ("Green", (0, 200, 0)), ("Red", (0, 0, 255)),
              ("Yellow", (0, 255, 255)), ("Eraser", (0, 0, 0))]

    def __init__(self):
        super().__init__()
        self.canvas = None
        self.prev = None
        self.smooth = None
        self.cursor = None
        self.color_idx = 0
        self.actions = {
            "OPEN PALM": ("Clear canvas", self.clear),
            "THUMBS UP": ("Save drawing", self.save),
        }

    def _ensure(self, frame):
        if self.canvas is None or self.canvas.shape != frame.shape:
            self.canvas = np.zeros_like(frame)

    def clear(self):
        if self.canvas is not None:
            self.canvas[:] = 0

    def save(self):
        if self.canvas is None:
            return
        os.makedirs("saved_drawings", exist_ok=True)
        out = np.full_like(self.canvas, 255)
        mask = self.canvas.any(axis=2)
        out[mask] = self.canvas[mask]
        path = os.path.join("saved_drawings", datetime.now().strftime("drawing_%Y%m%d_%H%M%S.png"))
        cv2.imwrite(path, out)

    def update(self, hand, gesture, frame):
        self._ensure(frame)
        h, w = frame.shape[:2]
        x, y = hand.xy(8, w, h)
        if self.smooth is None:
            self.smooth = (float(x), float(y))
        else:
            self.smooth = (self.smooth[0] + (x - self.smooth[0]) * 0.5,
                           self.smooth[1] + (y - self.smooth[1]) * 0.5)
        x, y = int(self.smooth[0]), int(self.smooth[1])
        label = None

        if gesture == "POINTING":                  # draw
            name, color = self.COLORS[self.color_idx]
            size = ERASER_SIZE if name == "Eraser" else BRUSH_SIZE
            if self.prev is not None:
                cv2.line(self.canvas, self.prev, (x, y), color, size)
            self.prev = (x, y)
            self.cursor = (x, y, True)
        elif gesture == "PEACE":                   # hover / pick a colour
            self.prev = None
            self.cursor = (x, y, False)
            if y < TOOLBAR_H:
                idx = min(x // (w // len(self.COLORS)), len(self.COLORS) - 1)
                if idx != self.color_idx:
                    self.color_idx = idx
                    label = "Brush: " + self.COLORS[idx][0]
        else:
            self.prev = None
            self.cursor = None
        return label

    def render(self, frame):
        h, w = frame.shape[:2]
        self._ensure(frame)
        mask = self.canvas.any(axis=2)
        frame[mask] = self.canvas[mask]

        seg = w // len(self.COLORS)
        for i, (name, color) in enumerate(self.COLORS):
            x0 = i * seg
            cv2.rectangle(frame, (x0, 0), (x0 + seg, TOOLBAR_H), color if name != "Eraser" else (60, 60, 60), -1)
            border = (255, 255, 255) if i == self.color_idx else (30, 30, 30)
            cv2.rectangle(frame, (x0, 0), (x0 + seg, TOOLBAR_H), border, 3 if i == self.color_idx else 1)
            cv2.putText(frame, name, (x0 + 10, TOOLBAR_H // 2 + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if self.cursor:
            cx, cy, drawing = self.cursor
            color = self.COLORS[self.color_idx][1]
            if drawing:
                cv2.circle(frame, (cx, cy), 8, (255, 255, 255) if color == (0, 0, 0) else color, -1)
            else:
                cv2.circle(frame, (cx, cy), 12, (255, 255, 255), 2)

    def reset(self):
        super().reset()
        self.prev = None
        self.smooth = None
        self.cursor = None
