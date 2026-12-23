import json
import os
import time
from collections import deque

import numpy as np

from config import (
    MODEL_PATH, LABELS_PATH, ML_MIN_CONF,
    SWIPE_DIST, SWIPE_WINDOW, SWIPE_COOLDOWN,
)


def rule_classify(hand):
    """Rule-based gesture from finger states.
    The thumb only matters for FIST vs THUMBS UP and FOUR vs OPEN PALM."""
    t, i, m, r, p = hand.fingers_up()
    four = (i, m, r, p)
    if four == (0, 0, 0, 0):
        return "THUMBS UP" if t else "FIST"
    if four == (1, 1, 1, 1):
        return "OPEN PALM" if t else "FOUR"
    return {
        (1, 0, 0, 0): "POINTING",
        (1, 1, 0, 0): "PEACE",
        (1, 1, 1, 0): "THREE",
        (0, 0, 0, 1): "PINKY",
        (1, 0, 0, 1): "ROCK",
    }.get(four, "UNKNOWN")


class MLClassifier:
    """Loads the TensorFlow model trained by train_model.py (optional)."""

    def __init__(self):
        self.available = False
        self.model = None
        self.labels = []
        if not (os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)):
            return
        try:
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            from tensorflow import keras
            self.model = keras.models.load_model(MODEL_PATH)
            with open(LABELS_PATH, encoding="utf-8") as f:
                self.labels = json.load(f)
            self.available = True
        except Exception as e:  # TensorFlow missing or model broken
            print("ML model not loaded:", e)

    def predict(self, hand):
        x = np.array([hand.features()], dtype=np.float32)
        probs = self.model(x, training=False).numpy()[0]
        i = int(probs.argmax())
        conf = float(probs[i])
        return (self.labels[i] if conf >= ML_MIN_CONF else "UNKNOWN"), conf


class Stabilizer:
    """Fires an action only after a gesture is held steadily.
    Removes flicker and accidental triggers."""

    def __init__(self, hold, cooldown, repeat_interval):
        self.hold = hold
        self.cooldown = cooldown
        self.repeat_interval = repeat_interval
        self.reset()
        self.last_fire = 0.0

    def reset(self):
        self.candidate = None
        self.count = 0
        self.fired = False

    @property
    def progress(self):
        return min(self.count / self.hold, 1.0)

    def update(self, gesture, repeat=False):
        now = time.time()
        if gesture != self.candidate:
            self.candidate = gesture
            self.count = 1
            self.fired = False
        else:
            self.count += 1
        if self.count >= self.hold:
            if not self.fired and now - self.last_fire >= self.cooldown:
                self.fired = True
                self.last_fire = now
                return True
            if repeat and self.fired and now - self.last_fire >= self.repeat_interval:
                self.last_fire = now
                return True
        return False


class SwipeDetector:
    """Detects a fast left/right palm swipe from wrist x-position (0..1)."""

    def __init__(self):
        self.hist = deque()
        self.last = 0.0
        self.speed = 0.0

    def clear(self):
        self.hist.clear()
        self.speed = 0.0

    def update(self, x):
        now = time.time()
        self.hist.append((now, x))
        while self.hist and now - self.hist[0][0] > SWIPE_WINDOW:
            self.hist.popleft()

        recent = [h for h in self.hist if now - h[0] <= 0.25]
        self.speed = 0.0
        if len(recent) >= 2:
            dt = max(recent[-1][0] - recent[0][0], 1e-3)
            self.speed = abs(recent[-1][1] - recent[0][1]) / dt

        if now - self.last > SWIPE_COOLDOWN and len(self.hist) >= 3:
            dx = self.hist[-1][1] - self.hist[0][1]
            if abs(dx) > SWIPE_DIST:
                self.last = now
                self.hist.clear()
                return "SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT"
        return None
