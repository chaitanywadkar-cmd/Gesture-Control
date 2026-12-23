import math

import cv2
import numpy as np
import mediapipe as mp

from config import DETECT_CONF, TRACK_CONF, THUMB_RATIO, FINGER_RATIO


class HandData:
    """One detected hand with helper methods."""

    def __init__(self, landmarks, label):
        self.landmarks = landmarks
        self.lm = landmarks.landmark
        self.label = label  # "Left" or "Right"

    def _d(self, a, b):
        return math.hypot(self.lm[a].x - self.lm[b].x, self.lm[a].y - self.lm[b].y)

    def xy(self, idx, w, h):
        """Landmark position in pixels."""
        return int(self.lm[idx].x * w), int(self.lm[idx].y * h)

    def fingers_up(self):
        """[thumb, index, middle, ring, pinky] -> 1 if extended.
        Uses distances instead of up/down, so it still works when the hand is tilted."""
        thumb = 1 if self._d(4, 17) > self._d(3, 17) * THUMB_RATIO else 0
        others = [
            1 if self._d(0, tip) > self._d(0, tip - 2) * FINGER_RATIO else 0
            for tip in (8, 12, 16, 20)
        ]
        return [thumb] + others

    def pinch(self, a, b):
        """Distance between two landmarks relative to palm size (0 = touching)."""
        return self._d(a, b) / max(self._d(0, 9), 1e-6)

    def features(self):
        """63 numbers: landmarks relative to the wrist, scaled, left hand mirrored.
        Used for training and running the ML model."""
        pts = np.array([[p.x, p.y, p.z] for p in self.lm], dtype=np.float32)
        pts -= pts[0]
        if self.label == "Left":
            pts[:, 0] *= -1
        scale = float(np.abs(pts).max())
        if scale == 0:
            scale = 1.0
        return (pts / scale).flatten()


class HandTracker:
    def __init__(self):
        self._mp_hands = mp.solutions.hands
        self._draw = mp.solutions.drawing_utils
        self._hands = self._mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=DETECT_CONF,
            min_tracking_confidence=TRACK_CONF,
        )

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self._hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        label = res.multi_handedness[0].classification[0].label
        return HandData(res.multi_hand_landmarks[0], label)

    def draw(self, frame, hand):
        self._draw.draw_landmarks(frame, hand.landmarks, self._mp_hands.HAND_CONNECTIONS)
