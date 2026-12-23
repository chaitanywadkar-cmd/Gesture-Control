"""Record your own gesture samples for the TensorFlow model.

Keys:  0-9 choose a gesture label | SPACE start/stop recording | Q quit
Tip:   record ~300 samples per gesture; move your hand slightly, change distance,
       and use both hands for a more robust model.
"""
import csv
import os

import cv2

from config import CAM_INDEX, DATA_PATH
from hand_tracker import HandTracker
from utils import put

LABELS = ["OPEN PALM", "FIST", "THUMBS UP", "PEACE", "POINTING",
          "THREE", "FOUR", "PINKY", "ROCK", "UNKNOWN"]   # keys 0..9
TARGET = 300


def load_counts():
    counts = {l: 0 for l in LABELS}
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, encoding="utf-8") as f:
            next(f, None)
            for row in csv.reader(f):
                if row and row[0] in counts:
                    counts[row[0]] += 1
    return counts


def main():
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    new_file = not os.path.exists(DATA_PATH)
    f = open(DATA_PATH, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["label"] + [f"f{i}" for i in range(63)])

    counts = load_counts()
    tracker = HandTracker()
    cap = cv2.VideoCapture(CAM_INDEX)
    current, recording, tick = 0, False, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        hand = tracker.process(frame)
        label = LABELS[current]
        if hand:
            tracker.draw(frame, hand)
            tick += 1
            if recording and tick % 2 == 0:       # every 2nd frame for variety
                writer.writerow([label] + [f"{v:.5f}" for v in hand.features()])
                counts[label] += 1

        for i, l in enumerate(LABELS):
            mark = ">" if i == current else " "
            col = (0, 255, 0) if counts[l] >= TARGET else (255, 255, 255)
            put(frame, f"{mark}[{i}] {l}: {counts[l]}", (10, 25 + i * 24), 0.55, col)
        status = "RECORDING" if recording else "PAUSED (press SPACE)"
        put(frame, f"{label} - {status}", (10, frame.shape[0] - 15), 0.7,
            (0, 0, 255) if recording else (0, 215, 255), 2)
        cv2.imshow("Collect gesture data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            recording = not recording
        elif ord("0") <= key <= ord("9"):
            current = key - ord("0")
            recording = False

    f.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
