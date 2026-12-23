"""Central settings. Tune these if a gesture feels too sensitive or too slow."""

# ---- Camera ----
CAM_INDEX = 0
FRAME_W, FRAME_H = 960, 540

# ---- MediaPipe ----
DETECT_CONF = 0.7
TRACK_CONF = 0.7

# ---- Finger detection ----
THUMB_RATIO = 1.10    # raise if the thumb is detected "up" too easily
FINGER_RATIO = 1.00

# ---- Gesture stability ----
HOLD_FRAMES = 6          # frames a gesture must be held before it fires
COOLDOWN = 0.8           # seconds between two different actions
REPEAT_INTERVAL = 0.35   # seconds between repeats (volume up/down while held)
LOCK_HOLD = 1.5          # seconds to hold FIST to lock / unlock

# ---- Swipe ----
SWIPE_DIST = 0.35        # fraction of frame width the palm must travel
SWIPE_WINDOW = 0.5       # seconds
SWIPE_COOLDOWN = 1.0
MOVING_SPEED = 0.9       # frame-widths/second; faster = hand is "moving"

# ---- Virtual mouse ----
MOUSE_MARGIN = 0.15      # unused border of the camera view (0 - 0.4)
MOUSE_SMOOTHING = 5.0    # higher = smoother but slower
PINCH_ON = 0.28          # pinch ratio below this = pinching
PINCH_OFF = 0.40         # ratio above this = released (hysteresis)
DRAG_HOLD = 0.45         # seconds of pinch before it becomes a drag
SCROLL_GAIN = 1500

# ---- Air canvas ----
TOOLBAR_H = 70
BRUSH_SIZE = 6
ERASER_SIZE = 40

# ---- ML ----
DATA_PATH = "data/gestures.csv"
MODEL_PATH = "models/gesture_model.keras"
LABELS_PATH = "models/labels.json"
ML_MIN_CONF = 0.80

# ---- Logging ----
LOG_PATH = "logs/usage_log.csv"
