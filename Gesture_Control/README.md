# Gesture Control Pro

A real-time, multi-mode hand-gesture interface built with Python, OpenCV and MediaPipe,
with an optional TensorFlow classifier trained on your own data and a usage-analytics module.

## Features
- **3 control modes**: Media control, Virtual mouse, Air canvas (paint in the air)
- **Swipe detection**: swipe your open palm left/right for previous/next track
- **Stability engine**: a gesture must be held briefly before it fires (no flicker, no accidental triggers); volume repeats while held
- **Safety lock**: hold a fist for 1.5 s to lock/unlock all control
- **Rotation-tolerant finger detection** (distance based, works when your hand is tilted)
- **Two engines**: rule-based or TensorFlow neural network (switch live with `C`)
- **Own-data ML pipeline**: collect samples, train, evaluate (accuracy curve and confusion matrix)
- **Usage analytics**: every action is logged to CSV; `analyze_usage.py` builds a dashboard (CSV also works in Power BI / Tableau)
- Live HUD: mode, FPS, gesture, confidence, hold progress, last action

## Setup (Python 3.11, Windows)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python main.py

## Gestures
Fingers are read as [thumb, index, middle, ring, pinky].

| Gesture | Shape |
|---|---|
| Open palm | all 5 fingers open |
| Four | 4 fingers up, thumb tucked |
| Fist | all closed |
| Thumbs up | fist, thumb out |
| Pointing | index only |
| Peace | index + middle |
| Three | index + middle + ring |
| Pinky | little finger only |
| Rock | index + pinky |

### Global
| Gesture | Action |
|---|---|
| Rock (hold) | Switch to the next mode |
| Fist (hold 1.5 s) | Lock / unlock |

### Media mode (`1`)
| Gesture | Action |
|---|---|
| Open palm | Play / Pause |
| Swipe palm right / left | Next / Previous track |
| Thumbs up (hold) | Volume up (repeats) |
| Peace (hold) | Volume down (repeats) |
| Pointing | Forward (right arrow) |
| Three | Rewind (left arrow) |
| Four | Fullscreen (`f`) |
| Pinky | Mute |

### Mouse mode (`2`)
| Gesture | Action |
|---|---|
| Index fingertip | Move cursor (inside the yellow box) |
| Thumb + index pinch (quick) | Left click |
| Thumb + index pinch (hold) | Drag and drop |
| Thumb + middle pinch | Right click |
| Peace (move up/down) | Scroll |
| Fist | Pause cursor so you can reposition your hand |

### Paint mode (`3`)
| Gesture | Action |
|---|---|
| Pointing | Draw |
| Peace | Hover; move over the top toolbar to pick a colour or the eraser |
| Open palm (hold) | Clear canvas |
| Thumbs up (hold) | Save drawing to `saved_drawings/` |

Emergency stop: move the mouse to the top-left corner of the screen (PyAutoGUI fail-safe) or press `Q`.

## Train your own model (TensorFlow)
    pip install -r requirements-ml.txt
    python collect_data.py     # keys 0-9 pick a gesture, SPACE records, ~300 samples each
    python train_model.py      # saves models/gesture_model.keras + reports/*.png
    python main.py             # press C to switch between RULES and ML

Landmarks are normalised (relative to the wrist, scaled, left hand mirrored), so one model works
for both hands and any distance from the camera.

## Usage analytics
    python analyze_usage.py    # -> reports/usage_dashboard.png, reports/action_summary.csv

## Project structure
    main.py            app loop, modes, lock, HUD
    config.py          all tunable settings
    hand_tracker.py    MediaPipe wrapper, finger states, ML features
    gestures.py        rule classifier, ML classifier, stabilizer, swipe detector
    controllers.py     Media / Mouse / Paint controllers
    utils.py           CSV logger and HUD drawing
    collect_data.py    dataset recorder
    train_model.py     TensorFlow training and evaluation
    analyze_usage.py   analytics dashboard

## Future ideas
- Two-hand gestures (zoom with both hands)
- Custom gesture-to-action mapping from a JSON file
- Presentation mode (slide control + laser pointer)
- Sign-language alphabet recognition with a larger dataset
- Package as a Windows .exe with PyInstaller
