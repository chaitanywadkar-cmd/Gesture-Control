"""Gesture Control Pro - main application.

Modes:  MEDIA (media/volume/swipe)  |  MOUSE (virtual mouse)  |  PAINT (air canvas)
Keys:   1/2/3 modes, C switch rules/ML engine, L lock, Q quit
"""
import time

import cv2
import pyautogui

from config import (CAM_INDEX, FRAME_W, FRAME_H, HOLD_FRAMES, COOLDOWN,
                    REPEAT_INTERVAL, LOCK_HOLD)
from hand_tracker import HandTracker
from gestures import rule_classify, MLClassifier, Stabilizer
from controllers import MediaController, MouseController, PaintController
from utils import UsageLogger, draw_hud

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True     # throw the mouse into the top-left corner to emergency-stop


def main():
    tracker = HandTracker()
    ml = MLClassifier()
    use_ml = ml.available
    controllers = [MediaController(), MouseController(), PaintController()]
    mode_idx = 0
    stab = Stabilizer(HOLD_FRAMES, COOLDOWN, REPEAT_INTERVAL)
    logger = UsageLogger()

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    locked = False
    fist_start = None
    lock_toggled = False
    last_action, last_action_time = "", 0.0
    fps, prev_t = 0.0, time.time()

    def set_mode(idx):
        nonlocal mode_idx, last_action, last_action_time
        controllers[mode_idx].reset()
        mode_idx = idx % len(controllers)
        controllers[mode_idx].reset()
        stab.reset()
        last_action, last_action_time = "Mode: " + controllers[mode_idx].name, time.time()
        logger.log(controllers[mode_idx].name, "ML" if use_ml else "RULES", "-", last_action, 1.0)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_t, 1e-3))
            prev_t = now

            mode = controllers[mode_idx]
            engine = "ML" if use_ml else "RULES"
            hand = tracker.process(frame)
            gesture, rule_g, conf = "NO HAND", "NO HAND", 1.0
            progress = 0.0
            fired = None

            if hand:
                tracker.draw(frame, hand)
                rule_g = rule_classify(hand)
                gesture = rule_g
                if use_ml:
                    gesture, conf = ml.predict(hand)

                # ---- long FIST = lock / unlock
                if rule_g == "FIST":
                    if fist_start is None:
                        fist_start = now
                    if now - fist_start >= LOCK_HOLD and not lock_toggled:
                        locked = not locked
                        lock_toggled = True
                        mode.reset()
                        stab.reset()
                        fired = "Locked" if locked else "Unlocked"
                else:
                    fist_start, lock_toggled = None, False

                # ---- normal control
                if not locked:
                    result = mode.update(hand, rule_g, frame)
                    fired = result or fired
                    stab_g = "MOVING" if mode.moving else gesture
                    actionable = stab_g == "ROCK" or stab_g in mode.actions
                    if stab.update(stab_g, repeat=stab_g in mode.repeat) and actionable:
                        if stab_g == "ROCK":
                            set_mode(mode_idx + 1)
                            mode = controllers[mode_idx]
                        else:
                            name, fn = mode.actions[stab_g]
                            fn()
                            fired = name
                    progress = stab.progress if actionable else 0.0
            else:
                fist_start, lock_toggled = None, False
                mode.reset()
                stab.reset()

            mode.render(frame)

            if fired:
                last_action, last_action_time = fired, now
                logger.log(mode.name, engine, gesture, fired, conf)

            lock_progress = 0.0
            if fist_start is not None and not lock_toggled:
                lock_progress = min((now - fist_start) / LOCK_HOLD, 1.0)

            draw_hud(frame, {
                "mode": mode.name, "engine": engine, "fps": fps, "locked": locked,
                "gesture": gesture, "conf": conf, "progress": progress,
                "lock_progress": lock_progress, "action": last_action,
                "action_age": now - last_action_time,
            })
            cv2.imshow("Gesture Control Pro", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (ord("1"), ord("2"), ord("3")):
                set_mode(key - ord("1"))
            elif key == ord("l"):
                locked = not locked
                controllers[mode_idx].reset()
                stab.reset()
            elif key == ord("c"):
                if ml.available:
                    use_ml = not use_ml
                else:
                    last_action, last_action_time = "No ML model yet (see README)", time.time()
    except pyautogui.FailSafeException:
        print("Fail-safe triggered: mouse moved to the top-left corner. Stopping.")
    finally:
        for c in controllers:
            c.reset()
        cap.release()
        cv2.destroyAllWindows()
        logger.close()


if __name__ == "__main__":
    main()
