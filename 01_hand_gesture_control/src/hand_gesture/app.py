"""Live webcam hand gesture app.

Run from the project folder:
    uv run python -m hand_gesture.app
Keys:
    m       toggle control mode (gestures control your Mac)
    q / Esc quit
"""

import argparse
import time

import cv2

from .actions import ActionController
from .cameras import default_camera_index, list_cameras
from .fingers import finger_state
from .gestures import Gesture, classify
from .overlay import RED, draw_hand, draw_hud, draw_text, hand_label_anchor
from .smoothing import GestureStabilizer
from .tracker import HandTracker

WINDOW = "Hand Gesture Control"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--camera", type=int, default=None,
        help="camera index (default: the Mac's built-in camera; see --list-cameras)",
    )
    p.add_argument("--list-cameras", action="store_true", help="print available cameras and exit")
    p.add_argument("--hands", type=int, default=2, help="max hands to track")
    p.add_argument(
        "--control", action="store_true",
        help="start with control mode ON (default OFF; press m to toggle)",
    )
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    return p.parse_args()


def open_camera(index: int | None) -> cv2.VideoCapture:
    """Open the requested camera, or the Mac's built-in webcam by default."""
    if index is None:
        index = default_camera_index()
    names = {c.index: c.name for c in list_cameras()}
    print(f"Using camera {index}: {names.get(index, 'unknown')}")
    return cv2.VideoCapture(index)


def main() -> None:
    args = parse_args()
    if args.list_cameras:
        for cam in list_cameras():
            print(f"{cam.index}: {cam.name}{'  (built-in)' if cam.built_in else ''}")
        return
    cap = open_camera(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(
            "Could not open the camera. On macOS, allow camera access for your terminal "
            "in System Settings → Privacy & Security → Camera."
        )

    fps, last = 0.0, time.perf_counter()
    # One stabilizer per hand, so left and right gestures don't interfere.
    stabilizers = {"Left": GestureStabilizer(), "Right": GestureStabilizer()}
    controller = ActionController()
    control_on = args.control
    with HandTracker(max_hands=args.hands) as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror so it feels like a mirror
            hands = tracker.process(frame)

            total = 0
            seen = set()
            for hand in hands:
                state = finger_state(hand.landmarks)
                total += state.count
                stab = stabilizers.setdefault(hand.handedness, GestureStabilizer())
                gesture = stab.update(classify(hand.landmarks, state))
                seen.add(hand.handedness)
                if control_on:
                    controller.update(gesture, stab.changed)

                draw_hand(frame, hand, state.as_tuple)
                label = f"{hand.handedness}: {state.count}"
                if gesture and gesture is not Gesture.NONE:
                    label += f" | {gesture.value}"
                draw_text(frame, label, hand_label_anchor(frame, hand), scale=0.9)

            # Forget history for hands that left the frame.
            for side, stab in stabilizers.items():
                if side not in seen:
                    stab.reset()
                    stab.current = None

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            draw_hud(frame, [
                f"FPS: {fps:4.1f}",
                f"Hands: {len(hands)}",
                f"Fingers up: {total}",
                "m: control mode   q: quit",
            ])
            h, w = frame.shape[:2]
            if control_on:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), RED, 6)
                draw_text(frame, "CONTROL ON", (w - 230, 40), scale=0.9, color=RED)
                if msg := controller.message():
                    draw_text(frame, msg, (w // 2 - 120, h - 40), scale=1.2)
            else:
                draw_text(frame, "control off", (w - 190, 40), scale=0.7)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                control_on = not control_on

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
