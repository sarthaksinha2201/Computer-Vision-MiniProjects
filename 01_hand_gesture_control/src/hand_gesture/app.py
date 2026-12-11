"""Live webcam hand gesture app.

Run from the project folder:
    uv run python -m hand_gesture.app
Keys: q / Esc = quit
"""

import argparse
import time

import cv2

from .overlay import draw_hand, draw_hud, draw_text, hand_label_anchor
from .tracker import HandTracker

WINDOW = "Hand Gesture Control"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--hands", type=int, default=2, help="max hands to track")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(
            "Could not open the camera. On macOS, allow camera access for your terminal "
            "in System Settings → Privacy & Security → Camera."
        )

    fps, last = 0.0, time.perf_counter()
    with HandTracker(max_hands=args.hands) as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror so it feels like a mirror
            hands = tracker.process(frame)

            for hand in hands:
                draw_hand(frame, hand)
                draw_text(frame, hand.handedness, hand_label_anchor(frame, hand))

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            draw_hud(frame, [f"FPS: {fps:4.1f}", f"Hands: {len(hands)}", "q: quit"])

            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
