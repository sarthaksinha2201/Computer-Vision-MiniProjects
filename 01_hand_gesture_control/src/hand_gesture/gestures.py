"""Turn landmarks + finger state into a named gesture."""

from enum import Enum

import numpy as np

from .fingers import FingerState, finger_state


class Gesture(str, Enum):
    NONE = "None"
    FIST = "Fist"
    OPEN_PALM = "Open Palm"
    POINT = "Point"
    PEACE = "Peace"
    THREE = "Three"
    ROCK = "Rock"
    CALL_ME = "Call Me"
    THUMBS_UP = "Thumbs Up"
    THUMBS_DOWN = "Thumbs Down"
    PINCH = "Pinch"
    OK = "OK"


# Finger patterns (thumb, index, middle, ring, pinky) -> gesture
PATTERNS = {
    "00000": Gesture.FIST,
    "11111": Gesture.OPEN_PALM,
    "01000": Gesture.POINT,
    "01100": Gesture.PEACE,
    "01110": Gesture.THREE,
    "01001": Gesture.ROCK,
    "11001": Gesture.ROCK,  # many people do "rock" with the thumb out too
    "10001": Gesture.CALL_ME,
}

PINCH_RATIO = 0.35  # thumb-index distance relative to palm size


def hand_size(pts: np.ndarray) -> float:
    """Wrist to middle-finger knuckle: a scale reference independent of camera distance."""
    return float(np.linalg.norm(pts[9, :2] - pts[0, :2])) + 1e-9


def pinch_distance(landmarks: np.ndarray) -> float:
    """Thumb tip to index tip, normalized by hand size (≈0 when touching)."""
    pts = np.asarray(landmarks, dtype=np.float32)
    return float(np.linalg.norm(pts[4, :2] - pts[8, :2])) / hand_size(pts)


def _thumb_direction(pts: np.ndarray) -> str | None:
    """'up' / 'down' if the thumb points roughly vertically, else None."""
    v = pts[4, :2] - pts[2, :2]
    angle = np.degrees(np.arctan2(-v[1], v[0]))  # 90 = straight up on screen
    if 45 <= angle <= 135:
        return "up"
    if -135 <= angle <= -45:
        return "down"
    return None


def classify(landmarks: np.ndarray, state: FingerState | None = None) -> Gesture:
    pts = np.asarray(landmarks, dtype=np.float32)
    state = state or finger_state(pts)
    up = state.as_tuple

    # Pinch-based gestures first: when thumb and index touch, the
    # finger-up detection for those two is unreliable.
    # The index tip must be reaching out (not curled into the palm), otherwise a
    # fist with the thumb tucked over the fingers would look like a pinch.
    index_reaching = np.linalg.norm(pts[8, :2] - pts[0, :2]) > np.linalg.norm(pts[5, :2] - pts[0, :2])
    if index_reaching and pinch_distance(pts) < PINCH_RATIO:
        if up[2] and up[3] and up[4]:
            return Gesture.OK
        if not (up[2] and up[3]):
            return Gesture.PINCH

    if state.pattern() == "10000":
        direction = _thumb_direction(pts)
        if direction == "up":
            return Gesture.THUMBS_UP
        if direction == "down":
            return Gesture.THUMBS_DOWN
        return Gesture.NONE

    return PATTERNS.get(state.pattern(), Gesture.NONE)
