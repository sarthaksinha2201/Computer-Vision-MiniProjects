"""Work out which fingers are extended from the 21 hand landmarks.

Landmark indices (MediaPipe):
    0 wrist
    thumb  1 CMC, 2 MCP, 3 IP,  4 tip
    index  5 MCP, 6 PIP, 7 DIP, 8 tip
    middle 9 .. 12, ring 13 .. 16, pinky 17 .. 20

We use distances and joint angles rather than raw x/y comparisons, so it works
whichever way the hand is rotated (pointing up, sideways, or down).
"""

from dataclasses import dataclass

import numpy as np

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
# (mcp, pip, dip, tip) for the four long fingers
LONG_FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at b (degrees) formed by a-b-c. 180 = perfectly straight."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


@dataclass(frozen=True)
class FingerState:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    @property
    def as_tuple(self) -> tuple[bool, ...]:
        return (self.thumb, self.index, self.middle, self.ring, self.pinky)

    @property
    def count(self) -> int:
        return sum(self.as_tuple)

    def pattern(self) -> str:
        """e.g. '01100' for index + middle up."""
        return "".join("1" if up else "0" for up in self.as_tuple)


def finger_state(landmarks: np.ndarray) -> FingerState:
    """landmarks: (21, 2 or 3) array. Only x, y are used (z from the model is noisy)."""
    pts = np.asarray(landmarks, dtype=np.float32)[:, :2]
    wrist = pts[0]

    long_up = []
    for mcp, pip, dip, tip in LONG_FINGERS:
        # Extended if the tip is clearly farther from the wrist than the PIP joint
        # AND the finger is fairly straight at the PIP joint.
        farther = _dist(pts[tip], wrist) > _dist(pts[pip], wrist) * 1.1
        straight = _angle(pts[mcp], pts[pip], pts[tip]) > 140
        long_up.append(farther and straight)

    # Thumb: straight at the IP joint, and its tip sticks out away from the palm
    # (farther from the pinky knuckle than the thumb's own MCP joint is).
    thumb_straight = _angle(pts[2], pts[3], pts[4]) > 150
    thumb_out = _dist(pts[4], pts[17]) > _dist(pts[2], pts[17]) * 1.15
    thumb_up = thumb_straight and thumb_out

    return FingerState(thumb_up, *long_up)
