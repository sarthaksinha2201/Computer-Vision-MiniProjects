"""Synthetic hand landmarks for tests (normalized image coords, y grows downward)."""

import numpy as np

# An upright right hand, palm facing the camera, all fingers extended.
OPEN = np.array([
    [0.50, 0.90],                                              # 0 wrist
    [0.42, 0.85], [0.36, 0.78], [0.31, 0.72], [0.27, 0.66],   # thumb
    [0.44, 0.65], [0.43, 0.55], [0.43, 0.48], [0.43, 0.42],   # index
    [0.50, 0.64], [0.50, 0.53], [0.50, 0.45], [0.50, 0.39],   # middle
    [0.56, 0.65], [0.57, 0.55], [0.57, 0.48], [0.57, 0.43],   # ring
    [0.62, 0.67], [0.63, 0.60], [0.64, 0.55], [0.64, 0.51],   # pinky
], dtype=np.float32)


def fold(hand: np.ndarray, *fingers: str) -> np.ndarray:
    """Return a copy with the named fingers curled into the palm."""
    h = hand.copy()
    chains = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
              "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
    for f in fingers:
        if f == "thumb":
            # tuck thumb across the palm toward the middle/ring knuckles
            h[3] = [0.42, 0.74]
            h[4] = [0.50, 0.72]
            continue
        mcp, pip, dip, tip = chains[f]
        x, y = h[mcp]
        h[pip] = [x, y - 0.06]       # goes up a bit
        h[dip] = [x, y - 0.01]       # then curls back down
        h[tip] = [x, y + 0.04]       # tip ends below the knuckle
    return h


def rotate(hand: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate the whole hand around the wrist (to test rotation invariance)."""
    t = np.radians(degrees)
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], dtype=np.float32)
    return (hand - hand[0]) @ r.T + hand[0]
