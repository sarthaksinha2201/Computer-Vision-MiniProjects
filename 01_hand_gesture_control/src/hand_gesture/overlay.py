"""Drawing helpers for the on-screen overlay."""

import cv2
import numpy as np
from mediapipe.tasks.python.vision import HandLandmarksConnections

from .tracker import Hand

CONNECTIONS = [(c.start, c.end) for c in HandLandmarksConnections.HAND_CONNECTIONS]
FINGERTIPS = (4, 8, 12, 16, 20)

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
GREEN = (80, 220, 100)
ORANGE = (0, 165, 255)
GREY = (140, 140, 140)
RED = (60, 60, 235)
DARK = (30, 30, 30)


def draw_hand(frame: np.ndarray, hand: Hand, fingers_up: tuple[bool, ...] | None = None) -> None:
    """Draw the skeleton. Extended fingertips are big orange dots, folded ones grey."""
    h, w = frame.shape[:2]
    pts = hand.to_pixels(w, h)
    for a, b in CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), WHITE, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        if i in FINGERTIPS:
            up = True if fingers_up is None else fingers_up[FINGERTIPS.index(i)]
            cv2.circle(frame, (x, y), 9 if up else 5, ORANGE if up else GREY, -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (x, y), 4, GREEN, -1, cv2.LINE_AA)


def hand_label_anchor(frame: np.ndarray, hand: Hand) -> tuple[int, int]:
    """Point just above the hand's bounding box, for labels."""
    h, w = frame.shape[:2]
    pts = hand.to_pixels(w, h)
    x, y = pts[:, 0].min(), pts[:, 1].min()
    return int(x), max(int(y) - 12, 20)


def draw_text(frame, text, org, scale=0.7, color=WHITE, thickness=2) -> None:
    """Text with a dark outline so it is readable on any background."""
    cv2.putText(frame, text, org, FONT, scale, DARK, thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, lines: list[str]) -> None:
    """Status lines in the top-left corner."""
    for i, line in enumerate(lines):
        draw_text(frame, line, (12, 30 + i * 28), scale=0.7)
