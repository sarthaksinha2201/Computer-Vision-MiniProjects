"""Control the Mac cursor with your hand.

    pointer       midpoint of thumb tip and index tip (stays put when you pinch)
    pinch         thumb + index  -> left button down; open -> button up (so you can drag)
    pinch twice   quickly        -> double-click
    middle pinch  thumb + middle -> right-click
    fist                         -> freeze the cursor (reposition your hand, like lifting a mouse)

Requires Accessibility permission for the terminal app on macOS.
"""

from dataclasses import dataclass
import time

import numpy as np

from .gestures import hand_size
from .smoothing import EMA


# ---------------------------------------------------------------- pure logic (tested)

@dataclass
class ActiveBox:
    """Region of the camera frame (normalized) that maps onto the full screen."""

    left: float = 0.2
    right: float = 0.8
    top: float = 0.15
    bottom: float = 0.65

    def to_screen(self, x: float, y: float, screen_w: int, screen_h: int) -> tuple[float, float]:
        u = np.clip((x - self.left) / (self.right - self.left), 0.0, 1.0)
        v = np.clip((y - self.top) / (self.bottom - self.top), 0.0, 1.0)
        return float(u * (screen_w - 1)), float(v * (screen_h - 1))


class PinchDetector:
    """Pinch on/off with hysteresis so the button doesn't chatter near the threshold."""

    def __init__(self, press_below: float = 0.30, release_above: float = 0.45) -> None:
        self.press_below = press_below
        self.release_above = release_above
        self.pinched = False

    def update(self, ratio: float) -> str | None:
        """Returns 'press', 'release', or None."""
        if not self.pinched and ratio < self.press_below:
            self.pinched = True
            return "press"
        if self.pinched and ratio > self.release_above:
            self.pinched = False
            return "release"
        return None


def tip_ratio(landmarks: np.ndarray, a: int, b: int) -> float:
    pts = np.asarray(landmarks, dtype=np.float32)
    return float(np.linalg.norm(pts[a, :2] - pts[b, :2])) / hand_size(pts)


def pointer_position(landmarks: np.ndarray) -> tuple[float, float]:
    pts = np.asarray(landmarks, dtype=np.float32)
    mid = (pts[4, :2] + pts[8, :2]) / 2
    return float(mid[0]), float(mid[1])


# ---------------------------------------------------------------- macOS backend

class QuartzBackend:
    """Posts real mouse events through Quartz (CoreGraphics)."""

    def __init__(self) -> None:
        import Quartz

        self.Q = Quartz
        bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        self.width, self.height = int(bounds.size.width), int(bounds.size.height)

    def _post(self, event_type, x, y, button, click_state=1) -> None:
        Q = self.Q
        ev = Q.CGEventCreateMouseEvent(None, event_type, (x, y), button)
        Q.CGEventSetIntegerValueField(ev, Q.kCGMouseEventClickState, click_state)
        Q.CGEventPost(Q.kCGHIDEventTap, ev)

    def move(self, x, y, dragging: bool) -> None:
        Q = self.Q
        kind = Q.kCGEventLeftMouseDragged if dragging else Q.kCGEventMouseMoved
        self._post(kind, x, y, Q.kCGMouseButtonLeft)

    def left_down(self, x, y, click_state) -> None:
        self._post(self.Q.kCGEventLeftMouseDown, x, y, self.Q.kCGMouseButtonLeft, click_state)

    def left_up(self, x, y, click_state) -> None:
        self._post(self.Q.kCGEventLeftMouseUp, x, y, self.Q.kCGMouseButtonLeft, click_state)

    def right_click(self, x, y) -> None:
        Q = self.Q
        self._post(Q.kCGEventRightMouseDown, x, y, Q.kCGMouseButtonRight)
        self._post(Q.kCGEventRightMouseUp, x, y, Q.kCGMouseButtonRight)


# ---------------------------------------------------------------- controller

class VirtualMouse:
    DOUBLE_CLICK_TIME = 0.45  # seconds between pinches to count as double-click

    def __init__(self, backend=None, box: ActiveBox | None = None, smoothing: float = 0.35) -> None:
        self.backend = backend or QuartzBackend()
        self.box = box or ActiveBox()
        self.ema = EMA(alpha=smoothing)
        self.left = PinchDetector()
        self.right = PinchDetector()
        self.pos: tuple[float, float] | None = None
        self.frozen = False
        self._last_click_time = -1.0
        self._click_state = 1
        self.status = ""

    def update(self, landmarks: np.ndarray, is_fist: bool, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now

        # Fist = clutch: hold the cursor still; reset smoothing so it doesn't jump on release.
        self.frozen = is_fist
        if is_fist:
            self.ema.reset()
            self.status = "Frozen"
            return

        target = self.box.to_screen(*pointer_position(landmarks), self.backend.width, self.backend.height)
        x, y = self.ema.update(target)
        self.pos = (float(x), float(y))
        self.backend.move(x, y, dragging=self.left.pinched)

        left_event = self.left.update(tip_ratio(landmarks, 4, 8))
        if left_event == "press":
            double = now - self._last_click_time < self.DOUBLE_CLICK_TIME
            self._click_state = 2 if double else 1
            self._last_click_time = now
            self.backend.left_down(x, y, self._click_state)
            self.status = "Double-click" if double else "Click"
        elif left_event == "release":
            self.backend.left_up(x, y, self._click_state)

        # Right-click only when not already holding the left button.
        if not self.left.pinched and self.right.update(tip_ratio(landmarks, 4, 12)) == "press":
            self.backend.right_click(x, y)
            self.status = "Right-click"
        elif self.left.pinched:
            self.status = "Dragging" if self.status != "Double-click" else self.status

    def release(self) -> None:
        """Call when the hand disappears or mouse mode turns off: never leave the button stuck."""
        if self.left.pinched and self.pos is not None:
            self.backend.left_up(*self.pos, self._click_state)
        self.left.pinched = False
        self.right.pinched = False
        self.ema.reset()
