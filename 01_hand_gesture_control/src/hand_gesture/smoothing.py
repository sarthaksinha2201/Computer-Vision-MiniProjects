"""Make noisy per-frame predictions stable enough to act on."""

from collections import deque
from collections import Counter

import numpy as np


class GestureStabilizer:
    """Only accept a new gesture once it has won most of the last `window` frames.

    `update()` returns the stable gesture; `changed` is True on the frame it switches,
    which is when one-shot actions (like play/pause) should fire.
    """

    def __init__(self, window: int = 7, min_votes: int = 5, initial=None) -> None:
        self.history: deque = deque(maxlen=window)
        self.min_votes = min_votes
        self.current = initial
        self.changed = False

    def update(self, gesture):
        self.history.append(gesture)
        best, votes = Counter(self.history).most_common(1)[0]
        self.changed = votes >= self.min_votes and best != self.current
        if self.changed:
            self.current = best
        return self.current

    def reset(self) -> None:
        self.history.clear()


class EMA:
    """Exponential moving average for smoothing positions (e.g. a cursor)."""

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self.value: np.ndarray | None = None

    def update(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        self.value = x if self.value is None else self.alpha * x + (1 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
