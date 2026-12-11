"""Thin wrapper around MediaPipe's HandLandmarker (Tasks API)."""

from dataclasses import dataclass
import os
from pathlib import Path
import time

# Quiet MediaPipe/TFLite native logging (must be set before import).
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"


@dataclass
class Hand:
    """One detected hand.

    landmarks: (21, 3) array of normalized x, y (0..1 of frame size) and relative z.
    handedness: "Left" or "Right" (correct for a mirrored/selfie frame).
    """

    landmarks: np.ndarray
    handedness: str
    score: float

    def to_pixels(self, width: int, height: int) -> np.ndarray:
        """Return (21, 2) integer pixel coordinates."""
        return (self.landmarks[:, :2] * [width, height]).astype(int)


class HandTracker:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL,
        max_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run: uv run python scripts/download_model.py"
            )
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray) -> list[Hand]:
        """Detect hands in a BGR frame (already mirrored for a selfie view)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode needs strictly increasing timestamps in milliseconds.
        ts = max(int(time.monotonic() * 1000), self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)

        hands = []
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            hands.append(Hand(arr, handed[0].category_name, handed[0].score))
        return hands

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
