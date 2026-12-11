import pytest

from hand_gesture.gestures import Gesture, classify
from hand_gesture.smoothing import GestureStabilizer
from hands import OPEN, fold, rotate

LONG = ("index", "middle", "ring", "pinky")


def pinched(hand):
    h = hand.copy()
    h[4] = h[8] + [0.01, 0.01]  # thumb tip touching index tip
    h[3] = (h[2] + h[4]) / 2
    return h


@pytest.mark.parametrize(
    "hand, expected",
    [
        (OPEN, Gesture.OPEN_PALM),
        (fold(OPEN, "thumb", *LONG), Gesture.FIST),
        (fold(OPEN, "thumb", "middle", "ring", "pinky"), Gesture.POINT),
        (fold(OPEN, "thumb", "ring", "pinky"), Gesture.PEACE),
        (fold(OPEN, "thumb", "middle", "ring"), Gesture.ROCK),
        (fold(OPEN, "index", "middle", "ring"), Gesture.CALL_ME),
        (fold(OPEN, *LONG), Gesture.THUMBS_UP),
        (rotate(fold(OPEN, *LONG), 180), Gesture.THUMBS_DOWN),
        (pinched(fold(OPEN, "middle", "ring", "pinky")), Gesture.PINCH),
        (pinched(OPEN), Gesture.OK),
    ],
)
def test_classify(hand, expected):
    assert classify(hand) == expected


@pytest.mark.parametrize("angle", [-60, -45, 90])  # thumb points left/right
def test_thumb_sideways_is_not_thumbs_up(angle):
    assert classify(rotate(fold(OPEN, *LONG), angle)) == Gesture.NONE


def test_stabilizer_ignores_flicker():
    s = GestureStabilizer(window=7, min_votes=5)
    seq = ["fist"] * 6 + ["palm"] + ["fist"] * 2
    out = [s.update(g) for g in seq]
    assert out[-1] == "fist"
    assert "palm" not in out


def test_stabilizer_reports_change_once():
    s = GestureStabilizer(window=5, min_votes=3)
    changes = []
    for g in ["a"] * 5 + ["b"] * 5:
        s.update(g)
        changes.append(s.changed)
    assert changes.count(True) == 2  # None->a, a->b
