import pytest

from hand_gesture.fingers import finger_state
from hands import OPEN, fold, rotate

ALL = ("thumb", "index", "middle", "ring", "pinky")


@pytest.mark.parametrize("angle", [0, 45, 90, -90, 180])
def test_open_hand_any_rotation(angle):
    assert finger_state(rotate(OPEN, angle)).pattern() == "11111"


@pytest.mark.parametrize("angle", [0, 90, 180])
def test_fist(angle):
    assert finger_state(rotate(fold(OPEN, *ALL), angle)).count == 0


def test_peace_sign():
    assert finger_state(fold(OPEN, "thumb", "ring", "pinky")).pattern() == "01100"


def test_thumb_only():
    assert finger_state(fold(OPEN, "index", "middle", "ring", "pinky")).pattern() == "10000"


def test_three_fingers():
    assert finger_state(fold(OPEN, "thumb", "pinky")).count == 3
