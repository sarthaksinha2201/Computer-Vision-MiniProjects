import pytest

from hand_gesture.mouse import ActiveBox, PinchDetector, VirtualMouse
from hands import OPEN


class FakeBackend:
    width, height = 1000, 500

    def __init__(self):
        self.events = []

    def move(self, x, y, dragging):
        self.events.append(("drag" if dragging else "move", round(x), round(y)))

    def left_down(self, x, y, click_state):
        self.events.append(("down", click_state))

    def left_up(self, x, y, click_state):
        self.events.append(("up", click_state))

    def right_click(self, x, y):
        self.events.append(("right",))


def pinch(hand, finger_tip=8):
    h = hand.copy()
    h[4] = h[finger_tip] + [0.005, 0.005]
    return h


def kinds(backend):
    return [e[0] for e in backend.events if e[0] not in ("move", "drag")]


def test_active_box_maps_and_clamps():
    box = ActiveBox(0.2, 0.8, 0.2, 0.6)
    assert box.to_screen(0.2, 0.2, 1000, 500) == (0.0, 0.0)
    assert box.to_screen(0.8, 0.6, 1000, 500) == (999.0, 499.0)
    assert box.to_screen(0.0, 1.0, 1000, 500) == (0.0, 499.0)  # clamped
    assert box.to_screen(0.5, 0.4, 1000, 500) == pytest.approx((499.5, 249.5))


def test_pinch_hysteresis():
    p = PinchDetector(0.3, 0.45)
    events = [p.update(r) for r in (0.6, 0.29, 0.35, 0.40, 0.31, 0.5, 0.2)]
    assert events == [None, "press", None, None, None, "release", "press"]


def test_click_and_double_click():
    b = FakeBackend()
    m = VirtualMouse(b)
    seq = [(OPEN, 0.0), (pinch(OPEN), 0.1), (OPEN, 0.2), (pinch(OPEN), 0.3), (OPEN, 0.4)]
    for lm, t in seq:
        m.update(lm, is_fist=False, now=t)
    downs = [e for e in b.events if e[0] == "down"]
    assert downs == [("down", 1), ("down", 2)]
    assert kinds(b) == ["down", "up", "down", "up"]


def test_drag_while_pinched():
    b = FakeBackend()
    m = VirtualMouse(b)
    m.update(pinch(OPEN), is_fist=False, now=0.0)
    m.update(pinch(OPEN + [0.05, 0.0]), is_fist=False, now=0.1)
    assert b.events[-1][0] == "drag"


def test_right_click_with_middle_finger():
    b = FakeBackend()
    m = VirtualMouse(b)
    m.update(OPEN, is_fist=False, now=0.0)
    m.update(pinch(OPEN, finger_tip=12), is_fist=False, now=0.1)
    assert kinds(b) == ["right"]


def test_fist_freezes_cursor():
    b = FakeBackend()
    m = VirtualMouse(b)
    m.update(OPEN, is_fist=False, now=0.0)
    n = len(b.events)
    m.update(OPEN + [0.2, 0.0], is_fist=True, now=0.1)
    assert len(b.events) == n and m.frozen


def test_release_never_leaves_button_stuck():
    b = FakeBackend()
    m = VirtualMouse(b)
    m.update(pinch(OPEN), is_fist=False, now=0.0)
    m.release()
    assert kinds(b) == ["down", "up"]
    assert not m.left.pinched
