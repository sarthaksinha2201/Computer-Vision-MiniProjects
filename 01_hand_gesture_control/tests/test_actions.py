from hand_gesture.actions import ActionController, Binding
from hand_gesture.gestures import Gesture


def make():
    calls = []
    bindings = {
        Gesture.OPEN_PALM: Binding(lambda: calls.append("play") or "play"),
        Gesture.THUMBS_UP: Binding(lambda: calls.append("vol+") or "vol+", repeat_every=0.5),
    }
    return ActionController(bindings, one_shot_cooldown=1.0, run_async=False), calls


def test_one_shot_fires_only_on_change():
    c, calls = make()
    c.update(Gesture.OPEN_PALM, changed=True, now=0.0)
    for t in (0.1, 0.5, 2.0, 5.0):  # still holding the palm
        c.update(Gesture.OPEN_PALM, changed=False, now=t)
    assert calls == ["play"]


def test_one_shot_cooldown_blocks_rapid_retrigger():
    c, calls = make()
    c.update(Gesture.OPEN_PALM, changed=True, now=0.0)
    c.update(Gesture.OPEN_PALM, changed=True, now=0.4)  # flicked away and back
    c.update(Gesture.OPEN_PALM, changed=True, now=1.5)
    assert calls == ["play", "play"]


def test_repeat_while_held():
    c, calls = make()
    c.update(Gesture.THUMBS_UP, changed=True, now=0.0)
    for t in (0.2, 0.5, 0.7, 1.0, 1.2):
        c.update(Gesture.THUMBS_UP, changed=False, now=t)
    assert calls == ["vol+"] * 3  # t = 0.0, 0.5, 1.0


def test_unbound_gesture_does_nothing():
    c, calls = make()
    assert not c.update(Gesture.PEACE, changed=True, now=0.0)
    assert not c.update(None, changed=True, now=0.0)
    assert calls == []


def test_failed_action_is_reported_not_raised():
    def boom():
        raise RuntimeError("nope")
    c = ActionController({Gesture.FIST: Binding(boom)}, run_async=False)
    c.update(Gesture.FIST, changed=True, now=0.0)
    assert "nope" in c.last_message
