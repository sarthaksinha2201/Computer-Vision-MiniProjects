"""Map stable gestures to actions on the Mac.

    Thumbs Up    -> volume up   (repeats while held)
    Thumbs Down  -> volume down (repeats while held)
    Open Palm    -> play / pause (works for Music, Spotify, YouTube in the browser...)
    Call Me      -> mute / unmute

System commands run on a background thread so the video never stutters.
"""

from dataclasses import dataclass
import queue
import subprocess
import threading
import time
from typing import Callable

from .gestures import Gesture

VOLUME_STEP = 6  # percent per step


# ---------------------------------------------------------------- mac commands

def _osascript(script: str) -> str:
    out = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=3)
    return out.stdout.strip()


def change_volume(delta: int) -> str:
    v = _osascript(
        "set v to (output volume of (get volume settings)) + "
        f"({delta})\nif v < 0 then set v to 0\nif v > 100 then set v to 100\n"
        "set volume output volume v without output muted\nreturn v"
    )
    return f"Volume {v}%"


def toggle_mute() -> str:
    muted = _osascript(
        "set m to not (output muted of (get volume settings))\n"
        "set volume output muted m\nreturn m"
    )
    return "Muted" if muted == "true" else "Unmuted"


NX_KEYTYPE_PLAY = 16


def media_play_pause() -> str:
    """Send the hardware Play/Pause media key (same as F8 on a Mac keyboard)."""
    import AppKit
    import Quartz

    for flags, state in ((0xA00, 0xA), (0xB00, 0xB)):  # key down, key up
        event = AppKit.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
            14, (0, 0), flags, 0, 0, None, 8, (NX_KEYTYPE_PLAY << 16) | (state << 8), -1
        )
        Quartz.CGEventPost(0, event.CGEvent())
    return "Play / Pause"


# ---------------------------------------------------------------- controller

@dataclass(frozen=True)
class Binding:
    action: Callable[[], str]
    repeat_every: float | None = None  # seconds between repeats while held; None = one-shot


DEFAULT_BINDINGS: dict[Gesture, Binding] = {
    Gesture.THUMBS_UP: Binding(lambda: change_volume(+VOLUME_STEP), repeat_every=0.35),
    Gesture.THUMBS_DOWN: Binding(lambda: change_volume(-VOLUME_STEP), repeat_every=0.35),
    Gesture.OPEN_PALM: Binding(media_play_pause),
    Gesture.CALL_ME: Binding(toggle_mute),
}


class ActionController:
    """Decides *when* to fire an action; a worker thread does the actual work."""

    def __init__(
        self,
        bindings: dict[Gesture, Binding] | None = None,
        one_shot_cooldown: float = 1.0,
        run_async: bool = True,
    ) -> None:
        self.bindings = DEFAULT_BINDINGS if bindings is None else bindings
        self.one_shot_cooldown = one_shot_cooldown
        self.run_async = run_async
        self._last_fired: dict[Gesture, float] = {}
        self.last_message = ""
        self.last_message_time = 0.0
        self._jobs: queue.Queue = queue.Queue(maxsize=4)
        if run_async:
            threading.Thread(target=self._worker, daemon=True).start()

    def update(self, gesture: Gesture | None, changed: bool, now: float | None = None) -> bool:
        """Call every frame with the stable gesture. Returns True if an action fired."""
        now = time.monotonic() if now is None else now
        binding = self.bindings.get(gesture) if gesture else None
        if binding is None:
            return False

        last = self._last_fired.get(gesture, -1e9)
        if binding.repeat_every is None:
            fire = changed and now - last >= self.one_shot_cooldown
        else:
            fire = changed or now - last >= binding.repeat_every
        if fire:
            self._last_fired[gesture] = now
            self._submit(binding.action)
        return fire

    def message(self, max_age: float = 1.5) -> str:
        """Most recent action result, for showing on screen."""
        return self.last_message if time.monotonic() - self.last_message_time < max_age else ""

    def _submit(self, action: Callable[[], str]) -> None:
        if not self.run_async:
            self._run(action)
            return
        try:
            self._jobs.put_nowait(action)
        except queue.Full:
            pass  # drop rather than lag behind the user

    def _run(self, action: Callable[[], str]) -> None:
        try:
            self.last_message = action()
        except Exception as exc:  # never let a failed command kill the video loop
            self.last_message = f"Action failed: {exc}"
        self.last_message_time = time.monotonic()

    def _worker(self) -> None:
        while True:
            self._run(self._jobs.get())
