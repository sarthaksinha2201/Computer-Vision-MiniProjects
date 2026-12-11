# 01 · Hand Gesture Control

Track your hand with the webcam, recognize gestures in real time, and use them
to control your Mac: volume, media playback, and the mouse cursor.

Built with [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
(21 landmarks per hand) and OpenCV. Everything runs locally; nothing is sent anywhere.

## Quick start

```bash
cd 01_hand_gesture_control
uv sync                                   # install dependencies (Python 3.12)
uv run python scripts/download_model.py   # one-time: fetch the 7.8 MB hand model
uv run python -m hand_gesture.app
```

### Keys

| Key | Action |
|-----|--------|
| `m` | Cycle mode: **off → media → mouse → off** |
| `q` / `Esc` | Quit |

### Options

```bash
uv run python -m hand_gesture.app --list-cameras   # show cameras
uv run python -m hand_gesture.app --camera 0       # pick a camera
uv run python -m hand_gesture.app --mode media     # start in a mode
uv run python -m hand_gesture.app --hands 1        # track only one hand
```

## Gestures

Recognized in every mode and shown above each hand, e.g. `Right: 2 | Peace`.

| Gesture | How |
|---------|-----|
| Fist | All fingers closed |
| Open Palm | All five fingers up |
| Point | Index only |
| Peace | Index + middle |
| Three | Index + middle + ring |
| Rock | Index + pinky (thumb in or out) |
| Call Me | Thumb + pinky |
| Thumbs Up / Down | Thumb only, pointing roughly up / down |
| Pinch | Thumb tip touching index tip |
| OK | Pinch with the other three fingers up |

## Modes

**Off**: only recognize and label. Nothing on your Mac is touched.

**Media** (red border, `MODE: MEDIA`)

| Gesture | Action |
|---------|--------|
| Thumbs Up | Volume +6% (repeats while held) |
| Thumbs Down | Volume −6% (repeats while held) |
| Open Palm | Play / Pause (system media key: Music, Spotify, YouTube…) |
| Call Me | Mute / unmute |

**Mouse** (red border + red box, `MODE: MOUSE`)

| Gesture | Action |
|---------|--------|
| Move hand | Cursor follows the point between thumb and index tips |
| Pinch thumb + index | Click; hold the pinch to drag |
| Pinch twice quickly | Double-click |
| Pinch thumb + middle | Right-click |
| Fist | Freeze the cursor (reposition your hand, like lifting a mouse) |

The red box is the part of the camera view mapped to your whole screen. The
right hand drives the cursor when visible.

## macOS permissions

Grant these to the app you run it from (Terminal, iTerm, VS Code…) in
**System Settings → Privacy & Security**, then restart that app:

- **Camera**: required.
- **Accessibility**: required for mouse mode and the play/pause key.

If your iPhone shows up as a camera (Continuity Camera), the app still prefers
the built-in FaceTime camera. To turn that off on the phone: Settings → General →
AirPlay & Continuity → Continuity Camera.

## How it works

```
webcam frame ─► mirror ─► MediaPipe Hand Landmarker ─► 21 landmarks per hand
                                                          │
                   fingers.py   which fingers are up (distances + joint angles,
                                works with the hand rotated any way)
                                                          │
                   gestures.py  finger pattern + pinch distance ─► gesture name
                                                          │
                   smoothing.py gesture must win 5 of the last 7 frames
                                                          │
            ┌─────────────────────────────┬───────────────┴──────────────┐
        overlay.py                    actions.py                    mouse.py
     skeleton + labels       volume / mute / play-pause      cursor, click, drag
                             (background thread)             (Quartz events)
```

| File | Purpose |
|------|---------|
| `src/hand_gesture/app.py` | Main loop, modes, keys, CLI |
| `src/hand_gesture/tracker.py` | MediaPipe wrapper → `Hand(landmarks, handedness, score)` |
| `src/hand_gesture/fingers.py` | Finger up/down detection |
| `src/hand_gesture/gestures.py` | Gesture classification |
| `src/hand_gesture/smoothing.py` | Gesture debouncing + cursor smoothing |
| `src/hand_gesture/actions.py` | Media-mode actions |
| `src/hand_gesture/mouse.py` | Mouse-mode logic |
| `src/hand_gesture/cameras.py` | Pick the camera by name |
| `src/hand_gesture/overlay.py` | Drawing |

## Tests

```bash
uv run pytest
```

The tests use synthetic hand landmarks (`tests/hands.py`), so they need no camera.

## Ideas for later

- Add your own gesture: a new pattern in `PATTERNS` (`gestures.py`) and a binding in `DEFAULT_BINDINGS` (`actions.py`).
- Scroll with two fingers, swipe to switch desktops.
- Train a small classifier on recorded landmarks for custom gestures.
