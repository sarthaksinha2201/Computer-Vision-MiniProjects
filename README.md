# Computer Vision Mini Projects

A collection of small, self-contained computer vision projects. Each project
lives in its own numbered folder with its own environment (managed by
[uv](https://docs.astral.sh/uv/)), so dependencies never clash.

## Projects

| # | Project | Description |
|---|---------|-------------|
| 01 | [Hand Gesture Control](01_hand_gesture_control/) | Track your hand with the webcam, recognize gestures, and control your Mac with them. |

## Running a project

```bash
cd 01_hand_gesture_control
uv sync
uv run python -m hand_gesture.app
```

See each project's README for details.
