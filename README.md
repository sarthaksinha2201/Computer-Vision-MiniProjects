# Computer Vision Mini Projects

A collection of small, self-contained computer vision projects. Each project
lives in its own numbered folder with its own environment (managed by
[uv](https://docs.astral.sh/uv/)), so dependencies never clash.

## Projects

| # | Project | Description |
|---|---------|-------------|
| 01 | [Hand Gesture Control](01_hand_gesture_control/) | Recognize 11 hand gestures from the webcam; control volume, media playback and the mouse cursor. MediaPipe + OpenCV. |

## Running a project

```bash
cd 01_hand_gesture_control
uv sync
uv run python scripts/download_model.py   # one-time model download
uv run python -m hand_gesture.app
```

See each project's README for details.

## Adding a project

1. Create a numbered folder, e.g. `02_face_mesh/`.
2. Inside it: `uv init --python 3.12`, then `uv add` the dependencies it needs.
3. Add a row to the table above.
