"""Find cameras by name so we pick the Mac's built-in webcam.

macOS also offers a nearby iPhone as a webcam (Continuity Camera), and it often
lands on OpenCV index 0. OpenCV's AVFoundation backend numbers cameras by sorting
them on their uniqueID, so we do the same to translate names into indices.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Camera:
    index: int
    name: str
    built_in: bool


def list_cameras() -> list[Camera]:
    try:
        import AVFoundation as AV
    except ImportError:
        return []
    devices = AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo)
    devices = sorted(devices, key=lambda d: str(d.uniqueID()))  # same order as OpenCV
    return [
        Camera(
            index=i,
            name=str(d.localizedName()),
            built_in=str(d.deviceType()) == str(AV.AVCaptureDeviceTypeBuiltInWideAngleCamera),
        )
        for i, d in enumerate(devices)
    ]


def default_camera_index() -> int:
    """Index of the built-in camera, else the first camera, else 0."""
    cameras = list_cameras()
    for cam in cameras:
        if cam.built_in:
            return cam.index
    return cameras[0].index if cameras else 0
