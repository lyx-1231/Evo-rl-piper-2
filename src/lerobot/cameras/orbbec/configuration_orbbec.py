"""Configuration for RGB-only capture using Orbbec SDK v2."""

from dataclasses import dataclass

from ..configs import CameraConfig, ColorMode, Cv2Rotation


@CameraConfig.register_subclass("orbbec")
@dataclass(kw_only=True)
class OrbbecCameraConfig(CameraConfig):
    """Select an Orbbec color sensor by serial number, without enabling depth.

    MJPEG is requested from the color sensor and decoded to RGB by default.
    Width and height describe the output image, including any rotation.
    """

    serial_number: str
    fps: int = 30
    width: int = 640
    height: int = 480
    color_mode: ColorMode = ColorMode.RGB
    rotation: Cv2Rotation = Cv2Rotation.NO_ROTATION
    warmup_s: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.serial_number, str) or not self.serial_number.strip():
            raise ValueError("An Orbbec serial_number is required.")
        self.color_mode = ColorMode(self.color_mode)
        self.rotation = Cv2Rotation(self.rotation)
        for name in ("fps", "width", "height"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"Orbbec {name} must be a positive integer.")
        if self.warmup_s < 0:
            raise ValueError("warmup_s must be non-negative.")
