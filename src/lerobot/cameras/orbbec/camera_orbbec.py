"""Orbbec SDK v2 camera backend. Only the color sensor is enabled."""

import logging
import time
from threading import Condition, Event, Thread
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError

from ..camera import Camera
from ..configs import ColorMode
from ..utils import get_cv2_rotation
from .configuration_orbbec import OrbbecCameraConfig

logger = logging.getLogger(__name__)


def _load_sdk():
    # Keep the SDK optional for users of other camera types.
    try:
        import pyorbbecsdk
    except ImportError as error:
        raise ImportError("Orbbec RGB capture requires `pip install pyorbbecsdk2` (SDK v2).") from error
    return pyorbbecsdk


class OrbbecCamera(Camera):
    """Read MJPEG from COLOR_SENSOR and expose fresh RGB/BGR frames to LeRobot."""

    def __init__(self, config: OrbbecCameraConfig):
        super().__init__(config)
        self.config = config
        self.serial_number = config.serial_number
        self.rotation = get_cv2_rotation(config.rotation)
        self.capture_width, self.capture_height = config.width, config.height
        if self.rotation in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            self.capture_width, self.capture_height = config.height, config.width
        self._context: Any = None
        self._pipeline: Any = None
        self._started = False
        self._thread: Thread | None = None
        self._stop = Event()
        self._condition = Condition()
        self._frame: NDArray[np.uint8] | None = None
        self._timestamp = 0.0
        self._sequence = 0
        self._consumed_sequence = 0
        self._error: Exception | None = None

    def __str__(self) -> str:
        return f"OrbbecCamera({self.serial_number})"

    @property
    def is_connected(self) -> bool:
        return self._started

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        ob = _load_sdk()
        context = ob.Context()
        devices = context.query_devices()
        return [
            {
                "name": devices.get_device_name_by_index(i),
                "type": "orbbec",
                "id": devices.get_device_serial_number_by_index(i),
            }
            for i in range(devices.get_count())
        ]

    @check_if_already_connected
    def connect(self, warmup: bool = True) -> None:
        ob = _load_sdk()
        self._stop.clear()
        with self._condition:
            self._error = None
            self._frame = None
            self._sequence = self._consumed_sequence = 0
        try:
            # The SDK context must outlive device handles and the pipeline.
            self._context = ob.Context()
            device = self._context.query_devices().get_device_by_serial_number(self.serial_number)
            if device is None:
                raise ConnectionError(f"No Orbbec camera with serial {self.serial_number}.")
            self._pipeline = ob.Pipeline(device)
            profile = self._pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
            color_profile = profile.get_video_stream_profile(
                self.capture_width, self.capture_height, ob.OBFormat.MJPG, self.fps
            )
            stream_config = ob.Config()
            stream_config.disable_all_stream()
            stream_config.enable_stream(color_profile)
            self._pipeline.start(stream_config)
            self._started = True
            self._thread = Thread(target=self._read_loop, name=f"{self}_rgb", daemon=True)
            self._thread.start()
            if warmup:
                deadline = time.monotonic() + self.config.warmup_s
                self.async_read(timeout_ms=5000)
                while time.monotonic() < deadline:
                    self.async_read(timeout_ms=2000)
        except Exception as error:
            try:
                self._cleanup()
            except Exception:
                logger.exception("Failed to clean up %s after connection error", self)
            raise ConnectionError(
                f"{self}: cannot start RGB-only MJPG "
                f"{self.capture_width}x{self.capture_height}@{self.fps}: {error}"
            ) from error
        logger.info("%s connected: RGB-only MJPG, depth disabled.", self)

    def _decode_color(self, color: Any) -> NDArray[np.uint8]:
        image = cv2.imdecode(np.frombuffer(color.get_data(), dtype=np.uint8), cv2.IMREAD_COLOR)
        expected = (self.capture_height, self.capture_width, 3)
        if image is None or image.shape != expected:
            raise RuntimeError(f"{self}: invalid MJPEG color frame; expected shape {expected}.")
        if self.config.color_mode == ColorMode.RGB:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.rotation is not None:
            image = cv2.rotate(image, self.rotation)
        return image

    def _read_loop(self) -> None:
        try:
            while not self._stop.is_set():
                frames = self._pipeline.wait_for_frames(500)
                color = frames.get_color_frame() if frames is not None else None
                if color is None:
                    continue
                image = self._decode_color(color)
                with self._condition:
                    self._frame = image
                    self._timestamp = time.monotonic()
                    self._sequence += 1
                    self._condition.notify_all()
        except Exception as error:
            if not self._stop.is_set():
                with self._condition:
                    self._error = error
                    self._condition.notify_all()

    @check_if_not_connected
    def async_read(self, timeout_ms: float = 200) -> NDArray[np.uint8]:
        with self._condition:
            ready = self._condition.wait_for(
                lambda: self._sequence > self._consumed_sequence
                or self._error is not None
                or self._stop.is_set(),
                timeout=max(0.0, timeout_ms / 1000),
            )
            if self._stop.is_set():
                raise DeviceNotConnectedError(f"{self} disconnected.")
            if self._error is not None:
                raise RuntimeError(f"{self}: RGB capture failed: {self._error}") from self._error
            if not ready or self._frame is None:
                raise TimeoutError(f"{self}: no fresh RGB frame within {timeout_ms} ms.")
            self._consumed_sequence = self._sequence
            return self._frame.copy()

    @check_if_not_connected
    def read(self) -> NDArray[np.uint8]:
        with self._condition:
            self._consumed_sequence = self._sequence
        return self.async_read(timeout_ms=5000)

    @check_if_not_connected
    def read_latest(self, max_age_ms: int = 1000) -> NDArray[np.uint8]:
        with self._condition:
            if self._error is not None:
                raise RuntimeError(f"{self}: RGB capture failed: {self._error}") from self._error
            if self._frame is None:
                raise RuntimeError(f"{self}: no RGB frame captured yet.")
            age_ms = (time.monotonic() - self._timestamp) * 1000
            if age_ms > max_age_ms:
                raise TimeoutError(f"{self}: latest RGB frame is {age_ms:.1f} ms old.")
            return self._frame.copy()

    def _cleanup(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        # wait_for_frames has a bounded timeout; stop reading before stopping SDK.
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        try:
            if self._pipeline is not None and self._started:
                self._pipeline.stop()
        finally:
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=2.0)
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError(f"{self}: RGB capture thread did not stop.")
            self._started = False
            self._thread = None
            self._pipeline = None
            self._context = None
            with self._condition:
                self._frame = None
                self._sequence = self._consumed_sequence = 0

    @check_if_not_connected
    def disconnect(self) -> None:
        self._cleanup()
        logger.info("%s disconnected.", self)
