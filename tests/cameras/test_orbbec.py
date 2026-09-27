"""RGB-only Orbbec regression tests without physical hardware or the SDK."""

import queue
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import draccus
import numpy as np

from lerobot.cameras import CameraConfig, OrbbecCameraConfig, make_cameras_from_configs
from lerobot.cameras.orbbec import OrbbecCamera
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError


def encoded_frame():
    # Unequal color channels detect grayscale output and RGB/BGR swaps.
    bgr = np.full((8, 12, 3), (10, 40, 230), dtype=np.uint8)
    success, data = cv2.imencode(".jpg", bgr)
    assert success
    return SimpleNamespace(get_data=lambda: data.tobytes())


class OrbbecCameraTests(unittest.TestCase):
    def config(self, **kwargs):
        return OrbbecCameraConfig(serial_number="test-serial", width=12, height=8, warmup_s=0, **kwargs)

    def fake_sdk(self):
        sdk = Mock()
        pipeline = sdk.Pipeline.return_value
        frames = queue.Queue()

        def wait_for_frames(timeout_ms):
            try:
                return frames.get(timeout=min(timeout_ms / 1000, 0.05))
            except queue.Empty:
                return None

        pipeline.wait_for_frames.side_effect = wait_for_frames
        return sdk, pipeline, frames

    def test_config_parses_and_factory_constructs(self):
        cfg = draccus.decode(CameraConfig, {"type": "orbbec", "serial_number": "test-serial"})
        self.assertIsInstance(cfg, OrbbecCameraConfig)
        self.assertIsInstance(make_cameras_from_configs({"head": cfg})["head"], OrbbecCamera)
        self.assertEqual((cfg.width, cfg.height, cfg.fps), (640, 480, 30))

    def test_invalid_config(self):
        for kwargs in ({"fps": 0}, {"height": None}, {"width": True}, {"warmup_s": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                OrbbecCameraConfig(serial_number="test", **kwargs)
        with self.assertRaises(ValueError):
            OrbbecCameraConfig(serial_number="")

    def test_mjpeg_decodes_to_rgb(self):
        camera = OrbbecCamera(self.config())
        image = camera._decode_color(encoded_frame())
        self.assertEqual(image.shape, (8, 12, 3))
        self.assertEqual(image.dtype, np.uint8)
        np.testing.assert_allclose(image.mean(axis=(0, 1)), [230, 40, 10], atol=3)

    def test_bgr_output_and_rotation(self):
        camera = OrbbecCamera(
            OrbbecCameraConfig(serial_number="test", width=8, height=12, rotation=90, color_mode="bgr")
        )
        image = camera._decode_color(encoded_frame())
        self.assertEqual(image.shape, (12, 8, 3))
        np.testing.assert_allclose(image.mean(axis=(0, 1)), [10, 40, 230], atol=3)

    def test_invalid_mjpeg_is_rejected(self):
        camera = OrbbecCamera(self.config())
        with self.assertRaises(RuntimeError):
            camera._decode_color(SimpleNamespace(get_data=lambda: b"invalid jpeg"))

    def test_rgb_only_stream_and_fresh_frames(self):
        sdk, pipeline, frames = self.fake_sdk()
        camera = OrbbecCamera(self.config())
        with patch("lerobot.cameras.orbbec.camera_orbbec._load_sdk", return_value=sdk):
            camera.connect(warmup=False)
            self.addCleanup(lambda: camera.disconnect() if camera.is_connected else None)
            with self.assertRaises(DeviceAlreadyConnectedError):
                camera.connect()

            # The only requested sensor is COLOR; all SDK defaults must be disabled.
            pipeline.get_stream_profile_list.assert_called_once_with(sdk.OBSensorType.COLOR_SENSOR)
            profiles = pipeline.get_stream_profile_list.return_value
            profiles.get_video_stream_profile.assert_called_once_with(12, 8, sdk.OBFormat.MJPG, 30)
            config = sdk.Config.return_value
            self.assertEqual(
                [call[0] for call in config.method_calls], ["disable_all_stream", "enable_stream"]
            )
            config.enable_stream.assert_called_once_with(profiles.get_video_stream_profile.return_value)
            pipeline.start.assert_called_once_with(config)

            frames.put(SimpleNamespace(get_color_frame=encoded_frame))
            image = camera.async_read(timeout_ms=500)
            np.testing.assert_allclose(image.mean(axis=(0, 1)), [230, 40, 10], atol=3)
            image[:] = 0
            self.assertGreater(camera.read_latest().mean(), 0)
            with self.assertRaises(TimeoutError):
                camera.async_read(timeout_ms=0)
            with camera._condition:
                camera._timestamp = time.monotonic() - 2
            with self.assertRaises(TimeoutError):
                camera.read_latest(max_age_ms=100)

            camera.disconnect()
            pipeline.stop.assert_called_once()
            self.assertFalse(camera.is_connected)
            self.assertIsNone(camera._context)
            with self.assertRaises(DeviceNotConnectedError):
                camera.async_read()

            # A reconnect must not return a previous session's image.
            camera.connect(warmup=False)
            with self.assertRaises(TimeoutError):
                camera.async_read(timeout_ms=0)
            frames.put(SimpleNamespace(get_color_frame=encoded_frame))
            self.assertEqual(camera.async_read(timeout_ms=500).shape, (8, 12, 3))
            camera.disconnect()

    def test_start_failure_releases_context(self):
        sdk, pipeline, _ = self.fake_sdk()
        pipeline.start.side_effect = RuntimeError("device busy")
        camera = OrbbecCamera(self.config())
        with patch("lerobot.cameras.orbbec.camera_orbbec._load_sdk", return_value=sdk):
            with self.assertRaisesRegex(ConnectionError, "device busy"):
                camera.connect()
        self.assertFalse(camera.is_connected)
        self.assertIsNone(camera._pipeline)
        self.assertIsNone(camera._context)

    def test_background_failure_reaches_reader(self):
        sdk, pipeline, _ = self.fake_sdk()
        pipeline.wait_for_frames.side_effect = RuntimeError("USB disconnected")
        camera = OrbbecCamera(self.config())
        with patch("lerobot.cameras.orbbec.camera_orbbec._load_sdk", return_value=sdk):
            camera.connect(warmup=False)
            try:
                with self.assertRaisesRegex(RuntimeError, "USB disconnected"):
                    camera.async_read(timeout_ms=500)
            finally:
                camera.disconnect()

    def test_warmup_failure_stops_pipeline(self):
        sdk, pipeline, _ = self.fake_sdk()
        pipeline.wait_for_frames.side_effect = RuntimeError("USB disconnected")
        camera = OrbbecCamera(self.config())
        with patch("lerobot.cameras.orbbec.camera_orbbec._load_sdk", return_value=sdk):
            with self.assertRaisesRegex(ConnectionError, "USB disconnected"):
                camera.connect()
        pipeline.stop.assert_called_once()
        self.assertFalse(camera.is_connected)


if __name__ == "__main__":
    unittest.main()
