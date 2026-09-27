"""Check RGB streams without connecting or moving the robot.

Example:
    python -m lerobot.cameras.orbbec --serial-numbers SERIAL1 SERIAL2
"""

import argparse
import time
from contextlib import ExitStack
from pathlib import Path

import cv2

from .camera_orbbec import OrbbecCamera
from .configuration_orbbec import OrbbecCameraConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial-numbers", nargs="+", required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/orbbec_rgb_check"))
    args = parser.parse_args()
    if args.frames <= 0:
        parser.error("--frames must be positive")
    if len(set(args.serial_numbers)) != len(args.serial_numbers):
        parser.error("--serial-numbers must contain distinct devices")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        cameras = [
            stack.enter_context(
                OrbbecCamera(
                    OrbbecCameraConfig(
                        serial_number=serial, width=args.width, height=args.height, fps=args.fps
                    )
                )
            )
            for serial in args.serial_numbers
        ]
        start = time.monotonic()
        images = {}
        for _ in range(args.frames):
            for camera in cameras:
                images[camera.serial_number] = camera.async_read(timeout_ms=2000)
        elapsed = time.monotonic() - start
        print(f"All {len(cameras)} cameras read {args.frames} RGB frames each in {elapsed:.2f}s.")
        print(f"Measured loop rate: {args.frames / elapsed:.2f} FPS; depth disabled.")
        for i, camera in enumerate(cameras):
            image = images[camera.serial_number]
            path = args.output_dir / f"camera_{i}_rgb.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Failed to save {path}")
            print(f"{camera.serial_number}: {image.shape}, {image.dtype}, RGB -> {path}")


if __name__ == "__main__":
    main()
