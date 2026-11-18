"""Camera-free tests for the VLAC intervention video replay entrypoint."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import draccus
import numpy as np

from scripts.vlac_intervention_replay import (
    CompositePlacementVerifier,
    PrecomputedContainmentVerifier,
    SAM2ReplayConfig,
    VLACInterventionReplayConfig,
    _collapse_repeated_sam2_modes,
    _find_videos,
    _iter_head_frames,
)
from scripts.sam2_containment_video_worker import (
    CONTAINMENT_CSV_FIELDS,
    _filled_basket_interior,
)


class VLACInterventionReplayTest(unittest.TestCase):
    def test_nested_vlac_cli_options_match_recording_names(self):
        cfg = draccus.parse(
            VLACInterventionReplayConfig,
            args=[
                "--video=/tmp/replay",
                "--task=Pick up all of the fruits and put them in the basket.",
                "--vlac.enable=true",
                "--vlac.sample_interval_s=1.0",
                "--vlac.reference_frames=6",
                "--vlac.placement.enable=true",
                "--vlac.placement.source_query=fruit",
                "--vlac.placement.target_query=basket",
                "--sam2.mode=containment",
                "--sam2.containment_threshold=0.65",
            ],
        )
        self.assertEqual(cfg.video, "/tmp/replay")
        self.assertTrue(cfg.vlac.enable)
        self.assertEqual(cfg.vlac.sample_interval_s, 1.0)
        self.assertEqual(cfg.vlac.reference_frames, 6)
        self.assertTrue(cfg.vlac.placement.enable)
        self.assertEqual(cfg.vlac.placement.source_query, "fruit")
        self.assertEqual(cfg.vlac.placement.target_query, "basket")
        self.assertEqual(cfg.sam2.mode, "containment")
        self.assertEqual(cfg.sam2.modes, ["containment"])
        self.assertEqual(cfg.sam2.containment_threshold, 0.65)

    def test_repeated_sam2_modes_enable_composite(self):
        args = _collapse_repeated_sam2_modes([
            "--video=/tmp/in.mp4",
            "--task=test",
            "--sam2.mode=center_distance",
            "--sam2.mode=containment",
        ])
        cfg = draccus.parse(VLACInterventionReplayConfig, args=args)
        self.assertEqual(cfg.sam2.mode, "composite")
        self.assertEqual(cfg.sam2.modes, ["center_distance", "containment"])

    def test_precomputed_containment_requires_stable_all_inside(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records.jsonl"
            rows = [
                {
                    "time_s": 0.0,
                    "basket_visible": True,
                    "all_inside_raw": False,
                    "objects": [{"valid": True, "inside": False}],
                },
                {
                    "time_s": 1.0,
                    "basket_visible": True,
                    "all_inside_raw": True,
                    "objects": [{"valid": True, "inside": True}],
                },
                {
                    "time_s": 2.0,
                    "basket_visible": True,
                    "all_inside_raw": True,
                    "objects": [{"valid": True, "inside": True}],
                },
            ]
            records.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            verifier = PrecomputedContainmentVerifier(
                records,
                SAM2ReplayConfig(
                    mode="containment",
                    confirm_s=1.0,
                    confirm_samples=2,
                    adjustment_grace_s=0.0,
                ),
                root / "summary.json",
            )
            verifier.trigger(10.0)
            self.assertEqual(verifier.update(None, 10.1), "verifying")
            self.assertEqual(verifier.update(None, 11.1), "verifying")
            self.assertEqual(verifier.update(None, 12.1), "success")

    def test_precomputed_containment_advances_before_trigger(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records.jsonl"
            rows = [
                {
                    "time_s": 0.0,
                    "basket_visible": True,
                    "all_inside_raw": False,
                    "objects": [{"valid": True, "inside": False}],
                },
                {
                    "time_s": 1.0,
                    "basket_visible": True,
                    "all_inside_raw": True,
                    "objects": [{"valid": True, "inside": True}],
                },
                {
                    "time_s": 2.0,
                    "basket_visible": True,
                    "all_inside_raw": True,
                    "objects": [{"valid": True, "inside": True}],
                },
            ]
            records.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            verifier = PrecomputedContainmentVerifier(
                records,
                SAM2ReplayConfig(
                    mode="containment",
                    confirm_s=1.0,
                    confirm_samples=1,
                    adjustment_grace_s=0.0,
                ),
                root / "summary.json",
            )
            self.assertEqual(verifier.update(None, 0.0), "preparing")
            verifier.trigger(1.0)
            self.assertEqual(verifier.update(None, 1.1), "verifying")
            self.assertEqual(verifier.update(None, 2.1), "success")

    def test_composite_requires_both_placement_checks_to_succeed(self):
        class Child:
            def __init__(self, states):
                self.states = iter(states)
                self.monitor = SimpleNamespace(state="preparing")
                self.log_path = "child.log"

            def reset(self, generation, preserve_target=False):
                self.monitor.state = "preparing"

            def trigger(self, now):
                self.monitor.state = "verifying"

            def poll_results(self, now):
                return None

            def update(self, frame, now):
                self.monitor.state = next(self.states)
                return self.monitor.state

            def close(self):
                return None

        center = Child(["success", "success", "fail"])
        containment = Child(["verifying", "success", "success"])
        composite = CompositePlacementVerifier(
            center_distance=center,
            containment=containment,
        )
        composite.trigger(0.0)
        self.assertEqual(composite.update(None, 1.0), "verifying")
        self.assertEqual(composite.update(None, 2.0), "success")
        self.assertEqual(composite.update(None, 3.0), "fail")

    def test_composite_refreshes_state_after_poll(self):
        class Child:
            def __init__(self, state):
                self.monitor = SimpleNamespace(state=state)
                self.poll_state = state
                self.log_path = "child.log"

            def reset(self, generation, preserve_target=False):
                self.monitor.state = "preparing"

            def trigger(self, now):
                return None

            def poll_results(self, now):
                self.monitor.state = self.poll_state

            def update(self, frame, now):
                return self.monitor.state

            def close(self):
                return None

        center = Child("success")
        containment = Child("success")
        composite = CompositePlacementVerifier(
            center_distance=center,
            containment=containment,
        )
        composite.poll_results(0.0)
        self.assertEqual(composite.monitor.state, "success")

        containment.poll_state = "fail"
        composite.poll_results(1.0)
        self.assertEqual(composite.monitor.state, "fail")

    def test_containment_csv_fields_cover_object_record(self):
        object_record = {
            "object_id": 1,
            "label": "apple",
            "mask_area": 120,
            "containment_ratio": 0.8,
            "centroid_x": 12.0,
            "centroid_y": 15.0,
            "inside": True,
            "valid": True,
        }
        fixed_fields = {
            "frame_index",
            "source_frame_index",
            "time_s",
            "basket_visible",
            "basket_interior_area",
            "all_inside_raw",
        }
        self.assertTrue(set(object_record).issubset(CONTAINMENT_CSV_FIELDS))
        self.assertTrue(fixed_fields.issubset(CONTAINMENT_CSV_FIELDS))

    def test_basket_ring_mask_is_filled_before_containment(self):
        basket = np.zeros((100, 120), dtype=np.uint8)
        cv2.rectangle(basket, (10, 10), (110, 90), 1, thickness=5)
        basket = basket.astype(bool)
        self.assertFalse(bool(basket[50, 60]))

        interior = _filled_basket_interior(basket, min_mask_area=20)

        self.assertTrue(bool(interior[50, 60]))
        self.assertGreater(int(interior.sum()), int(basket.sum()))

    def test_directory_discovery_and_bgr_to_rgb_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video_path = root / "nested" / "episode_000000.mp4"
            video_path.parent.mkdir()
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30.0,
                (8, 6),
            )
            self.assertTrue(writer.isOpened())
            writer.write(np.array([[[0, 0, 255]] * 8] * 6, dtype=np.uint8))
            writer.release()

            self.assertEqual(_find_videos(root), [video_path])
            frames = list(_iter_head_frames(video_path, realtime_speed=100.0))
            self.assertTrue(frames)
            _, rgb = frames[0]
            self.assertEqual(rgb.shape, (6, 8, 3))
            self.assertGreater(int(rgb[0, 0, 0]), 200)


if __name__ == "__main__":
    unittest.main()
