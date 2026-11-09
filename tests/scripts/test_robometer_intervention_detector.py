"""Unit tests for Robometer progress monitoring and sequential stage control."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from lerobot.scripts.robometer_intervention_detector import (
    RobometerInterventionConfig,
    RobometerInterventionDetector,
    _build_multipart,
)
from lerobot.scripts.robometer_progress_monitor import (
    RobometerDecision,
    RobometerProgressMonitor,
)


class RobometerProgressMonitorTest(unittest.TestCase):
    def setUp(self):
        self.config = RobometerInterventionConfig(
            enable=True,
            startup_grace_s=2,
            progress_smoothing_samples=3,
            progress_trend_s=1,
            stall_window_s=5,
            stall_confirm_s=1,
            stall_confirm_samples=2,
            stall_min_samples=3,
            regression_confirm_s=1,
        )
        self.monitor = RobometerProgressMonitor(self.config)

    def test_stall_requires_window_and_confirmation(self):
        decisions = [
            self.monitor.update(timestamp=float(t), progress=0.2, success=0.1)
            for t in range(6)
        ]
        self.assertFalse(any(decision.reasons for decision in decisions[:5]))
        self.assertIn("stalled", [kind for kind, _ in decisions[-1].reasons])

    def test_progress_recovery_cancels_stall(self):
        for t in range(5):
            self.monitor.update(timestamp=float(t), progress=0.2, success=0.1)
        self.monitor.update(timestamp=5.0, progress=0.4, success=0.1)
        self.monitor.update(timestamp=6.0, progress=0.4, success=0.1)
        decision = self.monitor.update(timestamp=7.0, progress=0.4, success=0.1)
        self.assertNotIn("stalled", [kind for kind, _ in decision.reasons])

    def test_regression_is_reported(self):
        for t in range(4):
            self.monitor.update(timestamp=float(t), progress=0.7, success=0.2)
        self.monitor.update(timestamp=4.0, progress=0.3, success=0.2)
        self.monitor.update(timestamp=5.0, progress=0.2, success=0.2)
        decision = self.monitor.update(timestamp=6.0, progress=0.2, success=0.2)
        self.assertIn("regressed", [kind for kind, _ in decision.reasons])
        self.assertFalse(decision.completion_confirmed)

    def test_success_completion_requires_confirmation(self):
        first = self.monitor.update(timestamp=0.0, progress=0.8, success=0.9)
        second = self.monitor.update(timestamp=1.0, progress=0.8, success=0.9)
        self.assertFalse(first.completion_confirmed)
        self.assertTrue(second.completion_confirmed)


class RobometerDetectorStateMachineTest(unittest.TestCase):
    def make_detector(self, stages):
        return RobometerInterventionDetector(
            RobometerInterventionConfig(enable=True, stages=stages),
            task="fallback task",
        )

    def complete_active_stage(self, detector, now):
        detector._handle_active_decision(
            decision=RobometerDecision(
                progress=0.8,
                success=0.9,
                state="completion_confirmed",
                completion_confirmed=True,
            ),
            result={"timestamp": now, "inference_s": 0.1},
            now=now,
        )

    def test_single_stage_completes_episode(self):
        detector = self.make_detector([])
        detector.begin_episode()
        detector._active = True
        detector._stage_started_at = 0.0
        self.complete_active_stage(detector, 3.0)
        self.assertTrue(detector._task_completed)
        self.assertEqual(detector._stage_status, ["completed"])
        with patch.object(detector, "_emit_event") as emit:
            self.complete_active_stage(detector, 4.0)
        emit.assert_not_called()

    def test_multi_stage_cannot_skip_stage_one(self):
        detector = self.make_detector(["stage one", "stage two"])
        detector.begin_episode()
        detector._active = True
        detector._stage_started_at = 0.0
        self.assertEqual(detector._active_stage, 0)
        self.complete_active_stage(detector, 3.0)
        self.assertEqual(detector._active_stage, 1)
        self.assertEqual(detector._stage_status, ["completed", "pending"])
        self.complete_active_stage(detector, 5.0)
        self.assertTrue(detector._task_completed)
        self.assertEqual(detector._stage_status, ["completed", "completed"])

    def test_unfinished_episode_marks_active_stage_failed(self):
        detector = self.make_detector(["stage one", "stage two"])
        detector.begin_episode()
        with patch(
            "lerobot.scripts.robometer_intervention_detector.LOGGER.info"
        ):
            detector.end_episode()
        self.assertEqual(detector._stage_status, ["failed", "not_reached"])

    def test_skip_probe_only_warns(self):
        detector = self.make_detector(["stage one", "stage two"])
        detector.begin_episode()
        with patch.object(detector, "_alert") as alert:
            detector._poll_skip_probe({"timestamp": 0.0, "success": 0.9})
            detector._poll_skip_probe({"timestamp": 2.0, "success": 0.9})
        alert.assert_called_once()
        self.assertEqual(detector._active_stage, 0)
        self.assertFalse(detector._task_completed)

    def test_only_head_camera_is_accepted(self):
        with self.assertRaises(ValueError):
            RobometerInterventionConfig(camera_key="wrist")

    def test_multipart_contains_task_and_eight_frames(self):
        frames = np.zeros((8, 32, 32, 3), dtype=np.uint8)
        files, data = _build_multipart(
            {
                "frames": frames,
                "instruction": "put the cup on the saucer",
                "episode_id": 1,
                "stage_index": 0,
                "timestamp": 1.0,
            }
        )
        sample = json.loads(data["sample_0"])
        self.assertEqual(sample["trajectory"]["task"], "put the cup on the saucer")
        self.assertEqual(sample["trajectory"]["frames_shape"], [8, 32, 32, 3])
        self.assertEqual(len(files), 1)


if __name__ == "__main__":
    unittest.main()
