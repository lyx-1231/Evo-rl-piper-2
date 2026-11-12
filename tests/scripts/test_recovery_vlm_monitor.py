"""Recovery request/diagnosis contracts; runnable without a model or robot.

PYTHONPATH=src python tests/scripts/test_recovery_vlm_monitor.py
"""

import base64
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from lerobot.scripts.recovery_vlm_monitor import (
    RECOVERY_LANGUAGES,
    REASON_TO_LANGUAGE,
    RecoveryVLMConfig,
    RecoveryVLMMonitor,
    parse_vlm_json,
)

spec = importlib.util.spec_from_file_location(
    "recovery_service", Path(__file__).resolve().parents[2] / "scripts/recovery_vlm_qwen_service.py"
)
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)


class RecoveryVLMTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.monitor = RecoveryVLMMonitor(
            RecoveryVLMConfig(enable=True),
            task="Put the kettle in the center of the green plate.",
            output_path=Path(self.directory.name) / "events.jsonl",
        )
        with patch("lerobot.scripts.recovery_vlm_monitor.time.monotonic", return_value=100):
            self.monitor.begin_episode(3)
        self.frame = np.zeros((8, 10, 3), dtype=np.uint8)
        self.trigger = [{"source": "vlac", "kind": "value_stalled", "reason": "长期无进展"}]

    def update(self, timestamp, trigger=False):
        self.monitor.update({"head": self.frame}, self.trigger if trigger else None, now=timestamp)

    def events(self):
        return [json.loads(line) for line in self.monitor.output_path.read_text().splitlines()]

    def test_history_spans_stall_window_and_freezes_camera_buffers(self):
        for index in range(11):
            self.frame.fill(index)
            self.update(100 + index, trigger=index == 10)
        self.frame.fill(255)
        job = self.monitor._jobs.get_nowait()
        self.assertEqual([item["elapsed_s"] for item in job["frames"]], list(range(2, 11)))
        self.assertEqual([int(item["frame"][0, 0, 0]) for item in job["frames"]], list(range(2, 11)))
        self.assertEqual(self.events()[0]["event"], "intervention_detected")

    def test_trigger_includes_current_frame_between_sample_times(self):
        self.update(100)
        self.update(101)
        self.frame.fill(77)
        self.update(101.25, trigger=True)
        job = self.monitor._jobs.get_nowait()
        self.assertEqual([item["elapsed_s"] for item in job["frames"]], [0, 1, 1.25])
        self.assertEqual(int(job["frames"][-1]["frame"][0, 0, 0]), 77)
        self.update(101.5)
        self.assertTrue(self.monitor._jobs.empty(), "sampling alone must not call Qwen")

    def test_new_episode_does_not_reuse_old_frames(self):
        self.update(100)
        with patch("lerobot.scripts.recovery_vlm_monitor.time.monotonic", return_value=200):
            self.monitor.end_episode()
            self.monitor.begin_episode(4)
        self.update(200, trigger=True)
        job = self.monitor._jobs.get_nowait()
        self.assertEqual(len(job["frames"]), 1, "do not fabricate history at episode startup")
        self.assertEqual(job["episode_index"], 4)
        self.assertEqual(job["frames"][0]["elapsed_s"], 0)

    def test_pending_snapshot_survives_reset_and_future_sampling(self):
        self.update(100)
        self.frame.fill(50)
        self.update(101, trigger=True)
        self.monitor.end_episode()
        self.frame.fill(255)
        job = self.monitor._jobs.get_nowait()
        self.assertEqual([int(item["frame"][0, 0, 0]) for item in job["frames"]], [0, 50])

    def test_missing_head_preserves_trigger_and_records_skipped_inference(self):
        self.monitor.update({}, self.trigger, now=101)
        self.assertEqual([event["event"] for event in self.events()], ["intervention_detected", "inference_skipped"])
        self.assertTrue(self.monitor._jobs.empty())

    def test_http_payload_service_prompt_and_prediction_log(self):
        for timestamp in (100, 101, 102):
            self.update(timestamp, trigger=timestamp == 102)
        response = {
            "failure_detected": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "REGRASP_KETTLE_FROM_ABOVE",
            "confidence": 0.8,
            "evidence": "t=1至2秒夹爪上升，水壶仍在桌面原处",
        }
        captured = []

        def urlopen(request, timeout):
            payload = json.loads(request.data)
            content = service._build_content(service._validate_request(payload))
            captured.append(content)
            self.assertNotIn("images", payload)
            self.assertEqual([item["elapsed_s"] for item in payload["frames"]], [0, 1, 2])
            for item in payload["frames"]:
                image = Image.open(io.BytesIO(base64.b64decode(item["image"])))
                self.assertEqual(image.size, (10, 8))
            return io.BytesIO(json.dumps(response).encode())

        self.monitor._stop.set()
        with patch("urllib.request.urlopen", side_effect=urlopen):
            self.monitor._run_worker()
        self.assertEqual(sum(item["type"] == "image" for item in captured[0]), 3)
        prediction = self.events()[-1]
        self.assertEqual(prediction["event"], "prediction")
        self.assertEqual(prediction["frame_count"], 3)
        self.assertEqual(prediction["frame_elapsed_s"], [0, 1, 2])
        self.assertEqual(prediction["clip_duration_s"], 2)
        self.assertEqual(prediction["recovery_language"], RECOVERY_LANGUAGES["REGRASP_KETTLE_FROM_ABOVE"])

    def test_request_rejects_unordered_timestamps_and_legacy_pairs(self):
        for times in ([1, 0], [0, 0], [-1, 0], [0, float("nan")], [True]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                service._validate_request({
                    "task": "kettle", "frames": [{"elapsed_s": t, "image": ""} for t in times],
                })
        with self.assertRaisesRegex(ValueError, "restart the rollout client"):
            service._validate_request({"task": "kettle", "images": {"previous": "", "current": ""}})

    def test_config_rejects_unbounded_or_invalid_history(self):
        for options in ({"max_frames": 2}, {"max_frames": 17}, {"history_duration_s": float("inf")},
                        {"history_duration_s": 0.5}, {"sample_interval_s": 0}, {"camera_keys": ["head", "wrist"]}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                RecoveryVLMConfig(**options)

    def test_fixed_mapping_is_identical_and_rejects_mismatched_language(self):
        self.assertEqual(RECOVERY_LANGUAGES, service.RECOVERY_LANGUAGES)
        self.assertEqual(REASON_TO_LANGUAGE, service.REASON_TO_LANGUAGE)
        for reason, language in REASON_TO_LANGUAGE.items():
            response = {
                "failure_detected": True, "failure_reason_id": reason,
                "recovery_language_id": language, "confidence": 0.8, "evidence": "可见证据",
            }
            raw = json.dumps(response)
            self.assertEqual(parse_vlm_json(raw)["recovery_language"], RECOVERY_LANGUAGES[language])
            service._parse_and_validate(raw)
            response["recovery_language_id"] = None
            for parser in (parse_vlm_json, service._parse_and_validate):
                with self.assertRaises(ValueError):
                    parser(json.dumps(response))


if __name__ == "__main__":
    unittest.main()
