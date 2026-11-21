"""Recovery request/diagnosis contracts; runnable without a model or robot.

PYTHONPATH=src python tests/scripts/test_recovery_vlm_monitor.py
"""

import base64
import contextlib
import importlib.util
import io
import json
import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from lerobot.scripts.recovery_vlm_monitor import (
    RECOVERY_EXPECTATIONS,
    RECOVERY_LANGUAGES,
    REASON_TO_LANGUAGE,
    RecoveryVLMConfig,
    RecoveryVLMMonitor,
    parse_vlm_json,
    recovery_expectation,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import qwen_single_image_benchmark as benchmark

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

    def test_only_trigger_snapshot_is_sent_and_camera_buffer_is_frozen(self):
        for index in range(11):
            self.frame.fill(index)
            self.update(100 + index, trigger=index == 10)
        self.frame.fill(255)
        job = self.monitor._jobs.get_nowait()
        self.assertEqual([item["elapsed_s"] for item in job["frames"]], [10])
        self.assertEqual([int(item["frame"][0, 0, 0]) for item in job["frames"]], [10])
        self.assertEqual(self.events()[0]["event"], "intervention_detected")

    def test_trigger_returns_request_id_and_result_poll_is_request_scoped(self):
        request_id = self.monitor.update({"head": self.frame}, self.trigger, now=101)
        self.assertIsInstance(request_id, int)
        self.monitor._results[request_id] = {
            "ok": True,
            "request_id": request_id,
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
        }
        self.assertIsNone(self.monitor.poll_result(request_id + 1))
        result = self.monitor.poll_result(request_id)
        self.assertEqual(result["request_id"], request_id)
        self.assertIsNone(self.monitor.poll_result(request_id))

    def test_trigger_includes_current_frame_between_sample_times(self):
        self.update(100)
        self.update(101)
        self.frame.fill(77)
        self.update(101.25, trigger=True)
        job = self.monitor._jobs.get_nowait()
        self.assertEqual([item["elapsed_s"] for item in job["frames"]], [1.25])
        self.assertEqual(int(job["frames"][-1]["frame"][0, 0, 0]), 77)
        self.update(101.5)
        self.assertTrue(self.monitor._jobs.empty(), "sampling alone must not call Qwen")

    def test_replan_trigger_requires_a_different_recovery_language_in_prompt(self):
        trigger = [{
            "source": "vlac",
            "kind": "stalled",
            "reason": "recovery made no progress",
            "previous_recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
        }]
        self.assertEqual(self.monitor._detector_prompt_trigger(trigger), "vlac_stalled")
        context = self.monitor._detector_prompt_context(trigger)
        self.assertIn("GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE", context)
        self.assertNotIn("必须选择其他 language", context)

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
        self.assertEqual([int(item["frame"][0, 0, 0]) for item in job["frames"]], [50])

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
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "confidence": 0.8,
            "evidence": "水壶直立，仍在盘子外的桌面上。",
            "objects": [{"name": "水壶", "location": "桌面左侧", "state": "直立"}],
            "spatial_relations": ["水壶在绿色盘子外"],
        }
        captured = []

        def urlopen(request, timeout):
            payload = json.loads(request.data)
            content = service._build_content(service._validate_request(payload))
            captured.append(content)
            self.assertNotIn("images", payload)
            self.assertEqual([item["elapsed_s"] for item in payload["frames"]], [2])
            for item in payload["frames"]:
                image = Image.open(io.BytesIO(base64.b64decode(item["image"])))
                self.assertEqual(image.size, (10, 8))
            return io.BytesIO(json.dumps(response).encode())

        self.monitor._stop.set()
        with patch("urllib.request.urlopen", side_effect=urlopen), self.assertLogs(
            "lerobot.scripts.recovery_vlm_monitor", level="INFO"
        ) as logs:
            self.monitor._run_worker()
        self.assertEqual(sum(item["type"] == "image" for item in captured[0]), 1)
        self.assertEqual(captured[0][0]["text"], benchmark.build_prompt(self.monitor.task, "vlac_stalled", ""))
        self.assertIn("recovery_id=GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE", "\n".join(logs.output))
        self.assertIn("evidence=水壶直立，仍在盘子外的桌面上。", "\n".join(logs.output))
        prediction = self.events()[-1]
        self.assertEqual(prediction["event"], "prediction")
        self.assertEqual(prediction["objects"], response["objects"])
        self.assertEqual(prediction["spatial_relations"], response["spatial_relations"])
        self.assertEqual(prediction["frame_count"], 1)
        self.assertEqual(prediction["frame_elapsed_s"], [2])
        self.assertEqual(prediction["clip_duration_s"], 0)
        self.assertEqual(prediction["recovery_language"], RECOVERY_LANGUAGES["GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE"])

    def test_deepseek_payload_uses_shared_prompt_and_fixed_settings(self):
        config = RecoveryVLMConfig(
            enable=True,
            provider="deepseek",
            api_key="test-key",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            thinking="disabled",
            max_new_tokens=512,
        )
        monitor = RecoveryVLMMonitor(
            config,
            task=self.monitor.task,
            output_path=Path(self.directory.name) / "deepseek-events.jsonl",
        )
        monitor.begin_episode(7)
        monitor.update({"head": self.frame}, self.trigger, now=101)
        response = {
            "id": "chatcmpl-test",
            "model": "deepseek-flash",
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps({
                        "failure_detected": True,
                        "failure_reason_id": "KETTLE_GRASP_FAILED",
                        "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
                        "confidence": 0.8,
                        "evidence": "水壶仍由桌面支撑，未放在绿色盘子上。",
                        "objects": [{"name": "水壶", "location": "桌面左侧", "state": "直立"}],
                        "spatial_relations": ["水壶在绿色盘子外"],
                    }, ensure_ascii=False),
                },
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
        }
        captured = {}

        def urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["headers"] = dict(request.header_items())
            captured["timeout"] = timeout
            captured["payload"] = json.loads(request.data)
            return io.BytesIO(json.dumps(response, ensure_ascii=False).encode())

        monitor._stop.set()
        with patch("urllib.request.urlopen", side_effect=urlopen), self.assertLogs(
            "lerobot.scripts.recovery_vlm_monitor", level="INFO"
        ):
            monitor._run_worker()

        self.assertEqual(captured["url"], "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer test-key")
        payload = captured["payload"]
        self.assertEqual(payload["model"], "deepseek-flash")
        self.assertEqual(payload["max_tokens"], 512)
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["temperature"], 0)
        self.assertFalse(payload["stream"])
        content = payload["messages"][0]["content"]
        self.assertEqual(content[0]["text"], benchmark.build_prompt(self.monitor.task, "vlac_stalled", ""))
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        prediction = json.loads(monitor.output_path.read_text().splitlines()[-1])
        self.assertEqual(prediction["provider"], "deepseek")
        self.assertEqual(prediction["api_model"], "deepseek-flash")
        self.assertEqual(prediction["recovery_language"], RECOVERY_LANGUAGES["GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE"])

    def test_request_rejects_unordered_timestamps_and_legacy_pairs(self):
        for times in ([1, 0], [0, 0], [-1, 0], [0, float("nan")], [True]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                service._validate_request({
                    "task": "kettle", "frames": [{"elapsed_s": t, "image": ""} for t in times],
                })
        with self.assertRaisesRegex(ValueError, "restart the rollout client"):
            service._validate_request({"task": "kettle", "images": {"previous": "", "current": ""}})

    def test_all_detector_sources_trigger_one_current_head_image(self):
        for source, kind in (("vlac", "value_stalled"), ("placement", "placement_misaligned"),
                             ("placement", "placement_tracking_lost")):
            with self.subTest(source=source, kind=kind):
                self.monitor.update({"head": self.frame}, [{"source": source, "kind": kind}], now=101)
                job = self.monitor._jobs.get_nowait()
                self.assertEqual(len(job["frames"]), 1)
                self.assertEqual(job["trigger_events"][0]["kind"], kind)
                event = self.events()[0]
                self.assertTrue(event["head_frame_captured"])
                self.assertTrue(event["inference_queued"])

    def test_sam2_placement_misalignment_overrides_vlm_reason_and_language(self):
        job = {
            "trigger_events": [{
                "source": "sam2",
                "kind": "placement_misaligned",
                "reason": "kettle is not centered on the green plate.",
            }],
        }
        model_result = {
            "failure_detected": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "recovery_language": RECOVERY_LANGUAGES["GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE"],
            "confidence": 0.8,
            "evidence": "模型误判水壶仍在桌面上。",
        }

        result = self.monitor._apply_detector_constraints(job, model_result)

        self.assertTrue(result["failure_detected"])
        self.assertEqual(result["failure_reason_id"], "KETTLE_PLACEMENT_MISALIGNED")
        self.assertEqual(result["recovery_language_id"], "REGRASP_KETTLE_AND_CENTER_ON_PLATE")
        self.assertEqual(
            result["recovery_language"],
            RECOVERY_LANGUAGES["REGRASP_KETTLE_AND_CENTER_ON_PLATE"],
        )
        self.assertEqual(result["detector_override"], "sam2_placement_misaligned")
        self.assertEqual(result["vlm_failure_reason_id"], "KETTLE_GRASP_FAILED")
        self.assertEqual(result["vlm_recovery_language_id"], "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE")
        self.assertIn("SAM2", result["evidence"])

    def test_sam2_prompt_context_is_used_by_qwen_service(self):
        request = service._validate_request({
            "task": self.monitor.task,
            "trigger_events": [{
                "source": "sam2",
                "kind": "placement_misaligned",
                "reason": "kettle is not centered on the green plate.",
            }],
            "frames": [{"elapsed_s": 1, "image": self.monitor._encode_image(self.frame)}],
        })
        content = service._build_content(request)
        self.assertEqual(
            content[0]["text"],
            benchmark.build_prompt(self.monitor.task, "sam2_placement_misaligned", ""),
        )

    def test_pending_triggers_coalesce_with_latest_frozen_snapshot(self):
        self.update(101, trigger=True)
        self.frame.fill(99)
        self.update(102, trigger=True)
        job = self.monitor._jobs.get_nowait()
        self.assertEqual(len(job["trigger_events"]), 2)
        self.assertEqual(len(job["frames"]), 1)
        self.assertEqual(job["frames"][0]["elapsed_s"], 2)
        self.assertEqual(int(job["frames"][0]["frame"][0, 0, 0]), 99)
        self.assertEqual(len(self.events()), 2)

    def test_legacy_cli_history_options_cannot_enable_history(self):
        config = RecoveryVLMConfig(max_frames=9, history_duration_s=8, sample_interval_s=1)
        self.assertEqual(config.max_new_tokens, 512)
        self.monitor.config = config
        self.update(100)
        self.update(101, trigger=True)
        self.assertEqual(len(self.monitor._jobs.get_nowait()["frames"]), 1)

    def test_service_runtime_returns_scene_details_and_fixed_language(self):
        runtime = service.QwenRuntime(Path("/unused"), "cpu")
        response = {
            "objects": [{"name": "水壶", "location": "盘子旁", "state": "直立"}],
            "spatial_relations": ["水壶仍在盘外桌面"], "failure_detected": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "confidence": 0.9, "evidence": "水壶由桌面支撑，未放上盘子。",
        }
        class Inputs(dict):
            input_ids = [[1, 2]]

            def to(self, device):
                return self

        runtime.processor = Mock()
        runtime.processor.apply_chat_template.return_value = Inputs()
        runtime.processor.batch_decode.return_value = [json.dumps(response)]
        runtime.model = Mock(device="cpu")
        runtime.model.generate.return_value = [[1, 2, 3]]
        fake_torch = Mock()
        fake_torch.inference_mode = contextlib.nullcontext
        with patch.dict(sys.modules, {"torch": fake_torch}):
            result = runtime.predict({
                "task": self.monitor.task,
                "frames": [{"elapsed_s": 1, "image": self.monitor._encode_image(self.frame)}],
            })
        self.assertEqual(result["objects"], response["objects"])
        self.assertEqual(result["recovery_language"], RECOVERY_LANGUAGES["GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE"])
        runtime.model.generate.assert_called_once_with(do_sample=False, max_new_tokens=512)

    def test_service_resizes_large_image_and_uses_identical_benchmark_prompt(self):
        frame = np.zeros((900, 1200, 3), dtype=np.uint8)
        request = service._validate_request({
            "task": self.monitor.task, "trigger_events": self.trigger,
            "frames": [{"elapsed_s": 1, "image": self.monitor._encode_image(frame)}],
        })
        content = service._build_content(request)
        self.assertEqual(len(content), 2)
        self.assertEqual(content[0]["text"], benchmark.build_prompt(self.monitor.task, "vlac_stalled", ""))
        self.assertEqual(content[1]["image"].size, (640, 480))

    def test_request_rejects_multiple_frames(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            service._validate_request({"task": "kettle", "frames": [
                {"elapsed_s": 0, "image": ""}, {"elapsed_s": 1, "image": ""},
            ]})

    def test_config_rejects_unbounded_or_invalid_history(self):
        for options in ({"max_frames": 0}, {"max_frames": 17}, {"history_duration_s": float("inf")},
                        {"history_duration_s": -1}, {"sample_interval_s": 0}, {"camera_keys": ["head", "wrist"]}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                RecoveryVLMConfig(**options)

    def test_config_validates_provider_specific_options(self):
        for options in ({"provider": "other"}, {"provider": "deepseek"},
                        {"provider": "deepseek", "api_key": "key", "thinking": "maybe"},
                        {"provider": "deepseek", "api_key": "key", "base_url": "not-a-url"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                RecoveryVLMConfig(**options)
        self.assertEqual(RecoveryVLMConfig(provider="deepseek", api_key="key").model, "deepseek-flash")

    def test_fixed_mapping_is_identical_and_rejects_mismatched_language(self):
        self.assertEqual(RECOVERY_LANGUAGES, service.RECOVERY_LANGUAGES)
        self.assertEqual(REASON_TO_LANGUAGE, service.REASON_TO_LANGUAGE)
        for reason, language in REASON_TO_LANGUAGE.items():
            response = {
                "objects": [{"name": "水壶", "location": "盘子旁", "state": "直立"}],
                "spatial_relations": ["水壶仍在绿色盘子外的桌面上"],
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

    def test_parser_requires_single_image_scene_observations(self):
        response = {
            "failure_detected": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "confidence": 0.8,
            "evidence": "水壶仍由桌面支撑，未放在绿色盘子上。",
        }
        with self.assertRaisesRegex(ValueError, "objects"):
            parse_vlm_json(json.dumps(response))

        response["objects"] = [{"name": "水壶", "location": "盘子旁", "state": "直立"}]
        with self.assertRaisesRegex(ValueError, "spatial_relations"):
            parse_vlm_json(json.dumps(response))

    def test_intervention_expectation_mode_uses_separate_contract(self):
        request = service._validate_request({
            "task": self.monitor.task,
            "trigger_events": self.trigger,
            "prompt_mode": "intervention_expectation",
            "frames": [{"elapsed_s": 1, "image": self.monitor._encode_image(self.frame)}],
        })
        content = service._build_content(request)
        self.assertIn("Expectation extension", content[0]["text"])
        self.assertIn("KETTLE_ON_PLATE", content[0]["text"])

        response = {
            "objects": [{"name": "水壶", "location": "盘子旁", "state": "直立"}],
            "spatial_relations": ["水壶仍在绿色盘子外"],
            "failure_detected": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "expectation": "KETTLE_ON_PLATE",
            "confidence": 0.8,
            "evidence": "水壶仍在桌面",
        }
        parsed = parse_vlm_json(json.dumps(response), require_expectation=True)
        self.assertEqual(parsed["expectation"], "KETTLE_ON_PLATE")

        response["expectation"] = "KETTLE_UPRIGHT"
        with self.assertRaisesRegex(ValueError, "expectation"):
            parse_vlm_json(json.dumps(response), require_expectation=True)

    def test_expectation_mapping_matches_handoff_conditions(self):
        self.assertEqual(RECOVERY_EXPECTATIONS, service.RECOVERY_EXPECTATIONS)
        self.assertEqual(
            recovery_expectation("GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE")["expectation"],
            "KETTLE_ON_PLATE",
        )
        self.assertEqual(
            recovery_expectation("UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE")["expectation"],
            "KETTLE_UPRIGHT",
        )
        self.assertTrue(
            recovery_expectation("REGRASP_KETTLE_AND_CENTER_ON_PLATE")["requires_sam2"]
        )
        fallback = recovery_expectation(None)
        self.assertEqual(fallback["expectation"], "KETTLE_PLACED_AND_CENTERED")
        self.assertTrue(fallback["requires_sam2"])

    def test_completion_mode_compares_initial_and_current_head_frames(self):
        initial = np.zeros((8, 10, 3), dtype=np.uint8)
        current = np.ones((8, 10, 3), dtype=np.uint8)
        request = service._validate_request({
            "task": self.monitor.task,
            "trigger_events": [],
            "prompt_mode": "completion_expectation",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "expectation": "KETTLE_ON_PLATE",
            "frames": [
                {"elapsed_s": 0, "image": self.monitor._encode_image(initial)},
                {"elapsed_s": 10, "image": self.monitor._encode_image(current)},
            ],
        })
        content = service._build_content(request)
        self.assertEqual(len(content), 3)
        self.assertIn("当前图像本身", content[0]["text"])
        self.assertIn("KETTLE_ON_PLATE", content[0]["text"])
        self.assertIn("盘面被水壶遮挡", content[0]["text"])
        self.assertIn("精确居中由外部 SAM2", content[0]["text"])
        self.assertEqual(content[1]["image"].size, (10, 8))
        self.assertEqual(content[2]["image"].size, (10, 8))

        response = {
            "satisfies_expectation": True,
            "expectation": "KETTLE_ON_PLATE",
            "confidence": 0.9,
            "satisfied_conditions": ["水壶在绿色盘子上"],
            "missing_conditions": [],
            "evidence": "当前图像显示水壶在盘面上",
        }
        parsed = service.parse_completion_result(json.dumps(response))
        self.assertTrue(parsed["satisfies_expectation"])

    def test_completion_prompt_infers_on_plate_when_kettle_occludes_initial_plate(self):
        request = service._validate_request({
            "task": self.monitor.task,
            "trigger_events": [],
            "prompt_mode": "completion_expectation",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "expectation": "KETTLE_ON_PLATE",
            "frames": [
                {"elapsed_s": 0, "image": self.monitor._encode_image(self.frame)},
                {"elapsed_s": 10, "image": self.monitor._encode_image(self.frame)},
            ],
        })
        prompt = service._build_content(request)[0]["text"]
        self.assertIn("目标仍然是“水壶放在绿色盘子上”", prompt)
        self.assertIn("水壶本身完全遮挡了盘子", prompt)
        self.assertIn("不得仅因为当前图像看不到完整盘面而输出 false", prompt)
        self.assertIn("不能仅凭“盘子不可见”判定完成", prompt)
        self.assertIn("当前水壶位于白色桌面且与初始盘区明显不一致", prompt)

    def test_monitor_completion_request_captures_recovery_start_frame(self):
        monitor = RecoveryVLMMonitor(
            RecoveryVLMConfig(enable=True),
            task=self.monitor.task,
            output_path=Path(self.directory.name) / "completion-events.jsonl",
            expectation_switch=True,
        )
        monitor.begin_episode(3)
        self.frame.fill(10)
        with patch("lerobot.scripts.recovery_vlm_monitor.time.monotonic", return_value=100):
            self.assertTrue(
                monitor.begin_completion_tracking(
                    {"head": self.frame},
                    "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
                )
            )
        self.frame.fill(20)
        request_id = monitor.request_completion(
            {"head": self.frame},
            "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            now=110,
            check_interval_s=10,
            recovery_replan_count=0,
        )
        self.assertIsInstance(request_id, int)
        job = monitor._jobs.get_nowait()
        self.assertEqual(job["kind"], "completion_expectation")
        self.assertEqual(job["expectation"], "KETTLE_ON_PLATE")
        self.assertEqual(job["check_interval_s"], 10)
        self.assertEqual(job["recovery_replan_count"], 0)
        self.assertEqual(len(job["frames"]), 2)
        self.assertEqual(int(job["frames"][0]["frame"][0, 0, 0]), 10)
        self.assertEqual(int(job["frames"][1]["frame"][0, 0, 0]), 20)


if __name__ == "__main__":
    unittest.main()
