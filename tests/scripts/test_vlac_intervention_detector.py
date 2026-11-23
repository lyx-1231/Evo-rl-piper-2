"""No hardware or VLAC dependencies required; runnable with unittest."""

import json
import logging
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from lerobot.scripts.vlac_intervention_detector import VLACInterventionConfig, VLACInterventionDetector


LOGGER = "lerobot.scripts.vlac_intervention_detector"


class DetectorTest(unittest.TestCase):
    def setUp(self):
        self.detector = VLACInterventionDetector(
            VLACInterventionConfig(log_scores=False, decision_mode="consecutive"), "task"
        )
        self.frame = np.zeros((8, 10, 3), dtype=np.uint8)
        self.detector.begin_episode()

    def result(self, score, timestamp, **kwargs):
        item = {"generation": self.detector._generation, "sample_id": 1,
                "timestamp": timestamp, "pair_start": timestamp - 1, "score": score, "type": "score"}
        item.update(kwargs)
        self.detector._results.put_nowait(item)

    def test_invalid_configuration(self):
        for kwargs in ({"reference_frames": 1}, {"sample_interval_s": 0},
                       {"negative_score_threshold": 0}, {"negative_score_threshold": float("nan")},
                       {"consecutive_negative": 0}, {"max_result_age_s": -1},
                       {"decision_mode": "unknown"}, {"window_s": 0}, {"window_s": float("nan")},
                       {"window_negative_count": 0}, {"window_score_threshold": 0},
                       {"window_score_threshold": float("-inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                VLACInterventionConfig(**kwargs)

    def test_sampling_copies_buffers_and_keeps_latest_pair(self):
        self.detector.submit(self.frame, 10)
        self.frame[:] = 100
        self.detector.submit(self.frame, 10.5)
        self.assertTrue(self.detector._jobs.empty())
        self.detector.submit(self.frame, 11)
        self.frame[:] = 200
        self.detector.submit(self.frame, 12)
        job = self.detector._jobs.get_nowait()
        self.assertEqual(job["timestamp"], 12)
        self.assertEqual(job["pair_start"], 11)
        self.assertTrue((job["first"] == 0).all())
        self.assertTrue((job["previous"] == 100).all())
        self.assertTrue((job["current"] == 200).all())
        self.assertTrue(self.detector._jobs.empty())

    def test_negative_streak_positive_reset_and_cooldown(self):
        for score, timestamp in [(-10, 1), (5, 2), (-5, 3)]:
            self.result(score, timestamp)
            with self.assertNoLogs(LOGGER, logging.WARNING):
                self.detector.poll_results(timestamp)
        self.result(-8, 4)
        with self.assertLogs(LOGGER, logging.WARNING) as logs:
            self.detector.poll_results(4)
        self.assertIn("需要人工干预", logs.output[0])
        self.result(-10, 5)
        with self.assertNoLogs(LOGGER, logging.WARNING):
            self.detector.poll_results(5)
        self.result(-10, 13)
        self.detector.poll_results(13)  # Long gap resets the negative streak.
        self.result(-10, 14)
        with self.assertLogs(LOGGER, logging.WARNING):
            self.detector.poll_results(14)

    def test_late_previous_episode_result_is_ignored(self):
        generation = self.detector._generation
        self.detector.begin_episode()
        self.result(-100, 1, generation=generation)
        self.result(-100, 2, generation=generation)
        with self.assertNoLogs(LOGGER):
            self.detector.poll_results(2)
        self.assertEqual(self.detector._negative_streak, 0)

    def test_invalid_and_expired_results_break_evidence(self):
        for bad in ({"type": "invalid", "error": "not a score"}, {"timestamp": 0}, {"score": float("nan")}):
            self.detector._negative_streak = 1
            payload = {"score": -10, "timestamp": 10, **bad}
            self.result(**payload)
            with self.assertLogs(LOGGER, logging.WARNING) as logs:
                self.detector._last_warning_t = float("-inf")
                self.detector.poll_results(10)
            self.assertNotIn("需要人工干预", " ".join(logs.output))
            self.assertEqual(self.detector._negative_streak, 0)

    def test_takeover_and_release_discard_old_results_and_reset_pair(self):
        with patch("time.monotonic", return_value=10):
            self.detector.update({"head": self.frame}, policy_active=True)
        first = self.detector._first
        old_generation = self.detector._generation
        self.detector.update({"head": self.frame}, policy_active=False)
        self.result(-10, 10, generation=old_generation)
        self.result(-10, 11, generation=old_generation)
        with patch("time.monotonic", return_value=12), self.assertNoLogs(LOGGER):
            self.detector.update({"head": self.frame}, policy_active=True)
        self.assertIs(self.detector._first, first)
        self.assertEqual(self.detector._negative_streak, 0)
        self.assertTrue(self.detector._jobs.empty())

    def test_missing_camera_invalidates_pending_evidence(self):
        self.detector._negative_streak = 1
        with self.assertLogs(LOGGER, logging.WARNING):
            self.detector.update({}, policy_active=True)
        self.assertEqual(self.detector._negative_streak, 0)


FAKE_WORKER = '''import json, sys, time
cfg = json.loads(sys.stdin.readline())
if cfg['task'] == 'startup_error':
    print(json.dumps({'type': 'error', 'error': 'model failed'}), flush=True)
    sys.exit(1)
print(json.dumps({'type': 'ready', 'reference_frames': 0}), flush=True)
for line in sys.stdin:
    job = json.loads(line)
    time.sleep(0.2 if cfg['task'] != 'timeout' else 10)
    result = {k: job[k] for k in ('generation', 'sample_id', 'timestamp', 'pair_start')}
    print(json.dumps(dict(result, type='score', score=-10)), flush=True)
'''


class ProcessTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "tools").mkdir()
        (root / "tools/vlac_online_worker.py").write_text(FAKE_WORKER)
        self.config = VLACInterventionConfig(
            python_executable=sys.executable, vlac_root=str(root), reference_frames=0,
            sample_interval_s=0.001, log_scores=False, decision_mode="consecutive",
        )
        self.detector = VLACInterventionDetector(self.config, "task")
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.detector.close)

    def test_ipc_is_asynchronous_and_close_reaps_process(self):
        self.detector.start()
        self.detector.begin_episode()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        now = time.monotonic()
        self.detector.submit(frame, now - 0.01)
        self.detector.submit(frame, now)
        elapsed = time.monotonic() - now
        self.assertLess(elapsed, 0.1)
        result = self.detector._results.get(timeout=5)
        self.assertEqual(result["score"], -10)
        self.assertEqual(result["generation"], self.detector._generation)
        self.detector.close()
        self.assertIsNotNone(self.detector._process.poll())
        self.assertFalse(self.detector._thread.is_alive())

    def test_startup_failure_is_not_silent(self):
        self.detector.task = "startup_error"
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            self.detector.start()
        self.assertIsNotNone(self.detector._process.poll())

    def test_inference_timeout_reports_unavailable(self):
        self.detector.task = "timeout"
        self.config.inference_timeout_s = 0.1
        self.detector.start()
        frame = np.zeros((8, 10, 3), dtype=np.uint8)
        now = time.monotonic()
        self.detector.submit(frame, now - 0.01)
        self.detector.submit(frame, now)
        deadline = time.monotonic() + 3
        while self.detector._failure is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIn("TimeoutError", self.detector._failure or "")
        with self.assertLogs(LOGGER, logging.ERROR) as logs:
            self.detector.update({"head": frame}, policy_active=True)
        self.assertIn("检测不可用", logs.output[0])
        self.assertNotIn("需要人工干预", logs.output[0])


class RecordingLoopTest(unittest.TestCase):
    class BufferDataset:
        def __init__(self):
            self.fps = 30
            self.features = {
                "action": {"names": ["joint.pos"]},
                "complementary_info.is_intervention": {},
                "complementary_info.is_recoverypolicy": {},
                "complementary_info.recovery_attempt_id": {},
                "complementary_info.is_recovery_success": {},
                "complementary_info.state": {},
                "complementary_info.recovery_language_id": {},
                "complementary_info.recovery_language": {},
                "complementary_info.collector_policy_id": {},
            }
            self.episode_buffer = {
                "size": 0,
                "episode_index": 0,
                "task": [],
                **{key: [] for key in self.features if key != "action"},
            }

        def prepare_action_for_dataset(self, action):
            return action

        def add_frame(self, frame):
            for key in self.features:
                if key in frame:
                    self.episode_buffer[key].append(frame[key])
            self.episode_buffer["task"].append(frame["task"])
            self.episode_buffer["size"] += 1

    def test_nested_cli_options_parse_in_recording_environment(self):
        import draccus
        from lerobot.configs import parser
        from lerobot.scripts.lerobot_human_inloop_record import HumanInloopRecordConfig

        cli_args = [
            "--robot.type=piper_follower", "--robot.port=FAKE_FOLLOWER",
            "--teleop.type=piper_leader", "--teleop.port=FAKE_LEADER",
            "--dataset.repo_id=local/test", "--dataset.single_task=test",
            "--recovery_policy.path=/path/that/is/not/loaded/when/disabled",
            "--recovery_language_auto_select=false",
            "--recovery_attempt_timeout_s=25",
            "--recovery_progress_grace_s=4",
            "--recovery_completion_confirm_s=2.5",
            "--recovery_timeout_completion_wait_s=6",
            "--recovery_max_replans=1",
            "--recovery_outcome_mode=manual",
            "--recovery_outcome_log_path=/tmp/recovery_outcomes.jsonl",
            "--recovery_outcome_timeout_s=8",
            "--recovery_expectation_switch=true",
            "--recovery_expectation_check_interval_s=10",
            "--post_return_recovery_cooldown_s=12",
            "--vlac.enable=true", "--vlac.sample_interval_s=0.5", "--vlac.consecutive_negative=3",
            "--vlac.decision_mode=window", "--vlac.window_s=6", "--vlac.window_negative_count=3",
            "--vlac.window_score_threshold=-12",
            '--robot.cameras={head: {type: orbbec, serial_number: CP9KB5300030, width: 640, height: 480, fps: 30, color_mode: rgb}}',
        ]
        # The production wrapper consumes policy `.path` options separately;
        # they are intentionally absent from draccus' dataclass arguments.
        parsed_args = parser.filter_path_args(getattr(HumanInloopRecordConfig, "__get_path_fields__")(), cli_args)
        self.assertNotIn(
            "--recovery_policy.path=/path/that/is/not/loaded/when/disabled",
            parsed_args,
        )
        cfg = draccus.parse(HumanInloopRecordConfig, args=parsed_args)
        self.assertTrue(cfg.vlac.enable)
        self.assertFalse(cfg.recovery_execution_enabled)
        self.assertFalse(cfg.recovery_language_auto_select)
        self.assertEqual(cfg.recovery_attempt_timeout_s, 25)
        self.assertEqual(cfg.recovery_progress_grace_s, 4)
        self.assertEqual(cfg.recovery_completion_confirm_s, 2.5)
        self.assertEqual(cfg.recovery_timeout_completion_wait_s, 6)
        self.assertEqual(cfg.recovery_max_replans, 1)
        self.assertEqual(cfg.recovery_outcome_mode, "manual")
        self.assertEqual(cfg.recovery_outcome_log_path, "/tmp/recovery_outcomes.jsonl")
        self.assertEqual(cfg.recovery_outcome_timeout_s, 8)
        self.assertTrue(cfg.recovery_expectation_switch)
        self.assertEqual(cfg.recovery_expectation_check_interval_s, 10)
        self.assertEqual(cfg.post_return_recovery_cooldown_s, 12)
        self.assertIsNone(cfg.recovery_policy)
        self.assertEqual(cfg.vlac.sample_interval_s, 0.5)
        self.assertEqual(cfg.vlac.consecutive_negative, 3)
        self.assertEqual(cfg.vlac.decision_mode, "window")
        self.assertEqual(cfg.vlac.window_s, 6)
        self.assertEqual(cfg.vlac.window_negative_count, 3)
        self.assertEqual(cfg.vlac.window_score_threshold, -12)
        self.assertEqual(cfg.robot.cameras["head"].serial_number, "CP9KB5300030")

    def test_only_policy_rollout_is_monitored_and_camera_is_read_once(self):
        from lerobot.scripts import recording_loop as loop
        from lerobot.teleoperators import Teleoperator

        events = {"exit_early": False, "toggle_intervention": False}
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {"head": np.zeros((8, 10, 3), dtype=np.uint8)}
        teleop = Mock(spec=Teleoperator)
        teleop.get_action.return_value = {"joint.pos": 1.0}
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy = Mock()
        policy.config.device = "cpu"

        def observe(*args, **kwargs):
            if detector.update.call_count < 3:
                events["toggle_intervention"] = True
            else:
                events["exit_early"] = True

        detector.update.side_effect = observe
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", return_value=None), \
             patch.object(loop, "make_robot_action", return_value={"joint.pos": 2.0}), \
             patch.object(loop, "precise_sleep"):
            loop.record_loop(
                robot=robot, events=events, fps=30, dataset=dataset, teleop=teleop, policy=policy,
                preprocessor=Mock(), postprocessor=Mock(), control_time_s=5,
                teleop_action_processor=lambda x: x[0], robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x, vlac_detector=detector,
            )
        # Detector monitoring remains active while the legacy i-toggle enters teleop.
        self.assertEqual([c.kwargs["policy_active"] for c in detector.update.call_args_list], [True, False, True])
        self.assertEqual(robot.get_observation.call_count, 3)
        self.assertEqual(robot.send_action.call_count, 3)

    def test_automatic_recovery_pauses_original_policy_until_vlm_result(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": False,
            "return_to_original": False,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {"head": np.zeros((8, 10, 3), dtype=np.uint8), "joint.pos": 0.3}
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})

        policy = Mock()
        policy.config.device = "cuda:0"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        recovery_policy = Mock()
        recovery_policy.config.device = "cuda:0"
        original_preprocessor = Mock()
        original_postprocessor = Mock()
        recovery_preprocessor = Mock()
        recovery_postprocessor = Mock()

        detector.drain_intervention_events.side_effect = [
            [{"source": "vlac", "kind": "negative_progress", "reason": "stalled"}],
            [],
            [],
        ]
        monitor = Mock()
        monitor.config.provider = "qwen"
        monitor.config.request_timeout_s = 90.0
        monitor.request_analysis.return_value = 7
        poll_count = 0

        def poll_result(request_id):
            nonlocal poll_count
            poll_count += 1
            if poll_count == 1:
                return None
            events["exit_early"] = True
            return {
                "ok": True,
                "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
                "provider": "qwen",
                "evidence": "object is beside the plate",
            }

        monitor.poll_result.side_effect = poll_result

        action_calls = []

        def predict(*, policy, **kwargs):
            action_calls.append(policy)
            return {"joint.pos": 1.0}

        def detector_update(*args, **kwargs):
            if detector.update.call_count >= 3:
                events["exit_early"] = True

        detector.update.side_effect = detector_update
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "get_safe_torch_device", return_value="cuda:0"), \
             patch.object(loop, "precise_sleep"):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=original_preprocessor,
                postprocessor=original_postprocessor,
                recovery_execution_enabled=True,
                recovery_policy=recovery_policy,
                recovery_preprocessor=recovery_preprocessor,
                recovery_postprocessor=recovery_postprocessor,
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=Mock(),
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(action_calls, [recovery_policy])
        self.assertEqual(monitor.poll_result.call_count, 2)
        self.assertEqual(monitor.request_analysis.call_count, 1)
        self.assertEqual(detector.update.call_count, 2)
        policy.to.assert_not_called()
        recovery_policy.to.assert_not_called()

    def test_auto_select_disabled_keeps_original_until_selection_and_r(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": False,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 31
        monitor.poll_result.return_value = {
            "ok": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "deepseek",
            "evidence": "The gripper missed the kettle.",
        }
        detector.drain_intervention_events.side_effect = [
            [{"source": "vlac", "kind": "negative_progress", "reason": "stalled"}],
            [],
            [],
            [],
            [],
            [],
            [],
        ]
        action_calls = []
        recovery_tasks = []
        sleep_count = 0

        def predict(*, policy, task, **kwargs):
            action_calls.append(policy)
            recovery_tasks.append(task)
            return {"joint.pos": 1.0}

        def schedule_confirmation(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 2:
                events["recovery_language_choice"] = {
                    "choice": 2,
                    "failure_reason_id": "KETTLE_TIPPED_OVER",
                    "recovery_language_id": "UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE",
                    "recovery_language": (
                        "Upright the kettle, grasp the kettle, and place it at the center of the green plate."
                    ),
                    "provider": "human",
                }
            elif sleep_count == 3:
                events["request_recovery"] = True
            elif sleep_count == 4:
                events["exit_early"] = True

        sync_executor = Mock()
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=schedule_confirmation):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=False,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(monitor.request_analysis.call_count, 1)
        self.assertEqual(monitor.poll_result.call_count, 1)
        self.assertEqual(action_calls, [policy, policy, policy, recovery_policy])
        self.assertEqual(len(recovery_tasks), 4)
        self.assertIn(
            "Upright the kettle, grasp the kettle, and place it at the center of the green plate.",
            recovery_tasks[-1],
        )
        self.assertNotIn("Align the gripper above the kettle", recovery_tasks[-1])
        self.assertEqual(sync_executor.send_hold_action.call_count, 1)

    def test_completion_holds_until_p_when_auto_select_disabled(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": False,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.side_effect = [41, 42]
        monitor.poll_result.return_value = {
            "ok": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "deepseek",
            "evidence": "The gripper missed the kettle.",
        }
        detector.drain_intervention_events.side_effect = [
            [{"source": "vlac", "kind": "negative_progress", "reason": "stalled"}],
            [{"source": "vlac", "kind": "stalled", "reason": "VLAC recovery progress stalled"}],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        ]
        detector.get_recovery_completion_status.side_effect = [
            {"confirmed": False},
            {"confirmed": False},
            {"confirmed": False},
            {"confirmed": True, "confirm_s": 2.0},
            {"confirmed": False},
            {"confirmed": False},
            {"confirmed": False},
            {"confirmed": False},
            {"confirmed": False},
        ]
        action_calls = []
        sleep_count = 0

        def predict(*, policy, **kwargs):
            action_calls.append(policy)
            return {"joint.pos": 1.0}

        def schedule_keys(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 1:
                events["recovery_language_choice"] = {
                    "choice": 1,
                    "failure_reason_id": "KETTLE_GRASP_FAILED",
                    "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
                    "recovery_language": (
                        "Align the gripper above the kettle, grasp the kettle, "
                        "and place it at the center of the green plate."
                    ),
                    "provider": "human",
                }
            elif sleep_count == 2:
                events["request_recovery"] = True
            elif sleep_count == 4:
                events["return_to_original"] = True
            elif sleep_count == 6:
                events["request_recovery"] = True
            elif sleep_count == 7:
                events["recovery_language_choice"] = {
                    "choice": 1,
                    "failure_reason_id": "KETTLE_GRASP_FAILED",
                    "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
                    "recovery_language": (
                        "Align the gripper above the kettle, grasp the kettle, "
                        "and place it at the center of the green plate."
                    ),
                    "provider": "human",
                }
            elif sleep_count == 8:
                events["request_recovery"] = True
            elif sleep_count == 9:
                events["exit_early"] = True

        sync_executor = Mock()
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=schedule_keys):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=False,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(
            action_calls,
            [policy, policy, recovery_policy, policy, policy, policy, recovery_policy],
        )
        self.assertEqual(monitor.request_analysis.call_count, 2)
        self.assertEqual(monitor.poll_result.call_count, 2)
        self.assertGreaterEqual(sync_executor.send_hold_action.call_count, 3)

    def test_completion_returns_to_original_automatically_when_enabled(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "qwen"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 61
        monitor.poll_result.return_value = {
            "ok": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "qwen",
            "evidence": "kettle remains beside the plate",
        }
        detector.drain_intervention_events.side_effect = [
            [],
            [],
            [{
                "source": "sam2",
                "kind": "placement_tracking_lost",
                "persistent": True,
                "reason": "localization lost after verified completion",
            }],
            [],
        ]
        detector.get_recovery_completion_status.side_effect = [
            {"confirmed": False},
            {"confirmed": True, "confirm_s": 2.0},
            {"confirmed": False},
            {"confirmed": False},
        ]
        action_calls = []
        sleep_count = 0

        def predict(*, policy, **kwargs):
            action_calls.append(policy)
            return {"joint.pos": 1.0}

        def stop_after_original_resume(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 2:
                events["request_recovery"] = True
            if sleep_count == 3:
                events["exit_early"] = True

        sync_executor = Mock()
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=stop_after_original_resume):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=True,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(action_calls, [recovery_policy, recovery_policy])
        self.assertEqual(monitor.request_analysis.call_count, 2)
        self.assertGreaterEqual(sync_executor.send_hold_action.call_count, 2)
        detector.end_recovery_segment.assert_called_once_with(
            preserve_placement_state=True,
            preserve_completion=True,
        )

    def test_expectation_completion_vlm_returns_to_original_before_full_task_completion(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = self.BufferDataset()
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "qwen"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 61
        monitor.begin_completion_tracking.return_value = True
        monitor.request_completion.return_value = 101
        monitor.poll_result.side_effect = lambda request_id: (
            {
                "ok": True,
                "failure_reason_id": "KETTLE_GRASP_FAILED",
                "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
                "expectation": "KETTLE_ON_PLATE",
                "provider": "qwen",
                "evidence": "kettle remains beside the plate",
            }
            if request_id == 61
            else {
                "ok": True,
                "satisfies_expectation": True,
                "expectation": "KETTLE_ON_PLATE",
                "provider": "qwen",
                "evidence": "kettle is on the green plate",
            }
            if request_id == 101
            else None
        )
        detector.drain_intervention_events.return_value = []
        detector.get_recovery_completion_status.return_value = {
            "confirmed": False,
            "sam2_required": False,
            "sam2_complete": True,
        }
        action_calls = []
        sleep_count = 0

        def predict(*, policy, **kwargs):
            action_calls.append(policy)
            return {"joint.pos": 1.0}

        def exit_after_handoff(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count >= 6:
                events["exit_early"] = True

        sync_executor = Mock()
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=exit_after_handoff):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=True,
                recovery_expectation_switch=True,
                recovery_expectation_check_interval_s=1e-6,
                recovery_attempt_timeout_s=10.0,
                recovery_timeout_completion_wait_s=10.0,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertIn(recovery_policy, action_calls)
        self.assertIs(action_calls[-1], policy)
        monitor.begin_completion_tracking.assert_called_once()
        monitor.request_completion.assert_called()
        monitor.clear_completion_tracking.assert_called()
        is_intervention = np.asarray(
            dataset.episode_buffer["complementary_info.is_intervention"], dtype=np.float32
        ).reshape(-1)
        is_recovery = np.asarray(
            dataset.episode_buffer["complementary_info.is_recoverypolicy"], dtype=np.float32
        ).reshape(-1)
        recovery_success = np.asarray(
            dataset.episode_buffer["complementary_info.is_recovery_success"], dtype=np.int64
        ).reshape(-1)
        attempt_ids = np.asarray(
            dataset.episode_buffer["complementary_info.recovery_attempt_id"], dtype=np.int64
        ).reshape(-1)
        self.assertTrue(np.any(is_recovery == 1))
        self.assertTrue(np.all(is_intervention[is_recovery == 1] == 0))
        self.assertTrue(np.all(recovery_success[is_recovery == 1] == 1))
        self.assertTrue(np.all(attempt_ids[is_recovery == 1] > 0))

    def test_manual_intervention_sets_only_is_intervention(self):
        from lerobot.scripts import recording_loop as loop
        from lerobot.teleoperators import Teleoperator

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": False,
            "return_to_original": False,
            "recovery_language_choice": None,
            "recovery_outcome_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = self.BufferDataset()
        policy = Mock()
        policy.config.device = "cpu"
        teleop = Mock(spec=Teleoperator)
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        detector.update.return_value = None
        detector.drain_intervention_events.return_value = []
        sleep_count = 0

        def toggle_then_exit(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 1:
                events["toggle_intervention"] = True
            elif sleep_count == 2:
                events["toggle_intervention"] = True
            elif sleep_count >= 3:
                events["exit_early"] = True

        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", return_value={"joint.pos": 1.0}), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=toggle_then_exit):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                single_task="place the kettle",
            )

        intervention = np.asarray(
            dataset.episode_buffer["complementary_info.is_intervention"], dtype=np.float32
        ).reshape(-1)
        recovery = np.asarray(
            dataset.episode_buffer["complementary_info.is_recoverypolicy"], dtype=np.float32
        ).reshape(-1)
        self.assertTrue(np.any(intervention == 1))
        self.assertTrue(np.all(recovery == 0))

    def test_manual_outcome_wait_labels_current_attempt_before_replan(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
            "recovery_outcome_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = self.BufferDataset()
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        detector.drain_intervention_events.return_value = []
        detector.get_recovery_completion_status.return_value = {"confirmed": False}

        sleep_count = 0
        analysis_call_loops = []
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0

        def request_analysis(*args, **kwargs):
            analysis_call_loops.append(sleep_count)
            return 700 + len(analysis_call_loops)

        monitor.request_analysis.side_effect = request_analysis
        monitor.poll_result.return_value = {
            "ok": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "deepseek",
            "evidence": "kettle remains beside the plate",
        }

        def predict(*, policy, **kwargs):
            return {"joint.pos": 1.0}

        def schedule_manual_outcomes(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 3:
                events["recovery_outcome_choice"] = 1
            elif sleep_count == 7:
                events["recovery_outcome_choice"] = 0
            elif sleep_count >= 10:
                events["exit_early"] = True

        with tempfile.TemporaryDirectory() as temp_dir:
            outcome_log = Path(temp_dir) / "recovery_outcomes.jsonl"
            with patch.object(loop, "build_dataset_frame", return_value={}), \
                 patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
                 patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
                 patch.object(loop, "precise_sleep", side_effect=schedule_manual_outcomes):
                loop.record_loop(
                    robot=robot,
                    events=events,
                    fps=30,
                    dataset=dataset,
                    policy=policy,
                    preprocessor=Mock(),
                    postprocessor=Mock(),
                    recovery_execution_enabled=True,
                    recovery_language_auto_select=True,
                    recovery_attempt_timeout_s=1e-6,
                    recovery_timeout_completion_wait_s=1e-6,
                    recovery_max_replans=1,
                    recovery_outcome_mode="manual",
                    recovery_outcome_log_path=str(outcome_log),
                    recovery_outcome_timeout_s=1.0,
                    recovery_policy=recovery_policy,
                    recovery_preprocessor=Mock(),
                    recovery_postprocessor=Mock(),
                    control_time_s=5,
                    teleop=teleop,
                    policy_sync_executor=Mock(),
                    teleop_action_processor=lambda x: x[0],
                    robot_action_processor=lambda x: x[0],
                    robot_observation_processor=lambda x: x,
                    vlac_detector=detector,
                    recovery_vlm_monitor=monitor,
                    single_task="place the kettle",
                )

            entries = [
                json.loads(line)
                for line in outcome_log.read_text(encoding="utf-8").splitlines()
            ]

        manual_entries = [entry for entry in entries if entry["outcome_source"] == "manual"]
        self.assertEqual(
            [(entry["recovery_attempt_id"], entry["outcome"]) for entry in manual_entries],
            [(1, 1), (2, 0)],
        )
        self.assertEqual(len(analysis_call_loops), 2)
        self.assertGreaterEqual(analysis_call_loops[1], 3)

        attempt_ids = np.asarray(
            dataset.episode_buffer["complementary_info.recovery_attempt_id"], dtype=np.int64
        ).reshape(-1)
        recovery_success = np.asarray(
            dataset.episode_buffer["complementary_info.is_recovery_success"], dtype=np.int64
        ).reshape(-1)
        self.assertTrue(np.all(recovery_success[attempt_ids == 1] == 1))
        self.assertTrue(np.all(recovery_success[attempt_ids == 2] == 0))

    def test_manual_outcome_wait_refreshes_hold_pose_at_attempt_end(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
            "recovery_outcome_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        observation_calls = 0

        def current_observation():
            nonlocal observation_calls
            observation_calls += 1
            joint_pos = 0.1 if observation_calls == 1 else 0.8
            return {
                "head": np.zeros((8, 10, 3), dtype=np.uint8),
                "joint.pos": joint_pos,
            }

        robot.get_observation.side_effect = current_observation
        dataset = self.BufferDataset()
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.2}
        detector.drain_intervention_events.return_value = []
        detector.get_recovery_completion_status.return_value = {"confirmed": False}
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 31
        monitor.poll_result.return_value = {
            "ok": True,
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "deepseek",
            "evidence": "kettle is not on the plate",
        }
        sync_executor = Mock()
        sleep_count = 0

        def stop_after_hold(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count >= 3:
                events["exit_early"] = True

        with tempfile.TemporaryDirectory() as temp_dir, \
             patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", return_value={"joint.pos": 1.0}), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=stop_after_hold):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=True,
                recovery_attempt_timeout_s=1e-6,
                recovery_timeout_completion_wait_s=1e-6,
                recovery_max_replans=1,
                recovery_outcome_mode="manual",
                recovery_outcome_log_path=str(Path(temp_dir) / "outcomes.jsonl"),
                recovery_outcome_timeout_s=10.0,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        hold_positions = [
            call.args[0]["joint.pos"]
            for call in sync_executor.send_hold_action.call_args_list
        ]
        self.assertIn(0.8, hold_positions)

    def test_i_during_recovery_enters_manual_takeover_without_waiting_to_return(self):
        from lerobot.scripts import recording_loop as loop
        from lerobot.teleoperators import Teleoperator

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
            "recovery_outcome_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = self.BufferDataset()
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock(spec=Teleoperator)
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        detector.drain_intervention_events.return_value = []
        detector.get_recovery_completion_status.return_value = {"confirmed": False}
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 41
        monitor.poll_result.return_value = {
            "ok": True,
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "deepseek",
            "evidence": "kettle is not on the plate",
        }
        scheduled_actions = []
        action_calls = []
        sleep_count = 0

        def predict(*, policy, **kwargs):
            action_calls.append(policy)
            return {"joint.pos": 1.0}

        def schedule_takeover(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 1:
                events["toggle_intervention"] = True
            elif sleep_count == 3:
                events["recovery_outcome_choice"] = 0
            elif sleep_count == 5:
                events["toggle_intervention"] = True
            elif sleep_count >= 8:
                events["exit_early"] = True

        def send_action(action):
            scheduled_actions.append(dict(action))
            return action

        robot.send_action.side_effect = send_action
        with tempfile.TemporaryDirectory() as temp_dir:
            outcome_log = Path(temp_dir) / "outcomes.jsonl"
            with patch.object(loop, "build_dataset_frame", return_value={}), \
                 patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
                 patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
                 patch.object(loop, "precise_sleep", side_effect=schedule_takeover):
                loop.record_loop(
                    robot=robot,
                    events=events,
                    fps=30,
                    dataset=dataset,
                    policy=policy,
                    preprocessor=Mock(),
                    postprocessor=Mock(),
                    recovery_execution_enabled=True,
                    recovery_language_auto_select=True,
                    recovery_attempt_timeout_s=100.0,
                    recovery_max_replans=1,
                    recovery_outcome_mode="manual",
                    recovery_outcome_log_path=str(outcome_log),
                    recovery_outcome_timeout_s=10.0,
                    recovery_policy=recovery_policy,
                    recovery_preprocessor=Mock(),
                    recovery_postprocessor=Mock(),
                    control_time_s=5,
                    teleop=teleop,
                    policy_sync_executor=Mock(),
                    teleop_action_processor=lambda x: x[0],
                    robot_action_processor=lambda x: x[0],
                    robot_observation_processor=lambda x: x,
                    vlac_detector=detector,
                    recovery_vlm_monitor=monitor,
                    single_task="place the kettle",
                )

            entries = [
                json.loads(line)
                for line in outcome_log.read_text(encoding="utf-8").splitlines()
            ]

        manual_entries = [entry for entry in entries if entry["outcome_source"] == "manual"]
        self.assertEqual(
            [(entry["recovery_attempt_id"], entry["outcome"]) for entry in manual_entries],
            [(1, 0)],
        )
        intervention = np.asarray(
            dataset.episode_buffer["complementary_info.is_intervention"], dtype=np.float32
        ).reshape(-1)
        recovery = np.asarray(
            dataset.episode_buffer["complementary_info.is_recoverypolicy"], dtype=np.float32
        ).reshape(-1)
        self.assertTrue(np.any(recovery == 1))
        self.assertTrue(np.any(intervention == 1))
        self.assertTrue(
            any(abs(float(action["joint.pos"]) - 0.4) < 1e-6 for action in scheduled_actions)
        )

    def test_vlac_sam2_completion_has_priority_over_completion_vlm(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "qwen"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 61
        monitor.begin_completion_tracking.return_value = True
        monitor.poll_result.return_value = {
            "ok": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "expectation": "KETTLE_ON_PLATE",
            "provider": "qwen",
            "evidence": "kettle remains beside the plate",
        }
        detector.drain_intervention_events.return_value = []
        detector.get_recovery_completion_status.side_effect = [
            {"confirmed": False},
            {"confirmed": True, "confirm_s": 2.0},
            {"confirmed": False},
        ]
        sleep_count = 0

        def exit_after_priority_handoff(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count >= 3:
                events["exit_early"] = True

        sync_executor = Mock()
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", return_value={"joint.pos": 1.0}), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=exit_after_priority_handoff):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=True,
                recovery_expectation_switch=True,
                recovery_expectation_check_interval_s=10.0,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        monitor.request_completion.assert_not_called()
        monitor.clear_completion_tracking.assert_called()

    def test_expectation_mode_returns_original_after_replans_exhausted(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "qwen"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 61
        monitor.begin_completion_tracking.return_value = True
        monitor.poll_result.return_value = {
            "ok": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "expectation": "KETTLE_ON_PLATE",
            "provider": "qwen",
            "evidence": "kettle remains beside the plate",
        }
        detector.drain_intervention_events.return_value = []
        detector.get_recovery_completion_status.return_value = {
            "confirmed": False,
            "sam2_required": False,
            "sam2_complete": True,
        }
        sleep_count = 0

        def exit_after_timeout_handoff(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count >= 3:
                events["exit_early"] = True

        sync_executor = Mock()
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", return_value={"joint.pos": 1.0}), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=exit_after_timeout_handoff):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=True,
                recovery_expectation_switch=True,
                recovery_expectation_check_interval_s=10.0,
                recovery_attempt_timeout_s=1e-6,
                recovery_timeout_completion_wait_s=1e-6,
                recovery_max_replans=0,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        monitor.clear_completion_tracking.assert_called()
        detector.end_recovery_segment.assert_called_once_with(
            preserve_placement_state=True,
            preserve_completion=False,
        )

    def test_recovery_interventions_do_not_replan_before_attempt_timeout(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 81
        monitor.poll_result.return_value = {
            "ok": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "deepseek",
            "evidence": "kettle remains beside the plate",
        }
        detector.drain_intervention_events.side_effect = [
            [],
            [{"source": "vlac", "kind": "stalled", "reason": "temporary recovery stall"}],
            [{"source": "sam2", "kind": "placement_misaligned", "reason": "still off-center"}],
            [],
        ]
        detector.get_recovery_completion_status.return_value = {"confirmed": False}
        action_calls = []
        sleep_count = 0

        def predict(*, policy, **kwargs):
            action_calls.append(policy)
            return {"joint.pos": 1.0}

        def stop_after_three_recovery_actions(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 3:
                events["exit_early"] = True

        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=stop_after_three_recovery_actions):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=True,
                recovery_attempt_timeout_s=100.0,
                recovery_timeout_completion_wait_s=5.0,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=Mock(),
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(action_calls, [recovery_policy] * 3)
        self.assertEqual(monitor.request_analysis.call_count, 1)
        self.assertEqual(monitor.poll_result.call_count, 1)

    def test_post_return_cooldown_suppresses_automatic_recovery(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 111
        monitor.poll_result.return_value = {
            "ok": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "deepseek",
            "evidence": "kettle remains beside the plate",
        }
        detector.drain_intervention_events.side_effect = [
            [],
            [],
            [{"source": "sam2", "kind": "placement_misaligned", "reason": "off-center"}],
            [],
        ]
        detector.get_recovery_completion_status.return_value = {"confirmed": False}
        action_calls = []
        sleep_count = 0

        def predict(*, policy, **kwargs):
            action_calls.append(policy)
            return {"joint.pos": 1.0}

        def schedule_p_and_event(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 1:
                events["return_to_original"] = True
            elif sleep_count == 3:
                events["exit_early"] = True

        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=schedule_p_and_event):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=True,
                post_return_recovery_cooldown_s=100.0,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=Mock(),
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(action_calls, [recovery_policy, policy])
        self.assertEqual(monitor.request_analysis.call_count, 1)

    def test_second_plan_timeout_requires_human_after_one_replan(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": False,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "qwen"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.side_effect = [51, 52]
        monitor.poll_result.side_effect = [
            {
                "ok": True,
                "failure_reason_id": "KETTLE_GRASP_FAILED",
                "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
                "provider": "qwen",
                "evidence": "kettle remains beside the plate",
            },
            {
                "ok": True,
                "failure_reason_id": "KETTLE_GRASP_FAILED",
                "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
                "provider": "qwen",
                "evidence": "retry the same grasp recovery language",
            },
        ]
        detector.drain_intervention_events.side_effect = [
            [{"source": "vlac", "kind": "negative_progress", "reason": "stalled"}],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        ]
        detector.get_recovery_completion_status.side_effect = [
            {"confirmed": False},
            {"confirmed": False},
            {"confirmed": False},
            {"confirmed": False},
            {"confirmed": False},
            {"confirmed": False},
            {"confirmed": True, "confirm_s": 2.0},
            {"confirmed": False},
        ]
        action_calls = []
        recovery_tasks = []
        sleep_count = 0

        def predict(*, policy, task, **kwargs):
            action_calls.append(policy)
            recovery_tasks.append(task)
            return {"joint.pos": 1.0}

        def stop_after_human_required(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 8:
                events["exit_early"] = True

        sync_executor = Mock()
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=stop_after_human_required), \
             patch.object(loop.logging, "error") as log_error:
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=True,
                recovery_attempt_timeout_s=1e-6,
                recovery_progress_grace_s=1e-6,
                recovery_timeout_completion_wait_s=1e-6,
                recovery_max_replans=1,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(action_calls, [recovery_policy] * 5 + [policy])
        self.assertEqual(len(recovery_tasks), 6)
        self.assertIn("Align the gripper above the kettle", recovery_tasks[0])
        self.assertIn("Align the gripper above the kettle", recovery_tasks[2])
        self.assertEqual(monitor.request_analysis.call_count, 2)
        self.assertEqual(monitor.poll_result.call_count, 2)
        self.assertTrue(
            any("需要人工接管" in str(call.args[0]) for call in log_error.call_args_list)
        )

    def test_manual_mode_requires_selection_and_r_to_apply_replan(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": False,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.side_effect = [71, 72]
        monitor.poll_result.side_effect = [
            {
                "ok": True,
                "failure_reason_id": "KETTLE_GRASP_FAILED",
                "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
                "provider": "deepseek",
                "evidence": "kettle remains beside the plate",
            },
            {
                "ok": True,
                "failure_reason_id": "KETTLE_PLACEMENT_MISALIGNED",
                "recovery_language_id": "REGRASP_KETTLE_AND_CENTER_ON_PLATE",
                "provider": "deepseek",
                "evidence": "kettle is still off-center",
            },
        ]
        detector.drain_intervention_events.side_effect = [
            [{"source": "vlac", "kind": "negative_progress", "reason": "stalled"}],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        ]
        detector.get_recovery_completion_status.return_value = {"confirmed": False}
        action_calls = []
        recovery_tasks = []
        sleep_count = 0

        def predict(*, policy, task, **kwargs):
            action_calls.append(policy)
            recovery_tasks.append(task)
            return {"joint.pos": 1.0}

        def schedule_manual_steps(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 1:
                events["recovery_language_choice"] = {
                    "choice": 1,
                    "failure_reason_id": "KETTLE_GRASP_FAILED",
                    "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
                    "recovery_language": (
                        "Align the gripper above the kettle, grasp the kettle, "
                        "and place it at the center of the green plate."
                    ),
                    "provider": "human",
                }
            elif sleep_count == 2:
                events["request_recovery"] = True
            elif sleep_count == 6:
                events["recovery_language_choice"] = {
                    "choice": 3,
                    "failure_reason_id": "KETTLE_PLACEMENT_MISALIGNED",
                    "recovery_language_id": "REGRASP_KETTLE_AND_CENTER_ON_PLATE",
                    "recovery_language": (
                        "Regrasp the kettle and place it at the center of the green plate."
                    ),
                    "provider": "human",
                }
            elif sleep_count == 7:
                events["request_recovery"] = True
            elif sleep_count == 8:
                events["exit_early"] = True

        sync_executor = Mock()
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=schedule_manual_steps):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=False,
                recovery_attempt_timeout_s=1e-6,
                recovery_progress_grace_s=100.0,
                recovery_timeout_completion_wait_s=1e-6,
                recovery_max_replans=1,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(
            action_calls,
            [policy, policy, recovery_policy, recovery_policy, recovery_policy],
        )
        self.assertEqual(monitor.request_analysis.call_count, 2)
        self.assertEqual(monitor.poll_result.call_count, 2)
        self.assertIn("Align the gripper above the kettle", recovery_tasks[2])
        self.assertIn("Regrasp the kettle", recovery_tasks[4])

    def test_invalid_initial_vlm_result_uses_original_task_fallback(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 91
        monitor.poll_result.return_value = {
            "ok": True,
            "failure_detected": False,
            "failure_reason_id": "UNCERTAIN_FAILURE",
            "recovery_language_id": None,
            "provider": "deepseek",
            "evidence": "uncertain scene",
        }
        detector.drain_intervention_events.return_value = []
        detector.get_recovery_completion_status.return_value = {"confirmed": False}
        tasks = []

        def predict(*, policy, task, **kwargs):
            tasks.append(task)
            return {"joint.pos": 1.0}

        def stop_after_recovery(*args, **kwargs):
            events["exit_early"] = True

        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=stop_after_recovery):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=True,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=Mock(),
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(tasks, ["place the kettle"])
        self.assertEqual(monitor.request_analysis.call_count, 1)
        self.assertEqual(monitor.poll_result.call_count, 1)

    def test_recovery_policy_inference_error_holds_arms_instead_of_crashing(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": False,
            "return_to_original": False,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.robot_type = "test"
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "qwen"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 5
        monitor.poll_result.return_value = {
            "ok": True,
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "qwen",
            "evidence": "The kettle is beside the plate.",
        }
        detector.drain_intervention_events.return_value = [
            {"source": "vlac", "kind": "negative_progress", "reason": "stalled"}
        ]
        sync_executor = Mock()

        def stop_after_hold(*args, **kwargs):
            events["exit_early"] = True

        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(
                 loop, "_predict_policy_action_with_acp_inference",
                 side_effect=RuntimeError("synthetic recovery inference error"),
             ), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=stop_after_hold):
            loop.record_loop(
                robot=robot, events=events, fps=30, dataset=dataset,
                policy=policy, preprocessor=Mock(), postprocessor=Mock(),
                recovery_execution_enabled=True, recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(), recovery_postprocessor=Mock(),
                control_time_s=5, teleop=teleop, policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector, recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(monitor.request_analysis.call_count, 1)
        self.assertEqual(robot.get_observation.call_count, 2)
        self.assertGreaterEqual(sync_executor.send_hold_action.call_count, 1)

    def test_r_retries_recovery_from_human_required(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
            "recovery_language_choice": None,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.side_effect = [101, 102]
        monitor.poll_result.return_value = {
            "ok": True,
            "failure_reason_id": "KETTLE_GRASP_FAILED",
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "deepseek",
            "evidence": "kettle remains beside the plate",
        }
        detector.drain_intervention_events.return_value = []
        detector.get_recovery_completion_status.return_value = {"confirmed": False}
        predict = Mock(side_effect=[
            RuntimeError("first recovery inference fails"),
            {"joint.pos": 1.0},
        ])
        sleep_count = 0

        def schedule_retry(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 1:
                events["request_recovery"] = True
            elif sleep_count == 2:
                events["exit_early"] = True

        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=schedule_retry):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_language_auto_select=True,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=Mock(),
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(monitor.request_analysis.call_count, 2)
        self.assertEqual(monitor.poll_result.call_count, 2)
        self.assertEqual(predict.call_count, 2)

    def test_tracking_lost_only_warns_and_keeps_original_policy_running(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": False,
            "return_to_original": False,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {"head": np.zeros((8, 10, 3), dtype=np.uint8)}
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy = Mock()
        policy.config.device = "cpu"
        monitor = Mock()
        monitor.config.provider = "qwen"
        monitor.config.request_timeout_s = 90.0
        monitor.update.return_value = 13
        detector.drain_intervention_events.return_value = [
            {
                "source": "sam2",
                "kind": "placement_tracking_lost",
                "persistent": True,
                "reason": "persistent localization loss",
            }
        ]
        action_calls = []

        def predict(*, policy, **kwargs):
            action_calls.append(policy)
            return {"joint.pos": 1.0}

        def stop_after_one_action(*args, **kwargs):
            events["exit_early"] = True

        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=stop_after_one_action):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                control_time_s=5,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(action_calls, [policy])
        self.assertEqual(monitor.update.call_count, 1)
        self.assertEqual(monitor.poll_result.call_count, 0)

    def test_p_has_priority_over_stale_r_and_same_tick_detector_event(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": False,
            "return_to_original": False,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {"head": np.zeros((8, 10, 3), dtype=np.uint8), "joint.pos": 0.3}
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy = Mock()
        policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        recovery_policy = Mock()
        recovery_policy.config.device = "cpu"
        monitor = Mock()
        monitor.config.provider = "qwen"
        monitor.config.request_timeout_s = 90.0
        monitor.request_analysis.return_value = 11
        monitor.poll_result.return_value = None

        detector.drain_intervention_events.side_effect = [
            [{"source": "vlac", "kind": "negative_progress", "reason": "stalled"}],
            [],
            [],
            [],
        ]

        def detector_update(*args, **kwargs):
            if detector.update.call_count == 1:
                events["return_to_original"] = True
                events["request_recovery"] = True
            elif detector.update.call_count >= 3:
                events["exit_early"] = True

        detector.update.side_effect = detector_update
        action_calls = []
        sleep_count = 0

        def predict(*, policy, **kwargs):
            action_calls.append(policy)
            return {"joint.pos": 1.0}

        def stop_after_original_action(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 2:
                events["exit_early"] = True

        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=stop_after_original_action):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=Mock(),
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(action_calls, [policy, policy])
        self.assertEqual(monitor.request_analysis.call_count, 0)

    def test_p_holds_then_original_policy_resumes_after_recovery(self):
        from lerobot.scripts import recording_loop as loop

        events = {
            "exit_early": False,
            "toggle_intervention": False,
            "request_recovery": True,
            "return_to_original": False,
        }
        robot, detector = Mock(), Mock()
        robot.action_features = {"joint.pos": float}
        robot.get_observation.return_value = {
            "head": np.zeros((8, 10, 3), dtype=np.uint8),
            "joint.pos": 0.3,
        }
        dataset = Mock(fps=30, features={"action": {"names": ["joint.pos"]}})
        policy, recovery_policy = Mock(), Mock()
        policy.config.device = recovery_policy.config.device = "cpu"
        teleop = Mock()
        teleop.action_features = {"joint.pos": float}
        teleop.get_action.return_value = {"joint.pos": 0.4}
        monitor = Mock()
        monitor.config.provider = "deepseek"
        monitor.config.request_timeout_s = 30.0
        monitor.request_analysis.return_value = 23
        monitor.poll_result.return_value = {
            "ok": True,
            "recovery_language_id": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
            "provider": "deepseek",
            "evidence": "The kettle is not centered on the plate.",
        }
        detector.drain_intervention_events.return_value = []
        action_calls = []
        sleep_count = 0

        def predict(*, policy, **kwargs):
            action_calls.append(policy)
            return {"joint.pos": 1.0}

        def schedule_keypress(*args, **kwargs):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 1:
                events["return_to_original"] = True
            elif sleep_count == 3:
                events["exit_early"] = True

        sync_executor = Mock()
        with patch.object(loop, "build_dataset_frame", return_value={}), \
             patch.object(loop, "_predict_policy_action_with_acp_inference", side_effect=predict), \
             patch.object(loop, "make_robot_action", side_effect=lambda action, features: action), \
             patch.object(loop, "precise_sleep", side_effect=schedule_keypress):
            loop.record_loop(
                robot=robot,
                events=events,
                fps=30,
                dataset=dataset,
                policy=policy,
                preprocessor=Mock(),
                postprocessor=Mock(),
                recovery_execution_enabled=True,
                recovery_policy=recovery_policy,
                recovery_preprocessor=Mock(),
                recovery_postprocessor=Mock(),
                control_time_s=5,
                teleop=teleop,
                policy_sync_executor=sync_executor,
                teleop_action_processor=lambda x: x[0],
                robot_action_processor=lambda x: x[0],
                robot_observation_processor=lambda x: x,
                vlac_detector=detector,
                recovery_vlm_monitor=monitor,
                single_task="place the kettle",
            )

        self.assertEqual(action_calls, [recovery_policy, policy])
        self.assertGreaterEqual(sync_executor.send_hold_action.call_count, 2)
        self.assertEqual(monitor.request_analysis.call_count, 1)


class WindowDetectorTest(unittest.TestCase):
    def setUp(self):
        self.detector = VLACInterventionDetector(VLACInterventionConfig(log_scores=False, decision_mode="window"), "task")
        self.detector.begin_episode()
        self.warning_patch = patch(LOGGER + ".LOGGER.warning")
        self.warning = self.warning_patch.start()
        self.addCleanup(self.warning_patch.stop)

    def feed(self, score, timestamp, *, now=None, **kwargs):
        self.detector._results.put({
            "generation": self.detector._generation, "sample_id": timestamp,
            "timestamp": timestamp, "pair_start": timestamp - 1,
            "score": score, "type": "score", **kwargs,
        })
        self.detector.poll_results(timestamp if now is None else now)

    def alerts(self):
        messages = [call.args[0] % call.args[1:] for call in self.warning.call_args_list]
        return [message for message in messages if "需要人工干预" in message]

    def test_zero_between_negatives_does_not_erase_evidence(self):
        self.feed(-8, 1)
        self.feed(0, 2)
        self.assertEqual(len(self.alerts()), 0)
        self.feed(-8, 3)
        self.assertEqual(len(self.alerts()), 1)
        self.assertIn("窗口总分=-16.00", self.alerts()[0])
        self.assertEqual(self.detector._negative_streak, 1)

    def test_positive_progress_offsets_negative_evidence(self):
        for timestamp, score in enumerate([-8, 20, -8, 0], 1):
            self.feed(score, timestamp)
        self.assertEqual(len(self.alerts()), 0)

    def test_threshold_equality_and_cooldown_do_not_pause_scoring(self):
        self.detector.config.alert_cooldown_s = 3
        for timestamp, score in enumerate([-5, 0, -5, 0, -5, 0], 1):
            self.feed(score, timestamp)
        self.assertEqual(len(self.alerts()), 2)  # t=3 and t=6
        self.assertEqual(self.detector._last_score_t, 6)

    def test_window_is_in_seconds_not_result_count(self):
        self.feed(-8, 1)
        self.feed(-8, 5)  # t=1 lies on the expired edge of (1, 5].
        self.assertEqual(len(self.alerts()), 0)
        self.feed(-8, 6)
        self.assertEqual(len(self.alerts()), 1)

    def test_invalid_or_stale_result_clears_history(self):
        self.feed(-8, 1)
        self.feed(0, 2, type="invalid", error="bad response")
        self.feed(-8, 3)
        self.assertEqual(len(self.alerts()), 0)
        self.feed(-8, 4, now=10)  # A delayed response cannot become supporting evidence.
        self.feed(-8, 11)
        self.assertEqual(len(self.alerts()), 0)

    def test_episode_and_control_changes_clear_history(self):
        self.feed(-8, 1)
        old_generation = self.detector._generation
        self.detector.begin_episode()
        self.feed(-8, 2, generation=old_generation)
        self.feed(-8, 3)
        self.assertEqual(len(self.alerts()), 0)
        self.detector._active = True
        self.detector.update({}, policy_active=False)
        self.assertEqual(len(self.detector._score_history), 0)

    def test_repeated_response_cannot_count_as_second_negative(self):
        self.feed(-8, 1)
        self.feed(-8, 1)
        self.assertEqual(len(self.detector._score_history), 1)
        self.assertEqual(len(self.alerts()), 0)

    def test_neutral_and_single_negative_sequences_do_not_alert(self):
        for timestamp, score in enumerate([0, 0, -20, 0, 0, 0, 0], 1):
            self.feed(score, timestamp)
        self.assertEqual(len(self.alerts()), 0)

    def test_alternating_negatives_alert_but_historical_negatives_expire(self):
        for timestamp, score in enumerate([-8, 0, -8, 0, 0, 0, 0, -8], 1):
            self.feed(score, timestamp)
        self.assertEqual(len(self.alerts()), 1)
        self.assertEqual(list(self.detector._score_history), [(5, 0), (6, 0), (7, 0), (8, -8)])


if __name__ == "__main__":
    unittest.main()
