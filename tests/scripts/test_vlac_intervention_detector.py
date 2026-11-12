"""No hardware or VLAC dependencies required; runnable with unittest."""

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
    def test_nested_cli_options_parse_in_recording_environment(self):
        import draccus
        from lerobot.scripts.lerobot_human_inloop_record import HumanInloopRecordConfig

        cfg = draccus.parse(HumanInloopRecordConfig, args=[
            "--robot.type=piper_follower", "--robot.port=FAKE_FOLLOWER",
            "--teleop.type=piper_leader", "--teleop.port=FAKE_LEADER",
            "--dataset.repo_id=local/test", "--dataset.single_task=test",
            "--vlac.enable=true", "--vlac.sample_interval_s=0.5", "--vlac.consecutive_negative=3",
            "--vlac.decision_mode=window", "--vlac.window_s=6", "--vlac.window_negative_count=3",
            "--vlac.window_score_threshold=-12",
            '--robot.cameras={head: {type: orbbec, serial_number: CP9KB5300030, width: 640, height: 480, fps: 30, color_mode: rgb}}',
        ])
        self.assertTrue(cfg.vlac.enable)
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
        self.assertEqual([c.kwargs["policy_active"] for c in detector.update.call_args_list], [True, False, True])
        self.assertEqual(robot.get_observation.call_count, 3)
        self.assertEqual(robot.send_action.call_count, 3)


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
