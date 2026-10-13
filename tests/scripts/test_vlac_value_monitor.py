"""Temporal value decisions and recording-process integration without hardware."""

import logging
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from lerobot.scripts.vlac_intervention_detector import VLACInterventionConfig, VLACInterventionDetector
from lerobot.scripts.vlac_value_monitor import ValueMonitor


LOGGER = "lerobot.scripts.vlac_intervention_detector"


class ValueMonitorTest(unittest.TestCase):
    def setUp(self):
        self.monitor = ValueMonitor(VLACInterventionConfig())

    def feed(self, timestamp, value=30, goal="fail", anomaly="unknown"):
        return self.monitor.update({"timestamp": timestamp, "value": value, "goal": goal, "anomaly": anomaly})

    def test_short_pause_and_continued_progress_allow_retries(self):
        for timestamp in range(50):
            value = 10 + 2 * max(0, timestamp - 12)
            self.assertFalse(self.feed(timestamp, value).reasons)

    def test_stall_requires_full_window_and_confirmation(self):
        for timestamp in range(24):
            self.assertFalse(self.feed(timestamp).reasons)
        decision = self.feed(24)
        self.assertEqual(decision.reasons[0][0], "stalled")

    def test_recent_recovery_cancels_pending_stall(self):
        for timestamp in range(23):
            self.feed(timestamp)
        for timestamp in range(23, 40):
            self.assertFalse(self.feed(timestamp, 50).reasons)

    def test_spike_does_not_hide_prolonged_stagnation(self):
        decisions = [self.feed(timestamp, 99 if timestamp == 20 else 30) for timestamp in range(26)]
        self.assertTrue(any(reason[0] == "stalled" for decision in decisions for reason in decision.reasons))

    def test_near_goal_plateau_uses_full_stall_window(self):
        for timestamp in range(24):
            self.assertFalse(self.feed(timestamp, 85).reasons)
        self.assertEqual(self.feed(24, 85).reasons[0][0], "stalled")

    def test_goal_pass_alone_cannot_override_low_value(self):
        for timestamp in range(24):
            self.assertFalse(self.feed(timestamp, 85, "pass").reasons)
        self.assertEqual(self.feed(24, 85, "pass").reasons[0][0], "stalled")

    def test_failed_unknown_or_missing_goal_cannot_veto_high_value(self):
        for goal in ("fail", "unknown", None, "malformed"):
            with self.subTest(goal=goal):
                self.monitor.reset()
                for timestamp in range(61):
                    result = {"timestamp": timestamp, "value": 99}
                    if goal is not None:
                        result["goal"] = goal
                    decision = self.monitor.update(result)
                    self.assertFalse(decision.reasons)
                self.assertEqual(decision.state, "likely_complete")

    def test_unknown_goal_does_not_erase_stall_evidence(self):
        for timestamp in range(24):
            self.assertFalse(self.feed(timestamp, goal="unknown").reasons)
        self.assertEqual(self.feed(24, goal="unknown").reasons[0][0], "stalled")

    def test_high_value_requires_duration_and_distinct_samples(self):
        for timestamp in range(5):
            self.assertNotEqual(self.feed(timestamp, 95).state, "likely_complete")
        self.assertEqual(self.feed(4, 95).state, "ignored")
        self.assertEqual(self.feed(5, 95).state, "likely_complete")
        self.monitor.reset()
        self.feed(0, 99)
        self.feed(1, 99)
        self.feed(2, 99)
        self.assertEqual(self.feed(5, 99).state, "confirming_high_value")
        self.assertEqual(self.feed(6, 99).state, "likely_complete")

    def test_adjustment_progress_resets_grace_and_can_complete(self):
        for timestamp in range(16):
            self.assertFalse(self.feed(timestamp, 85).reasons)
        for timestamp in range(16, 27):
            self.assertFalse(self.feed(timestamp, 91).reasons)
        for timestamp in range(27, 34):
            decision = self.feed(timestamp, 99, "pass")
            self.assertFalse(decision.reasons)
        self.assertEqual(decision.state, "likely_complete")

    def test_success_hold_does_not_stall_and_loss_is_rechecked(self):
        for timestamp in range(61):
            decision = self.feed(timestamp, 99, "pass")
            self.assertFalse(decision.reasons)
        self.assertEqual(decision.state, "likely_complete")
        self.assertFalse(self.feed(61, 99, "fail").reasons)
        for timestamp in range(62, 67):
            self.assertFalse(self.feed(timestamp, 99, "pass").reasons)
        for timestamp in range(67, 90):
            self.assertFalse(self.feed(timestamp, 85, "fail").reasons)
        decision = self.feed(90, 85, "fail")
        self.assertEqual(decision.reasons[0][0], "stalled")

    def test_unknown_and_missing_time_cannot_accumulate_evidence(self):
        for bad in ({"value": None}, {"value": float("nan")}, {"value": True}):
            with self.subTest(bad=bad):
                self.monitor.reset()
                for timestamp in range(24):
                    self.feed(timestamp)
                decision = self.monitor.update({"timestamp": 24, "value": 30, "goal": "fail", **bad})
                self.assertTrue(decision.state.startswith("unknown"))
                for timestamp in range(25, 49):
                    self.assertFalse(self.feed(timestamp).reasons)
                self.assertEqual(self.feed(49).reasons[0][0], "stalled")
        self.monitor.reset()
        for timestamp in range(24):
            self.feed(timestamp)
        self.assertFalse(self.feed(40).reasons)
        self.assertEqual(len(self.monitor.history), 1)

    def test_duplicates_do_not_supply_confirmation(self):
        for timestamp in range(24):
            self.feed(timestamp)
        for _ in range(10):
            self.assertEqual(self.feed(23).state, "ignored")
        self.assertEqual(self.feed(24).reasons[0][0], "stalled")

    def test_old_anomaly_field_does_not_add_non_value_alerts(self):
        self.monitor.config.visual_anomaly_enabled = True
        for timestamp in range(30):
            self.assertFalse(self.feed(timestamp, 99, anomaly="pass").reasons)


class ValueDetectorTest(unittest.TestCase):
    def setUp(self):
        self.detector = VLACInterventionDetector(VLACInterventionConfig(log_scores=False), "generic task")
        self.detector.begin_episode()

    def feed(self, timestamp, **kwargs):
        result = {"generation": self.detector._generation, "timestamp": timestamp,
                  "type": "value", "value": 30, "goal": "fail", **kwargs}
        self.detector._results.put(result)
        self.detector.poll_results(timestamp)

    def test_cooldown_keeps_evaluating_and_limits_repeat_alerts(self):
        with patch(LOGGER + ".LOGGER.warning") as warning:
            for timestamp in range(25):
                self.feed(timestamp)
            self.assertEqual(warning.call_count, 1)
            self.assertIn("需要人工干预", warning.call_args.args[0])
            for timestamp in range(25, 34):
                self.feed(timestamp)
            self.assertEqual(warning.call_count, 1)
            self.feed(34)
            self.assertEqual(warning.call_count, 2)
            self.assertEqual(self.detector._value_monitor.last_timestamp, 34)

    def test_high_value_logs_uncertainty_and_does_not_print_goal_failure(self):
        self.detector.config.log_scores = True
        with self.assertLogs(LOGGER, logging.INFO) as logs:
            for timestamp in range(30):
                self.feed(timestamp, value=99, goal="fail")
        output = "\n".join(logs.output)
        self.assertIn("疑似完成", output)
        self.assertIn("尚未核验最终结果正确性", output)
        self.assertNotIn("需要人工干预", output)
        self.assertNotIn("goal=", output)

    def test_episode_manual_control_and_expiration_clear_value_evidence(self):
        for timestamp in range(24):
            self.feed(timestamp)
        self.detector._active = True
        self.detector.update({}, policy_active=False)
        self.assertIsNone(self.detector._value_monitor.started)
        self.feed(24)
        generation = self.detector._generation
        self.detector.begin_episode()
        self.feed(25, generation=generation)
        self.assertIsNone(self.detector._value_monitor.started)
        self.feed(26)
        self.detector._results.put({"generation": self.detector._generation, "timestamp": 27, "type": "value"})
        with self.assertLogs(LOGGER, logging.WARNING):
            self.detector.poll_results(40)
        self.assertIsNone(self.detector._value_monitor.started)

    def test_new_cli_parameters_and_validation(self):
        import draccus
        from lerobot.scripts.lerobot_human_inloop_record import HumanInloopRecordConfig

        cfg = draccus.parse(HumanInloopRecordConfig, args=[
            "--robot.type=piper_follower", "--robot.port=FAKE", "--teleop.type=piper_leader",
            "--teleop.port=FAKE", "--dataset.repo_id=local/test", "--dataset.single_task=generic task",
            "--vlac.enable=true", "--vlac.decision_mode=value", "--vlac.stall_window_s=30",
            "--vlac.value_high_threshold=93", "--vlac.value_high_confirm_s=4",
            "--vlac.goal_adjustment_s=20", "--vlac.goal_image=/tmp/goal.png",
        ])
        self.assertEqual(cfg.vlac.decision_mode, "value")
        self.assertEqual(cfg.vlac.stall_window_s, 30)
        self.assertEqual(cfg.vlac.goal_adjustment_s, 20)
        self.assertEqual(cfg.vlac.goal_image, "/tmp/goal.png")
        self.assertEqual(cfg.vlac.value_high_threshold, 93)
        self.assertEqual(cfg.vlac.value_high_confirm_s, 4)
        legacy = VLACInterventionConfig(goal_success_value=92, goal_confirm_s=5)
        self.assertEqual(legacy.value_high_threshold, 92)
        self.assertEqual(legacy.value_high_confirm_s, 5)
        for kwargs in ({"reference_frames": 0}, {"value_smoothing_samples": 2},
                       {"value_high_threshold": 101}, {"goal_success_value": float("nan")},
                       {"value_high_confirm_s": 0}, {"goal_success_value": 92, "value_high_threshold": 93},
                       {"stall_window_s": 4}, {"startup_grace_s": 0}, {"value_confirm_samples": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                VLACInterventionConfig(**kwargs)


VALUE_WORKER = '''import json, sys
cfg = json.loads(sys.stdin.readline())
print(json.dumps({'type': 'ready', 'reference_frames': 6,
                  'protocol_version': 2 if cfg['task'] == 'old_worker' else 3,
                  'decision_mode': 'value'}), flush=True)
for line in sys.stdin:
    job = json.loads(line)
    result = {key: job[key] for key in ('generation', 'sample_id', 'timestamp', 'pair_start')}
    print(json.dumps(dict(result, type='value', value=99)), flush=True)
'''


class ValueProcessTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "tools").mkdir()
        (root / "tools/vlac_online_worker.py").write_text(VALUE_WORKER)
        self.detector = VLACInterventionDetector(VLACInterventionConfig(
            python_executable=sys.executable, vlac_root=str(root), sample_interval_s=0.001,
            log_scores=False,
        ), "task")
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.detector.close)

    def test_value_worker_protocol_and_background_result(self):
        self.detector.start()
        self.detector.begin_episode()
        now = time.monotonic()
        frame = np.zeros((8, 10, 3), dtype=np.uint8)
        self.detector.submit(frame, now - 0.01)
        self.detector.submit(frame, now)
        result = self.detector._results.get(timeout=5)
        self.assertEqual(result["value"], 99)
        self.assertNotIn("goal", result)

    def test_old_worker_fails_before_robot_start(self):
        self.detector.task = "old_worker"
        with self.assertRaisesRegex(RuntimeError, "protocol v3"):
            self.detector.start()
        self.assertIsNotNone(self.detector._process.poll())


if __name__ == "__main__":
    unittest.main()
