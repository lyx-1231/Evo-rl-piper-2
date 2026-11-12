"""Temporal value decisions and recording-process integration without hardware."""

import logging
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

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
                  "type": "value", "value": 30, "goal": "fail",
                  "completion_stage": 2, "stage1_latched": True,
                  "stage1_events": {"left_initial_position": True,
                                    "near_and_tilted_over_cup": True,
                                    "returned_to_table": True}, **kwargs}
        self.detector._results.put(result)
        self.detector.poll_results(timestamp)

    def test_cooldown_keeps_evaluating_and_limits_repeat_alerts(self):
        with patch(LOGGER + ".LOGGER.warning") as warning:
            for timestamp in range(25):
                self.feed(timestamp)
            self.assertEqual(warning.call_count, 1)
            self.assertIn("需要人工干预", warning.call_args.args[0] % warning.call_args.args[1:])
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
        self.assertNotIn("任务已完成", output)
        self.assertNotIn("stage=", output)
        self.assertFalse(self.detector._task_completed)
        self.assertNotIn("需要人工干预", output)
        self.assertNotIn("goal=", output)

    def test_single_stage_does_not_accumulate_stage2_completion_values(self):
        self.detector._placement = Mock()
        for timestamp, value in enumerate((80, 30, 80, 30, 80)):
            self.feed(timestamp, value=value)
        self.detector._placement.trigger.assert_not_called()
        self.assertFalse(self.detector._task_completed)

    def test_single_stage_placement_waits_for_high_value_duration_and_samples(self):
        self.detector._placement = Mock()
        for timestamp in range(5):
            self.feed(timestamp, value=99)
        self.detector._placement.trigger.assert_not_called()
        self.feed(5, value=99)
        self.detector._placement.trigger.assert_called_once_with(5)

        # A low observation breaks confirmation; earlier high samples cannot
        # make the following high observations trigger verification early.
        self.feed(6, value=30)
        for timestamp in range(7, 10):
            self.feed(timestamp, value=99)
        self.detector._placement.trigger.assert_called_once_with(5)
        self.feed(10, value=99)
        self.assertEqual(self.detector._placement.trigger.call_args.args, (10,))

    def test_single_stage_near_goal_plateau_still_publishes_stall_for_qwen(self):
        self.detector._placement = Mock()
        with patch(LOGGER + ".LOGGER.warning"):
            for timestamp in range(25):
                self.feed(timestamp, value=85)
        self.detector._placement.trigger.assert_not_called()
        events = self.detector.drain_intervention_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["source"], "vlac")
        self.assertEqual(events[0]["kind"], "stalled")
        self.assertEqual(events[0]["timestamp"], 24)
        self.assertIn("长期无明显进展", events[0]["reason"])

    def test_staged_completion_requires_latched_stage1(self):
        self.detector.config.staged_completion_enabled = True
        self.detector._stage1_latched = False
        for timestamp in range(1, 7):
            self.feed(
                timestamp,
                value=99,
                completion_stage=1,
                stage1_latched=False,
            )
        self.assertFalse(self.detector._task_completed)

        for timestamp in range(7, 13):
            self.feed(
                timestamp,
                value=99,
                completion_stage=2,
                stage1_latched=False,
            )
        self.assertFalse(self.detector._task_completed)

        for timestamp in range(13, 20):
            self.feed(
                timestamp,
                value=99,
                completion_stage=2,
                stage1_latched=True,
            )
        self.assertTrue(self.detector._task_completed)

    def test_stage1_timeout_skip_and_stage2_timeout_alerts(self):
        self.detector.config.log_scores = False
        self.detector.config.staged_completion_enabled = True
        self.detector.config.stage1_step_timeout_s = 20
        self.detector.config.stage2_timeout_s = 20
        self.detector._stage1_latched = False
        with self.assertLogs(LOGGER, logging.WARNING) as logs:
            for timestamp in range(1, 5):
                self.feed(
                    timestamp,
                    value=30,
                    completion_stage=1,
                    stage1_latched=False,
                    stage1_step=1,
                    stage1_events={},
                    final_probe_value=99,
                )
            self.detector._alert_times.clear()
            for timestamp in range(5, 23):
                self.feed(
                    timestamp,
                    value=30,
                    completion_stage=1,
                    stage1_latched=False,
                    stage1_step=1,
                    stage1_events={},
                    final_probe_value=None,
                )
            self.detector._alert_times.clear()
            for timestamp in range(23, 45):
                self.feed(
                    timestamp,
                    value=30,
                    completion_stage=2,
                    stage1_latched=True,
                )
        output = "\n".join(logs.output)
        self.assertIn("疑似跳过倒水阶段", output)
        self.assertIn("Stage 1 超过阶段时限仍未完成", output)
        self.assertNotIn("Stage 2 超过阶段时限", output)

    def test_stage1_timeout_rejects_late_latch(self):
        self.detector.config.staged_completion_enabled = True
        self.detector.config.stage1_timeout_s = 20
        self.detector._stage1_latched = False
        self.feed(1, value=30, completion_stage=1, stage1_latched=False)
        with self.assertLogs(LOGGER, logging.WARNING):
            self.feed(21, value=30, completion_stage=1, stage1_latched=False)
        self.assertTrue(self.detector._stage1_timed_out)
        for timestamp in range(22, 28):
            self.feed(timestamp, value=99, completion_stage=2, stage1_latched=True)
        self.assertFalse(self.detector._task_completed)

    def test_stage2_requires_consecutive_confirmed_values(self):
        self.detector.config.staged_completion_enabled = True
        self.detector.config.stage2_completion_window_samples = 3
        self.detector.config.stage2_completion_samples = 2
        self.detector.config.stage2_completion_threshold = 85
        self.detector._stage1_latched = True
        self.detector._completion_stage = 2
        self.detector._stage2_started_at = 1.0
        for timestamp, value in ((1, 90), (2, 20)):
            self.feed(
                timestamp,
                value=value,
                completion_stage=2,
                stage1_latched=True,
            )
        self.assertFalse(self.detector._task_completed)
        self.feed(3, value=90, completion_stage=2, stage1_latched=True)
        self.assertFalse(self.detector._task_completed)
        self.feed(4, value=90, completion_stage=2, stage1_latched=True)
        self.assertTrue(self.detector._task_completed)

    def test_completed_staged_task_does_not_stall_on_static_scene(self):
        self.detector.config.staged_completion_enabled = True
        self.detector.config.stage2_completion_threshold = 60
        self.detector.config.stage2_completion_samples = 2
        self.detector._stage1_latched = True
        self.detector._completion_stage = 2
        self.detector._stage2_started_at = 1.0
        with patch(LOGGER + ".LOGGER.warning") as warning:
            for timestamp in range(1, 31):
                self.feed(
                    timestamp,
                    value=99,
                    completion_stage=2,
                    stage1_latched=True,
                )
        self.assertTrue(self.detector._task_completed)
        warning.assert_not_called()

    def test_staged_mode_reports_stall_and_regression(self):
        self.detector.config.staged_completion_enabled = True
        self.detector.config.startup_grace_s = 1
        self.detector.config.stall_window_s = 5
        self.detector.config.stall_confirm_s = 1
        self.detector.config.stall_min_samples = 3
        self.detector.config.value_trend_s = 1
        with self.assertLogs(LOGGER, logging.WARNING) as logs:
            for timestamp in range(1, 9):
                self.feed(
                    timestamp,
                    value=30,
                    stage1_value=30,
                    completion_stage=1,
                    stage1_latched=False,
                    stage1_events={},
                    final_probe_value=None,
                )
        self.assertIn("长期无明显进展", "\n".join(logs.output))

        self.detector.begin_episode()
        self.detector.config.stall_window_s = 100
        self.detector.config.stall_min_samples = 100
        with self.assertLogs(LOGGER, logging.WARNING) as logs:
            for timestamp, value in (
                (1, 70),
                (2, 70),
                (3, 70),
                (4, 70),
                (5, 20),
                (6, 20),
                (7, 20),
            ):
                self.feed(
                    timestamp,
                    value=value,
                    stage1_value=value,
                    completion_stage=1,
                    stage1_latched=False,
                    stage1_events={},
                    final_probe_value=None,
                )
        self.assertIn("进展明显回退", "\n".join(logs.output))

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

    def test_single_stage_cli_selection(self):
        import draccus
        from lerobot.scripts.lerobot_human_inloop_record import HumanInloopRecordConfig

        cfg = draccus.parse(HumanInloopRecordConfig, args=[
            "--robot.type=piper_follower", "--robot.port=FAKE",
            "--teleop.type=piper_leader", "--teleop.port=FAKE",
            "--dataset.repo_id=local/test", "--dataset.single_task=test",
            "--vlac.enable=true", "--vlac.staged_completion_enabled=false",
        ])
        self.assertFalse(cfg.vlac.staged_completion_enabled)
        self.assertFalse(VLACInterventionConfig().staged_completion_enabled)

    def test_new_cli_parameters_and_validation(self):
        import draccus
        from lerobot.scripts.lerobot_human_inloop_record import HumanInloopRecordConfig

        cfg = draccus.parse(HumanInloopRecordConfig, args=[
            "--robot.type=piper_follower", "--robot.port=FAKE", "--teleop.type=piper_leader",
            "--teleop.port=FAKE", "--dataset.repo_id=local/test", "--dataset.single_task=generic task",
            "--vlac.enable=true", "--vlac.decision_mode=value", "--vlac.stall_window_s=30",
            "--vlac.value_high_threshold=93", "--vlac.value_high_confirm_s=4",
            "--vlac.reference_mode=images",
            "--vlac.reference_image_dir=/tmp/single_refs",
            "--vlac.stage1_reference_dir=/tmp/stage1_refs",
            "--vlac.stage2_reference_dir=/tmp/stage2_refs",
            "--vlac.stage1_goal_image=/tmp/stage1_goal.png",
            "--vlac.stage2_goal_image=/tmp/stage2_goal.png",
            "--vlac.stage1_left_goal_image=/tmp/stage1_left.png",
            "--vlac.stage1_pour_goal_image=/tmp/stage1_pour.png",
            "--vlac.stage1_return_goal_image=/tmp/stage1_return.png",
            "--vlac.staged_completion_enabled=true",
            "--vlac.stage1_leave_threshold=18",
            "--vlac.stage1_pour_threshold=40",
            "--vlac.stage1_return_threshold=82",
            "--vlac.stage1_event_span_timeout_s=14",
            "--vlac.stage1_timeout_s=16",
            "--vlac.stage1_partial_timeout_s=8",
            "--vlac.stage1_step_timeout_s=15",
            "--vlac.stage2_timeout_s=18",
            "--vlac.stage2_completion_samples=4",
            "--vlac.goal_adjustment_s=20", "--vlac.goal_image=/tmp/goal.png",
        ])
        self.assertEqual(cfg.vlac.decision_mode, "value")
        self.assertEqual(cfg.vlac.stall_window_s, 30)
        self.assertEqual(cfg.vlac.goal_adjustment_s, 20)
        self.assertEqual(cfg.vlac.goal_image, "/tmp/goal.png")
        self.assertEqual(cfg.vlac.value_high_threshold, 93)
        self.assertEqual(cfg.vlac.value_high_confirm_s, 4)
        self.assertEqual(cfg.vlac.reference_mode, "images")
        self.assertEqual(cfg.vlac.reference_image_dir, "/tmp/single_refs")
        self.assertEqual(cfg.vlac.stage1_reference_dir, "/tmp/stage1_refs")
        self.assertEqual(cfg.vlac.stage2_reference_dir, "/tmp/stage2_refs")
        self.assertEqual(cfg.vlac.stage1_goal_image, "/tmp/stage1_goal.png")
        self.assertEqual(cfg.vlac.stage2_goal_image, "/tmp/stage2_goal.png")
        self.assertEqual(cfg.vlac.stage1_left_goal_image, "/tmp/stage1_left.png")
        self.assertEqual(cfg.vlac.stage1_pour_goal_image, "/tmp/stage1_pour.png")
        self.assertEqual(cfg.vlac.stage1_return_goal_image, "/tmp/stage1_return.png")
        self.assertTrue(cfg.vlac.staged_completion_enabled)
        self.assertEqual(cfg.vlac.stage1_leave_threshold, 18)
        self.assertEqual(cfg.vlac.stage1_pour_threshold, 40)
        self.assertEqual(cfg.vlac.stage1_return_threshold, 82)
        self.assertEqual(cfg.vlac.stage1_event_span_timeout_s, 14)
        self.assertEqual(cfg.vlac.stage1_timeout_s, 16)
        self.assertEqual(cfg.vlac.stage1_partial_timeout_s, 8)
        self.assertEqual(cfg.vlac.stage1_step_timeout_s, 15)
        self.assertEqual(cfg.vlac.stage2_timeout_s, 18)
        self.assertEqual(cfg.vlac.stage2_completion_samples, 4)
        legacy = VLACInterventionConfig(goal_success_value=92, goal_confirm_s=5)
        self.assertEqual(legacy.value_high_threshold, 92)
        self.assertEqual(legacy.value_high_confirm_s, 5)
        for kwargs in ({"reference_frames": 0}, {"value_smoothing_samples": 2},
                       {"value_high_threshold": 101}, {"goal_success_value": float("nan")},
                       {"value_high_confirm_s": -1}, {"goal_success_value": 92, "value_high_threshold": 93},
                       {"stall_window_s": 4}, {"startup_grace_s": 0}, {"value_confirm_samples": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                VLACInterventionConfig(**kwargs)
        for kwargs in (
            {"stage1_leave_threshold": 50, "stage1_pour_threshold": 40},
            {"stage1_reference_end_fraction": 0},
            {"stage1_confirm_samples": 0},
            {"reference_mode": "invalid"},
            {"reference_mode": "images"},
            {
                "reference_mode": "images",
                "staged_completion_enabled": True,
                "stage1_reference_dir": "/tmp/stage1",
            },
        ):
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
