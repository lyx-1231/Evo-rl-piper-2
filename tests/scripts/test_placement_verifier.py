"""Center-only placement decisions, isolated IPC and VLAC event integration."""

from pathlib import Path
import logging
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from lerobot.scripts.placement_verifier import PlacementConfig, PlacementMonitor, PlacementVerifier
from lerobot.scripts.vlac_intervention_detector import VLACInterventionConfig, VLACInterventionDetector


def evidence(timestamp, distance=20, **kwargs):
    return dict(timestamp=timestamp, verify=True, base_center=[100 + distance, 100],
                target_center=[100, 100], verdict="ignored_by_client", reason="test", **kwargs)


class PlacementMonitorTest(unittest.TestCase):
    def setUp(self):
        self.monitor = PlacementMonitor(PlacementConfig(distance_metric="pixel"))
        self.monitor.trigger(0)

    def test_no_judgment_without_trigger(self):
        self.monitor.reset()
        self.assertEqual(self.monitor.update(evidence(10)), "preparing")

    def test_success_requires_distinct_frames_and_duration(self):
        self.assertEqual(self.monitor.update(evidence(0, 5)), "verifying")
        self.assertEqual(self.monitor.update(evidence(1, 5)), "verifying")
        self.assertEqual(self.monitor.update(evidence(1, 5)), "ignored")
        self.assertEqual(self.monitor.update(evidence(2, 5)), "success")

    def test_threshold_is_inclusive_and_distance_is_recomputed(self):
        for timestamp in range(3):
            result = dict(evidence(timestamp, 12), verdict="fail", distance_px=999,
                          containment_margin=-100, center_offset=999)
            state = self.monitor.update(result)
        self.assertEqual(state, "success")
        self.assertEqual(result["distance_px"], 12)

    def test_motion_and_improvement_do_not_override_distance(self):
        for timestamp in range(4):
            state = self.monitor.update(evidence(timestamp, 40 - timestamp * 2))
        self.assertEqual(state, "fail")

    def test_failure_waits_for_grace(self):
        for timestamp in range(3):
            self.assertNotEqual(self.monitor.update(evidence(timestamp)), "fail")
        self.assertEqual(self.monitor.update(evidence(3)), "fail")

    def test_loss_clears_confirmation_then_alerts_and_can_recover(self):
        self.monitor.update(evidence(0, 5))
        self.assertEqual(self.monitor.update(dict(evidence(1), base_center=[])), "reacquiring")
        self.assertEqual(self.monitor.check_timeout(3), "tracking_lost")
        for timestamp in range(4, 7):
            state = self.monitor.update(evidence(timestamp, 5))
        self.assertEqual(state, "success")

    def test_stale_and_pretrigger_evidence_cannot_confirm(self):
        self.monitor.update(evidence(0, 5))
        self.monitor.update(evidence(1, 5))
        self.assertEqual(self.monitor.update(evidence(8, 5)), "verifying")
        self.monitor.reset()
        self.monitor.trigger(10)
        self.assertEqual(self.monitor.update(evidence(9, 5)), "reacquiring")
        self.assertEqual(self.monitor.update(dict(evidence(11), verify=False)), "reacquiring")

    def test_invalid_coordinates_never_become_success(self):
        for value in ([], [float("nan"), 100], [100, float("inf")], "bad"):
            self.monitor.reset()
            self.monitor.trigger(0)
            self.assertEqual(self.monitor.update(dict(evidence(1), base_center=value)), "reacquiring")


class RelativePlacementMonitorTest(unittest.TestCase):
    def setUp(self):
        self.cfg = PlacementConfig()
        self.assertEqual(self.cfg.distance_metric, "relative")
        self.assertAlmostEqual(self.cfg.center_distance_ratio_threshold, 0.38)
        self.monitor = PlacementMonitor(self.cfg)
        self.monitor.trigger(0)

    def _rel_evidence(self, timestamp, dx_px, dy_px=0.0, axes=(50.0, 30.0)):
        return dict(
            timestamp=timestamp,
            verify=True,
            base_center=[100.0 + dx_px, 100.0 + dy_px],
            target_center=[100.0, 100.0],
            target_axes=list(axes),
            target_rotation=[[1.0, 0.0], [0.0, 1.0]],
            verdict="ignored_by_client",
            reason="test",
        )

    def test_anisotropic_ellipse_relative_threshold_is_perspective_invariant(self):
        # dx=15px on semi-axis 50px -> distance_rel = 0.30 <= 0.33 -> success (even though 15px > 12px!)
        for ts in range(3):
            res = self._rel_evidence(ts, dx_px=15.0, dy_px=0.0, axes=(50.0, 30.0))
            state = self.monitor.update(res)
        self.assertEqual(state, "success")
        self.assertAlmostEqual(res["distance_rel"], 0.30, places=5)
        self.assertAlmostEqual(res["distance_px"], 15.0, places=5)

        # dy=12px on minor semi-axis 30px -> distance_rel = 12/30 = 0.40 > 0.38 -> fail
        self.monitor.reset()
        self.monitor.trigger(0)
        for ts in range(4):
            res = self._rel_evidence(ts, dx_px=0.0, dy_px=12.0, axes=(50.0, 30.0))
            state = self.monitor.update(res)
        self.assertEqual(state, "fail")
        self.assertAlmostEqual(res["distance_rel"], 12.0 / 30.0, places=5)

    def test_missing_target_axes_in_relative_mode_reacquires(self):
        self.assertEqual(self.monitor.update(evidence(1, distance=0)), "reacquiring")


WORKER = '''import base64, json, sys
config = json.loads(sys.stdin.readline())
print(json.dumps(dict(type='ready', protocol_version=2, decision_method='center_distance')), flush=True)
for line in sys.stdin:
    job = json.loads(line)
    rgb = base64.b64decode(job['frame']['data'])
    result = {key: job[key] for key in ('generation', 'sample_id', 'timestamp', 'verify')}
    result.update(type='placement', verdict='success', base_center=[100, 100], target_center=[100, 100],
                  reason='test', rgb_first=list(rgb[:3]), episode_id=job['episode_id'],
                  preserve_target=job['preserve_target'])
    print(json.dumps(result), flush=True)
'''


class PlacementProcessTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        worker = root / "worker.py"
        worker.write_text(WORKER)
        config = PlacementConfig(python_executable=sys.executable, grounded_sam_root=str(root),
                                 worker_path=str(worker), distance_metric="pixel",
                                 sample_interval_s=.01, debug_dir="", log_results=False)
        self.verifier = PlacementVerifier(config, str(root))
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.verifier.close)

    def test_background_worker_preserves_rgb_and_prepares_before_trigger(self):
        self.verifier.start()
        frame = np.zeros((8, 10, 3), np.uint8)
        frame[0, 0] = [250, 20, 5]
        self.verifier.update(frame, time.monotonic())
        frame[:] = 0
        result = self.verifier._results.get(timeout=5)
        self.assertEqual(result["rgb_first"], [250, 20, 5])
        self.assertFalse(result["verify"])
        self.verifier.reset(2, preserve_target=True)
        self.verifier.trigger(time.monotonic())
        self.verifier.update(frame, time.monotonic())
        result = self.verifier._results.get(timeout=5)
        self.assertTrue(result["verify"])
        self.assertTrue(result["preserve_target"])

    def test_episode_id_prevents_anchor_leaking_after_dropped_reset_job(self):
        self.verifier.reset(1)
        episode = self.verifier._episode_id
        self.verifier.reset(2, preserve_target=True)
        self.assertEqual(self.verifier._episode_id, episode)
        self.verifier.reset(3)
        self.verifier.reset(4, preserve_target=True)
        self.assertGreater(self.verifier._episode_id, episode)

    def test_old_generation_and_stale_results_do_not_confirm(self):
        self.verifier.reset(2)
        self.verifier.trigger(10)
        self.verifier._results.put(evidence(10, 0, generation=1))
        self.verifier._results.put(evidence(10, 0, generation=2))
        with patch("lerobot.scripts.placement_verifier.LOGGER.warning"):
            self.verifier.poll_results(20)
        self.assertEqual(self.verifier.monitor.state, "tracking_lost")
        self.assertFalse(self.verifier.monitor.history)

    def test_failure_cooldown_and_recovery(self):
        self.verifier.trigger(0)
        with patch("lerobot.scripts.placement_verifier.LOGGER.warning") as warning:
            for timestamp in range(9):
                self.verifier._results.put(evidence(timestamp, generation=0))
                self.verifier.poll_results(timestamp)
            self.assertEqual(warning.call_count, 2)
            for timestamp in range(9, 13):
                self.verifier._results.put(evidence(timestamp, 0, generation=0))
                self.verifier.poll_results(timestamp)
            self.assertEqual(self.verifier.monitor.state, "success")

    def test_no_response_warns_without_calling_placement_a_failure(self):
        self.verifier.trigger(0)
        with patch("lerobot.scripts.placement_verifier.LOGGER.warning") as warning:
            self.verifier.poll_results(2)
            warning.assert_not_called()
            self.verifier.poll_results(3)
            self.assertIn("跟踪告警", warning.call_args.args[0])
            self.assertIn("继续观察", warning.call_args.args[0])
            self.assertNotIn("需要人工干预", warning.call_args.args[0])


class PlacementVLACIntegrationTest(unittest.TestCase):
    def setUp(self):
        config = VLACInterventionConfig(enable=True, placement=PlacementConfig(enable=True))
        self.detector = VLACInterventionDetector(config, "generic placement task")
        self.detector._placement = Mock()
        self.detector.begin_episode()

    def test_high_value_triggers_structured_event(self):
        for timestamp in range(7):
            self.detector._results.put(dict(type="value", timestamp=timestamp, value=99,
                                            generation=self.detector._generation))
            self.detector.poll_results(timestamp)
        self.assertEqual(self.detector._placement.trigger.call_args.args, (6,))

    def test_shared_frames_and_manual_transition_preserve_episode_anchor(self):
        frame = np.zeros((8, 10, 3), np.uint8)
        self.detector.update({"head": frame}, policy_active=True)
        self.assertIs(self.detector._placement.update.call_args.args[0], frame)
        self.detector.update({"head": frame}, policy_active=False)
        self.detector._placement.reset.assert_called_with(self.detector._generation, preserve_target=True)
        self.detector.end_episode()
        self.detector._placement.reset.assert_called_with(self.detector._generation, preserve_target=False)

    def test_initial_manual_frames_prepare_centers_without_vlac_inference(self):
        frame = np.zeros((8, 10, 3), np.uint8)
        with patch.object(self.detector, "submit") as submit:
            self.detector.update({"head": frame}, policy_active=False)
        self.detector._placement.update.assert_called_once()
        submit.assert_not_called()

    def test_vlac_failure_does_not_stop_placement_tracking(self):
        self.detector._failure = "test failure"
        with patch("lerobot.scripts.vlac_intervention_detector.LOGGER.error"):
            self.detector.update({"head": np.zeros((8, 10, 3), np.uint8)}, policy_active=True)
        self.detector._placement.update.assert_called_once()

    def test_continuous_sam2_failure_emits_one_intervention(self):
        class FakePlacement:
            def __init__(self):
                self.monitor = SimpleNamespace(state="verifying")

            def update(self, frame, now):
                self.monitor.state = "fail"

        self.detector._placement = FakePlacement()
        frame = np.zeros((8, 10, 3), np.uint8)

        self.detector.update({"head": frame}, policy_active=False)
        first = self.detector.drain_intervention_events()
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["source"], "sam2")
        self.assertEqual(first[0]["kind"], "placement_misaligned")

        self.detector.update({"head": frame}, policy_active=False)
        self.assertEqual(self.detector.drain_intervention_events(), [])

        self.detector.update(
            {"head": frame},
            policy_active=False,
        )
        # Advance the detector's clock past the placement alert cooldown without
        # changing the state, matching PlacementVerifier's repeated warning path.
        self.detector._alert_times["sam2:placement_misaligned"] = 0
        self.detector.update({"head": frame}, policy_active=False)
        repeated = self.detector.drain_intervention_events()
        self.assertEqual(repeated, [])

    def test_placement_failure_text_uses_configured_object_names(self):
        config = VLACInterventionConfig(
            enable=True,
            placement=PlacementConfig(
                enable=True,
                source_query="orange cup",
                target_query="green plate",
            ),
        )
        detector = VLACInterventionDetector(config, "generic placement task")

        class FakePlacement:
            def __init__(self):
                self.monitor = SimpleNamespace(state="verifying")

            def update(self, frame, now):
                self.monitor.state = "fail"

        detector.begin_episode()
        detector._placement = FakePlacement()
        detector.update(
            {"head": np.zeros((8, 10, 3), np.uint8)},
            policy_active=False,
        )
        event = detector.drain_intervention_events()[0]
        self.assertIn("orange cup", event["reason"])
        self.assertIn("green plate", event["reason"])
        self.assertNotIn("kettle", event["reason"])

    def test_sam2_tracking_loss_is_warning_only(self):
        with self.assertLogs("lerobot.scripts.vlac_intervention_detector", logging.WARNING) as logs:
            self.detector._queue_intervention(
                "sam2",
                "placement_tracking_lost",
                "lost localization while verifying kettle placement",
                now=1.0,
            )

        self.assertIn("跟踪持续丢失", logs.output[0])
        self.assertIn("请求 VLM 复核", logs.output[0])
        self.assertIn("不直接判定物体放置失败", logs.output[0])
        self.assertNotIn("需要人工干预", logs.output[0])
        event = self.detector.drain_intervention_events()[0]
        self.assertEqual(event["kind"], "placement_tracking_lost")
        self.assertTrue(event["persistent"])

    def test_recovery_completion_requires_vlac_and_sam2_confirmation(self):
        self.detector._recovery_segment_active = True
        self.detector._value_state = "likely_complete"
        self.detector._placement.monitor.state = "success"
        self.detector.recovery_completion_confirm_s = 2.0

        self.detector._update_recovery_completion(10.0)
        self.detector._update_recovery_completion(11.9)
        self.assertFalse(self.detector.get_recovery_completion_status()["confirmed"])

        self.detector._update_recovery_completion(12.0)
        status = self.detector.get_recovery_completion_status()
        self.assertTrue(status["confirmed"])
        self.assertTrue(status["vlac_complete"])
        self.assertTrue(status["sam2_complete"])

        self.detector._update_recovery_completion(15.0)
        self.assertTrue(self.detector.get_recovery_completion_status()["confirmed"])

    def test_returning_to_original_preserves_completion_and_placement_state(self):
        self.detector._recovery_segment_active = True
        self.detector._completion_confirmed = True
        self.detector._placement.monitor.state = "success"
        self.detector._placement.reset.reset_mock()

        self.detector.end_recovery_segment(
            preserve_placement_state=True,
            preserve_completion=True,
        )

        status = self.detector.get_recovery_completion_status()
        self.assertFalse(status["active"])
        self.assertTrue(status["confirmed"])
        self.assertTrue(status["sam2_complete"])
        self.detector._placement.reset.assert_not_called()

    def test_placement_cli_parameters_parse(self):
        import draccus
        from lerobot.scripts.lerobot_human_inloop_record import HumanInloopRecordConfig

        config = draccus.parse(HumanInloopRecordConfig, args=[
            "--robot.type=piper_follower", "--robot.port=FAKE", "--teleop.type=piper_leader",
            "--teleop.port=FAKE", "--dataset.repo_id=local/test", "--dataset.single_task=generic placement",
            "--vlac.enable=true", "--vlac.placement.enable=true", "--vlac.placement.source_query=cup",
            "--vlac.placement.target_query=saucer", "--vlac.placement.relation=center_distance",
            "--vlac.placement.distance_metric=pixel",
            "--vlac.placement.center_distance_threshold_px=15",
            "--vlac.placement.center_distance_ratio_threshold=0.35",
            "--vlac.placement.localization_timeout_s=4",
            "--vlac.placement.ring_max_seat_clearance_px=45",
            "--vlac.placement.ring_max_width_scale=1.8",
            "--vlac.placement.ring_track_max_center_jump_scale=1.4",
            "--vlac.placement.ring_track_min_iou=0.2",
        ])
        self.assertEqual(config.vlac.placement.distance_metric, "pixel")
        self.assertEqual(config.vlac.placement.center_distance_threshold_px, 15)
        self.assertAlmostEqual(config.vlac.placement.center_distance_ratio_threshold, 0.35)
        self.assertEqual(config.vlac.placement.localization_timeout_s, 4)
        self.assertEqual(config.vlac.placement.ring_max_seat_clearance_px, 45)
        self.assertEqual(config.vlac.placement.ring_max_width_scale, 1.8)
        self.assertEqual(config.vlac.placement.ring_track_max_center_jump_scale, 1.4)
        self.assertEqual(config.vlac.placement.ring_track_min_iou, 0.2)

    def test_invalid_configuration_and_legacy_parameters(self):
        for kwargs in ({"confirm_samples": 1}, {"sample_interval_s": 0}, {"source_query": ""},
                       {"distance_metric": "unknown"},
                       {"center_distance_threshold_px": float("nan")},
                       {"center_distance_ratio_threshold": 0},
                       {"center_distance_ratio_threshold": float("nan")},
                       {"localization_timeout_s": 0},
                       {"ring_max_seat_clearance_px": -1}, {"ring_max_width_scale": 1},
                       {"ring_max_area_scale": float("nan")},
                       {"ring_track_max_center_jump_scale": 1},
                       {"ring_track_min_iou": 1},
                       {"ring_track_max_aspect_change": 0},
                       {"ring_reacquire_max_prev_distance_scale": 0},
                       {"ring_reacquire_max_peg_distance_scale": 0},
                       {"ring_min_blue_fraction": 1.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PlacementConfig(**kwargs)
        self.assertEqual(PlacementConfig(relation="inside_on", center_pass_threshold=.4).relation, "inside_on")


if __name__ == "__main__":
    unittest.main()
