"""Tests for multi-task profiles and ring-on-peg SAM2 verification."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

from lerobot.scripts.placement_verifier import PlacementConfig, PlacementMonitor, PlacementVerifier
from lerobot.scripts.recovery_vlm_monitor import RecoveryVLMConfig, RecoveryVLMMonitor, parse_vlm_json
from lerobot.scripts.vlac_intervention_detector import VLACInterventionConfig, VLACInterventionDetector
from lerobot.utils.recovery_language import (
    REASON_TO_LANGUAGE,
    RECOVERY_LANGUAGE_CHOICES,
    RECOVERY_LANGUAGES,
    build_recovery_task,
)
from lerobot.utils.task_profiles import (
    DEFAULT_TASK_PROFILE,
    apply_task_profile_to_placement_config,
    apply_task_profile_to_vlac_config,
    get_task_profile,
    list_task_profiles,
)


def _load_ring_worker_module():
    worker_path = Path(__file__).resolve().parents[2] / "scripts" / "grounded_ring_on_peg_worker.py"
    spec = importlib.util.spec_from_file_location("grounded_ring_on_peg_worker", worker_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TaskProfileRegistryTest(unittest.TestCase):
    def test_default_profile_is_kettle_and_backward_compatible(self):
        self.assertEqual(DEFAULT_TASK_PROFILE, "kettle_green_plate")
        self.assertIn("kettle_green_plate", list_task_profiles())
        self.assertIn("insert_ring_onto_peg", list_task_profiles())

        profile = get_task_profile()
        self.assertEqual(profile.profile_id, "kettle_green_plate")
        self.assertEqual(profile.recovery_languages, RECOVERY_LANGUAGES)
        self.assertEqual(profile.reason_to_language, REASON_TO_LANGUAGE)
        self.assertEqual(profile.language_choices, RECOVERY_LANGUAGE_CHOICES)
        self.assertTrue(profile.has_recovery_vocabulary())
        self.assertIsNotNone(profile.sam2_misaligned_override)

        task = build_recovery_task(
            "Put the kettle in the center of the green plate.",
            "REGRASP_KETTLE_AND_CENTER_ON_PLATE",
        )
        self.assertIn("Regrasp the kettle", task)

    def test_unknown_profile_raises(self):
        with self.assertRaises(ValueError):
            get_task_profile("nonexistent_task_profile")

    def test_insert_ring_profile_placement_defaults_and_cli_override(self):
        profile = get_task_profile("insert_ring_onto_peg")
        self.assertTrue(profile.has_recovery_vocabulary())
        self.assertEqual(profile.choice_keys, {"1", "2"})
        self.assertEqual(
            profile.language_choices,
            {
                1: ("RING_ON_TABLE_UNINSERTED", "REGRASP_RING_AND_INSERT_ONTO_PEG"),
                2: ("RING_ON_OR_AGAINST_BASE", "GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG"),
            },
        )
        self.assertIsNotNone(profile.sam2_misaligned_override)

        cfg = PlacementConfig(enable=True)
        apply_task_profile_to_placement_config(cfg, profile, default_config=PlacementConfig())
        self.assertEqual(cfg.relation, "ring_on_peg")
        self.assertEqual(cfg.source_query, "blue ring")
        self.assertEqual(cfg.target_query, "white vertical peg")
        self.assertEqual(cfg.base_query, "white rectangular base")
        self.assertTrue(Path(cfg.worker_path).is_file())
        self.assertAlmostEqual(cfg.box_threshold, 0.20)
        self.assertAlmostEqual(cfg.text_threshold, 0.25)
        self.assertAlmostEqual(cfg.ring_min_depth, 0.75)
        self.assertAlmostEqual(cfg.ring_seat_tolerance_px, 0.0)
        self.assertEqual(cfg.confirm_samples, 4)
        self.assertAlmostEqual(cfg.confirm_s, 3.0)
        self.assertAlmostEqual(cfg.ring_max_seat_clearance_px, 60.0)
        self.assertAlmostEqual(cfg.ring_max_width_scale, 2.0)
        self.assertAlmostEqual(cfg.ring_max_area_scale, 3.0)
        self.assertAlmostEqual(cfg.ring_track_max_center_jump_scale, 1.5)
        self.assertAlmostEqual(cfg.ring_track_min_iou, 0.10)
        self.assertAlmostEqual(cfg.ring_track_max_aspect_change, 1.75)
        self.assertAlmostEqual(cfg.ring_reacquire_max_prev_distance_scale, 6.0)
        self.assertAlmostEqual(cfg.ring_reacquire_max_peg_distance_scale, 4.0)
        self.assertAlmostEqual(cfg.ring_min_blue_fraction, 0.20)

        # Explicit CLI override must be preserved.
        override_cfg = PlacementConfig(enable=True, source_query="red ring", ring_center_tolerance_px=15.0)
        apply_task_profile_to_placement_config(override_cfg, profile, default_config=PlacementConfig())
        self.assertEqual(override_cfg.source_query, "red ring")
        self.assertAlmostEqual(override_cfg.ring_center_tolerance_px, 15.0)
        self.assertEqual(override_cfg.relation, "ring_on_peg")
        self.assertAlmostEqual(override_cfg.prepare_interval_s, 1.0)

    def test_insert_ring_profile_vlac_defaults_and_kettle_untouched(self):
        ring_profile = get_task_profile("insert_ring_onto_peg")
        vlac_cfg = VLACInterventionConfig(enable=True)
        apply_task_profile_to_vlac_config(vlac_cfg, ring_profile, default_config=VLACInterventionConfig())
        self.assertAlmostEqual(vlac_cfg.startup_grace_s, 6.0)
        self.assertAlmostEqual(vlac_cfg.stall_window_s, 8.0)
        self.assertEqual(vlac_cfg.stall_min_samples, 5)
        self.assertAlmostEqual(vlac_cfg.stall_confirm_s, 2.0)
        self.assertAlmostEqual(vlac_cfg.value_trend_s, 1.5)

        # Explicit CLI override is preserved.
        custom_vlac = VLACInterventionConfig(enable=True, stall_window_s=12.0)
        apply_task_profile_to_vlac_config(custom_vlac, ring_profile, default_config=VLACInterventionConfig())
        self.assertAlmostEqual(custom_vlac.stall_window_s, 12.0)
        self.assertAlmostEqual(custom_vlac.startup_grace_s, 6.0)

        # Kettle profile leaves VLAC defaults completely untouched.
        kettle_profile = get_task_profile("kettle_green_plate")
        kettle_vlac = VLACInterventionConfig(enable=True)
        apply_task_profile_to_vlac_config(kettle_vlac, kettle_profile, default_config=VLACInterventionConfig())
        self.assertAlmostEqual(kettle_vlac.startup_grace_s, 15.0)
        self.assertAlmostEqual(kettle_vlac.stall_window_s, 20.0)
        self.assertAlmostEqual(kettle_vlac.stall_confirm_s, 5.0)

    def test_recovery_vlm_detector_override_respects_profile(self):
        kettle_monitor = RecoveryVLMMonitor(
            RecoveryVLMConfig(),
            task="Put the kettle in the center of the green plate.",
            task_profile="kettle_green_plate",
        )
        ring_monitor = RecoveryVLMMonitor(
            RecoveryVLMConfig(),
            task="Insert the ring onto the peg.",
            task_profile="insert_ring_onto_peg",
        )
        job = {"trigger_events": [{"source": "sam2", "kind": "placement_misaligned"}]}
        raw = {
            "failure_detected": False,
            "failure_reason_id": "NO_CLEAR_FAILURE",
            "recovery_language_id": None,
            "confidence": 0.8,
            "evidence": "raw",
        }
        kettle_out = kettle_monitor._apply_detector_constraints(job, raw)
        self.assertEqual(kettle_out["failure_reason_id"], "KETTLE_PLACEMENT_MISALIGNED")
        self.assertEqual(kettle_out["recovery_language_id"], "REGRASP_KETTLE_AND_CENTER_ON_PLATE")

        # When VLM misses failure, SAM2 misaligned falls back to class 2 (on/against base).
        ring_out = ring_monitor._apply_detector_constraints(job, raw)
        self.assertEqual(ring_out["failure_reason_id"], "RING_ON_OR_AGAINST_BASE")
        self.assertEqual(ring_out["recovery_language_id"], "GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG")
        self.assertTrue(ring_out["failure_detected"])
        self.assertEqual(ring_out["detector_override"], "sam2_placement_misaligned")

        # When VLM already identifies class 1 (open table), SAM2 does not clobber it.
        vlm_class1 = {
            "failure_detected": True,
            "failure_reason_id": "RING_ON_TABLE_UNINSERTED",
            "recovery_language_id": "REGRASP_RING_AND_INSERT_ONTO_PEG",
            "confidence": 0.9,
            "evidence": "ring on open table",
        }
        ring_keep = ring_monitor._apply_detector_constraints(job, vlm_class1)
        self.assertEqual(ring_keep["failure_reason_id"], "RING_ON_TABLE_UNINSERTED")
        self.assertEqual(ring_keep["recovery_language_id"], "REGRASP_RING_AND_INSERT_ONTO_PEG")

    def test_insert_ring_vlm_prompt_parse_and_keyboard_choice(self):
        scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from recovery_vlm_single_image import build_intervention_prompt, parse_result
        from lerobot.utils.control_utils import TTYKeyboardListener

        prompt = build_intervention_prompt(
            "Insert the ring onto the peg.",
            "vlac_stalled",
            "",
            task_profile="insert_ring_onto_peg",
        )
        self.assertIn("RING_ON_TABLE_UNINSERTED", prompt)
        self.assertIn("RING_ON_OR_AGAINST_BASE", prompt)
        self.assertIn("REGRASP_RING_AND_INSERT_ONTO_PEG", prompt)
        self.assertIn("GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG", prompt)
        self.assertNotIn("KETTLE_TIPPED_OVER", prompt)

        ring_json_1 = (
            '{"objects":[{"name":"圆环","location":"桌面左侧","state":"平放未套入"}],'
            '"spatial_relations":["圆环与底座之间有空隙"],'
            '"failure_detected":true,"failure_reason_id":"RING_ON_TABLE_UNINSERTED",'
            '"recovery_language_id":"REGRASP_RING_AND_INSERT_ONTO_PEG",'
            '"confidence":0.92,"evidence":"圆环在开阔桌面未套入柱子"}'
        )
        parsed_1 = parse_vlm_json(ring_json_1, task_profile="insert_ring_onto_peg")
        self.assertTrue(parsed_1["failure_detected"])
        self.assertEqual(parsed_1["recovery_language_id"], "REGRASP_RING_AND_INSERT_ONTO_PEG")
        parsed_single_1 = parse_result(ring_json_1, task_profile="insert_ring_onto_peg")
        self.assertEqual(parsed_single_1["recovery_language_id"], "REGRASP_RING_AND_INSERT_ONTO_PEG")

        ring_json_2 = (
            '{"objects":[{"name":"圆环","location":"底座边缘","state":"紧贴底座未套入"}],'
            '"spatial_relations":["圆环紧贴白色底座侧壁"],'
            '"failure_detected":true,"failure_reason_id":"RING_ON_OR_AGAINST_BASE",'
            '"recovery_language_id":"GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG",'
            '"confidence":0.90,"evidence":"圆环紧贴底座边缘未套入柱子"}'
        )
        parsed_2 = parse_vlm_json(ring_json_2, task_profile="insert_ring_onto_peg")
        self.assertTrue(parsed_2["failure_detected"])
        self.assertEqual(parsed_2["recovery_language_id"], "GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG")

        no_fail_json = (
            '{"objects":[{"name":"圆环","location":"底座中央","state":"已套入柱子"}],'
            '"spatial_relations":["柱子穿过圆环中心"],'
            '"failure_detected":false,"failure_reason_id":"NO_CLEAR_FAILURE",'
            '"recovery_language_id":null,"confidence":0.95,"evidence":"圆环已套在柱子底部"}'
        )
        parsed_ok = parse_vlm_json(no_fail_json, task_profile="insert_ring_onto_peg")
        self.assertFalse(parsed_ok["failure_detected"])
        self.assertIsNone(parsed_ok["recovery_language_id"])

        # Keyboard listener in ring-on-peg profile accepts '1' and '2' and ignores '3'.
        events = {
            "exit_early": False,
            "rerecord_episode": False,
            "stop_recording": False,
            "toggle_intervention": False,
            "request_recovery": False,
            "return_to_original": False,
            "episode_outcome": None,
            "recovery_language_choice": None,
            "recovery_outcome_choice": None,
        }
        listener = TTYKeyboardListener(
            events=events,
            intervention_toggle_key="i",
            episode_success_key="s",
            episode_failure_key="f",
            recovery_language_labeling_enabled=True,
            task_profile="insert_ring_onto_peg",
        )
        listener._handle_key("3")
        self.assertIsNone(events["recovery_language_choice"])
        listener._handle_key("1")
        self.assertEqual(
            events["recovery_language_choice"]["recovery_language_id"],
            "REGRASP_RING_AND_INSERT_ONTO_PEG",
        )
        listener._handle_key("2")
        self.assertEqual(
            events["recovery_language_choice"]["recovery_language_id"],
            "GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG",
        )

    def test_parse_vlm_json_kettle_unchanged(self):
        payload = (
            '{"objects":[{"name":"kettle","location":"center","state":"upright"}],'
            '"spatial_relations":["kettle on green plate"],'
            '"failure_detected":true,"failure_reason_id":"KETTLE_GRASP_FAILED",'
            '"recovery_language_id":"GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",'
            '"confidence":0.9,"evidence":"kettle on table"}'
        )
        parsed = parse_vlm_json(payload)
        self.assertTrue(parsed["failure_detected"])
        self.assertEqual(parsed["recovery_language_id"], "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE")


class RingOnPegPlacementMonitorTest(unittest.TestCase):
    def setUp(self):
        self.cfg = PlacementConfig(
            relation="ring_on_peg",
            source_query="blue ring",
            target_query="white vertical peg",
            base_query="white rectangular base",
            confirm_s=2.0,
            confirm_samples=3,
            adjustment_grace_s=3.0,
            ring_stability_px=8.0,
        )
        self.monitor = PlacementMonitor(self.cfg)
        self.monitor.trigger(0.0)

    def _ev(self, ts: float, *, seated: bool = True, cx: float = 100.0, cy: float = 150.0, valid: bool = True):
        return {
            "timestamp": ts,
            "verify": True,
            "valid": valid,
            "seated": seated,
            "ring_center": [cx, cy] if valid else [],
            "horizontal_offset": 2.0 if seated else 30.0,
            "seat_clearance": 0.0 if seated else -40.0,
        }

    def test_seated_and_stable_confirms_success(self):
        self.assertEqual(self.monitor.update(self._ev(0.0, seated=True, cx=100, cy=150)), "verifying")
        self.assertEqual(self.monitor.update(self._ev(1.0, seated=True, cx=102, cy=151)), "verifying")
        self.assertEqual(self.monitor.update(self._ev(2.0, seated=True, cx=101, cy=150)), "success")

    def test_seated_but_unstable_stays_verifying(self):
        self.assertEqual(self.monitor.update(self._ev(0.0, seated=True, cx=100, cy=150)), "verifying")
        self.assertEqual(self.monitor.update(self._ev(1.0, seated=True, cx=115, cy=150)), "verifying")
        self.assertEqual(self.monitor.update(self._ev(2.0, seated=True, cx=100, cy=150)), "verifying")

    def test_ring_success_requires_longer_persistence(self):
        config = PlacementConfig(
            relation="ring_on_peg",
            source_query="blue ring",
            target_query="white vertical peg",
            base_query="white rectangular base",
            confirm_s=3.0,
            confirm_samples=4,
        )
        monitor = PlacementMonitor(config)
        monitor.trigger(0.0)
        for timestamp in range(3):
            state = monitor.update(self._ev(float(timestamp), cx=100, cy=150))
            self.assertEqual(state, "verifying")
        self.assertEqual(monitor.update(self._ev(3.0, cx=100, cy=150)), "success")

    def test_not_seated_fails_after_grace(self):
        self.assertEqual(self.monitor.update(self._ev(0.0, seated=False)), "verifying")
        self.assertEqual(self.monitor.update(self._ev(1.0, seated=False)), "verifying")
        self.assertEqual(self.monitor.update(self._ev(2.0, seated=False)), "verifying")
        self.assertEqual(self.monitor.update(self._ev(3.0, seated=False)), "fail")

    def test_invalid_frame_reacquires_and_times_out(self):
        self.assertEqual(self.monitor.update(self._ev(0.5, valid=False)), "reacquiring")
        self.assertEqual(self.monitor.check_timeout(3.5), "tracking_lost")

    def test_pretrigger_seated_confirms_success_without_vlac_and_never_fails(self):
        self.monitor.reset()
        for ts in (0.0, 1.0, 2.0, 3.0, 4.0):
            ev = {**self._ev(ts, seated=False), "verify": False}
            self.assertEqual(self.monitor.update(ev), "preparing")
        self.assertEqual(self.monitor.update({**self._ev(5.0, seated=True, cx=100, cy=150), "verify": False}), "preparing")
        self.assertEqual(self.monitor.update({**self._ev(6.0, seated=True, cx=101, cy=150), "verify": False}), "preparing")
        self.assertEqual(self.monitor.update({**self._ev(7.0, seated=True, cx=100, cy=151), "verify": False}), "success")
        # A later VLAC trigger preserves the independently confirmed success.
        self.monitor.trigger(8.0)
        self.assertEqual(self.monitor.state, "success")

    def test_ring_on_peg_independent_success_suppresses_vlac_stall(self):
        vlac_cfg = VLACInterventionConfig(
            enable=True,
            startup_grace_s=2.0,
            stall_window_s=4.0,
            stall_min_samples=3,
            stall_confirm_s=1.0,
            value_trend_s=1.0,
            value_confirm_samples=2,
            placement=PlacementConfig(
                enable=True,
                relation="ring_on_peg",
                source_query="blue ring",
                target_query="white vertical peg",
                base_query="white rectangular base",
            ),
        )
        detector = VLACInterventionDetector(vlac_cfg, task="Insert the ring onto the peg.")
        detector.begin_episode()
        # Simulate SAM2 confirming seated=True before VLAC reaches high value.
        detector._placement.monitor.state = "success"
        for ts in range(10):
            detector._poll_value(
                {"type": "value", "generation": detector._generation, "timestamp": float(ts), "value": 8.0},
                now=float(ts),
                age=0.0,
            )
        self.assertEqual(detector.drain_intervention_events(), [])

        # If SAM2 has NOT confirmed success, VLAC stall still fires normally.
        detector.begin_episode()
        detector._placement.monitor.state = "preparing"
        for ts in range(10):
            detector._poll_value(
                {"type": "value", "generation": detector._generation, "timestamp": float(ts), "value": 8.0},
                now=float(ts),
                age=0.0,
            )
        events = detector.drain_intervention_events()
        self.assertTrue(any(e["source"] == "vlac" and e["kind"] == "stalled" for e in events))


MOCK_RING_WORKER = '''import json, sys
config = json.loads(sys.stdin.readline())
print(json.dumps(dict(type='ready', protocol_version=2, decision_method='ring_on_peg')), flush=True)
for line in sys.stdin:
    job = json.loads(line)
    result = {key: job[key] for key in ('generation', 'sample_id', 'timestamp', 'verify')}
    result.update(
        type='placement',
        decision_method='ring_on_peg',
        valid=True,
        seated=True,
        ring_center=[100.0, 150.0],
        horizontal_offset=1.5,
        seat_clearance=0.0,
        verdict='success',
    )
    print(json.dumps(result), flush=True)
'''


class RingOnPegWorkerProcessAndGeometryTest(unittest.TestCase):
    def test_verifier_handshake_with_ring_on_peg_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "ring_worker.py"
            worker.write_text(MOCK_RING_WORKER)
            cfg = PlacementConfig(
                enable=True,
                relation="ring_on_peg",
                source_query="blue ring",
                target_query="white vertical peg",
                base_query="white rectangular base",
                python_executable=sys.executable,
                grounded_sam_root=str(root),
                worker_path=str(worker),
                sample_interval_s=0.01,
                debug_dir="",
                log_results=False,
            )
            verifier = PlacementVerifier(cfg, str(root))
            self.addCleanup(verifier.close)
            verifier.start()
            frame = np.zeros((16, 16, 3), dtype=np.uint8)
            now = time.monotonic()
            verifier.trigger(now)
            verifier.update(frame, now)
            res = verifier._results.get(timeout=5)
            self.assertEqual(res["decision_method"], "ring_on_peg")
            self.assertTrue(res["seated"])

    def test_ring_worker_static_layout_and_geometry(self):
        mod = _load_ring_worker_module()
        # Synthetic 200x200 image:
        # base: rows 140..170, cols 50..150 (width=100)
        # peg:  rows 60..145, cols 95..105 (width=10, center_x=100, peg_top_y=60, seat_y=140)
        # ring: rows 115..139, cols 80..120 (center=(100, 127), bottom=139 -> seated!)
        base_mask = np.zeros((200, 200), dtype=bool)
        base_mask[140:170, 50:150] = True
        peg_mask = np.zeros((200, 200), dtype=bool)
        peg_mask[60:145, 95:106] = True
        ring_mask = np.zeros((200, 200), dtype=bool)
        ring_mask[115:140, 80:121] = True

        masks = np.stack([ring_mask, peg_mask, base_mask], axis=0)
        labels = ["blue ring", "white vertical peg", "white rectangular base"]
        scores = [0.9, 0.85, 0.88]

        r_idx, p_idx, b_idx = mod.select_object_indices(labels, masks, scores)
        self.assertEqual((r_idx, p_idx, b_idx), (0, 1, 2))
        layout = mod.build_static_layout(masks, r_idx, p_idx, b_idx)
        self.assertAlmostEqual(layout.peg_center_x, 100.0, delta=1.0)
        self.assertAlmostEqual(layout.peg_top_y, 60.0, delta=1.0)
        self.assertAlmostEqual(layout.seat_y, 140.0, delta=1.0)

        seated_geom = mod.analyze_geometry(
            mod.mask_to_xyxy(ring_mask),
            layout,
            center_tolerance_px=10.0,
            min_depth=0.20,
            seat_tolerance_px=8.0,
        )
        self.assertTrue(seated_geom["centered"])
        self.assertTrue(seated_geom["inserted"])
        self.assertTrue(seated_geom["seated"])

        held_high_bbox = np.asarray([80.0, 80.0, 120.0, 110.0], dtype=np.float32)
        held_high_geom = mod.analyze_geometry(
            held_high_bbox,
            layout,
            center_tolerance_px=10.0,
            min_depth=0.75,
            seat_tolerance_px=0.0,
        )
        self.assertFalse(held_high_geom["inserted"])
        self.assertFalse(held_high_geom["seated"])

        # Ring far to the left -> not centered / not seated
        off_ring_bbox = np.asarray([10.0, 115.0, 50.0, 139.0], dtype=np.float32)
        off_geom = mod.analyze_geometry(
            off_ring_bbox,
            layout,
            center_tolerance_px=10.0,
            min_depth=0.20,
            seat_tolerance_px=8.0,
        )
        self.assertFalse(off_geom["centered"])
        self.assertFalse(off_geom["seated"])

        too_deep_bbox = np.asarray([80.0, 150.0, 120.0, 191.0], dtype=np.float32)
        too_deep_geom = mod.analyze_geometry(
            too_deep_bbox,
            layout,
            center_tolerance_px=10.0,
            min_depth=0.20,
            seat_tolerance_px=8.0,
            max_seat_clearance_px=50.0,
        )
        self.assertFalse(too_deep_geom["seat_clearance_ok"])
        self.assertFalse(too_deep_geom["seated"])

    def test_ring_mask_size_gate_rejects_sudden_growth(self):
        mod = _load_ring_worker_module()
        worker = mod.GroundedRingOnPeg.__new__(mod.GroundedRingOnPeg)
        worker.max_width_scale = 2.0
        worker.max_area_scale = 3.0
        worker.ring_reference_width = 40.0
        worker.ring_reference_area = 800

        normal = np.zeros((120, 120), dtype=bool)
        normal[40:70, 40:80] = True
        enlarged = np.zeros((120, 120), dtype=bool)
        enlarged[20:100, 10:100] = True

        self.assertTrue(worker._ring_mask_is_plausible(normal))
        self.assertFalse(worker._ring_mask_is_plausible(enlarged))

    def test_ring_track_continuity_rejects_identity_jump(self):
        mod = _load_ring_worker_module()
        worker = mod.GroundedRingOnPeg.__new__(mod.GroundedRingOnPeg)
        worker.ring_reference_width = 40.0
        worker.max_center_jump_scale = 1.5
        worker.track_min_iou = 0.10
        worker.max_aspect_change = 1.75

        previous = np.zeros((160, 240), dtype=bool)
        previous[40:70, 80:120] = True
        worker._remember_ring_track(previous)

        nearby = np.zeros_like(previous)
        nearby[43:73, 83:123] = True
        jumped_to_gripper = np.zeros_like(previous)
        jumped_to_gripper[15:70, 150:195] = True

        self.assertTrue(worker._ring_track_is_continuous(nearby))
        self.assertFalse(worker._ring_track_is_continuous(jumped_to_gripper))

    def test_ring_blue_fraction_rejects_non_blue_mask(self):
        mod = _load_ring_worker_module()
        worker = mod.GroundedRingOnPeg.__new__(mod.GroundedRingOnPeg)
        rgb = np.zeros((40, 40, 3), dtype=np.uint8)
        rgb[:, :40] = (20, 80, 220)
        mask = np.zeros((40, 40), dtype=bool)
        mask[10:30, 10:30] = True
        red = rgb.copy()
        red[mask] = (220, 20, 20)

        self.assertGreater(worker._ring_blue_fraction(rgb, mask), 0.8)
        self.assertLess(worker._ring_blue_fraction(red, mask), 0.2)

    def test_peg_axis_follows_tilted_peg(self):
        mod = _load_ring_worker_module()
        mask = np.zeros((100, 100), dtype=bool)
        for row in range(10, 80):
            center_x = round(30 + 0.4 * (row - 10))
            mask[row, center_x - 2 : center_x + 3] = True
        bbox = mod.mask_to_xyxy(mask)
        layout = mod.StaticLayout(
            base_mask=np.zeros_like(mask),
            base_bbox=np.asarray([5, 75, 95, 95], dtype=np.float32),
            peg_mask=mask,
            peg_bbox=bbox,
            peg_center_x=50.0,
            peg_top_y=10.0,
            peg_width=5.0,
            seat_y=80.0,
        )

        self.assertAlmostEqual(layout.peg_center_at(70), 54.0, delta=1.0)
        self.assertGreater(layout.peg_center_at(70), layout.peg_center_x)


if __name__ == "__main__":
    unittest.main()
