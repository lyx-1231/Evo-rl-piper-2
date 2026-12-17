"""Unit tests for autonomous SAM2 + GraspGenX + Pinocchio grasp recovery."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from lerobot.scripts.grasp_recovery import (
    GraspDiagnosisVLM,
    GraspRecoveryConfig,
    GraspRecoveryController,
    infer_candidate_objects,
    obs_to_q_rad,
    q_rad_and_gripper_m_to_action,
    resolve_detector_query,
)


class _FakeCamera:
    def __init__(self) -> None:
        self.config = SimpleNamespace(color_mode="rgb")
        self.consumed = {
            "color": np.zeros((48, 64, 3), dtype=np.uint8),
            "depth": np.full((48, 64), 500, dtype=np.uint16),
            "metadata": {"depth_scale_mm": 1.0},
        }


class _FakeRobot:
    def __init__(self) -> None:
        self.cameras = {"head": _FakeCamera(), "wrist": _FakeCamera()}


class _FakeWorker:
    def __init__(self) -> None:
        self.q_obs = np.array([0.0, 0.45, -0.55, 0.0, 0.85, 0.0], dtype=np.float64)
        self.q_handover = np.array([0.0, 0.6, -0.7, 0.0, 0.9, 0.0], dtype=np.float64)
        self.joint_lower = np.full(6, -3.0, dtype=np.float64)
        self.joint_upper = np.full(6, 3.0, dtype=np.float64)
        self.gripper_range_m = (0.0, 0.07)
        self.flat_gripper_close_duration_s = 0.2
        self.seen_queries: list[str] = []
        self.seen_lift_heights: list[float | None] = []

    def plan_wrist_look(self, color_bgr, depth_m, target_object, q_curr_rad, lift_height_m=None, grasp_z_offset_m=0.0):
        self.seen_queries.append(target_object)
        self.seen_lift_heights.append(lift_height_m)
        return {
            "ok": True,
            "needs_wrist_capture": True,
            "q_look": [0.1, 0.5, -0.6, 0.0, 0.85, 0.0],
        }

    def plan_grasp(self, color_bgr, depth_m, camera, target_object, q_curr_rad, lift_height_m=None, grasp_z_offset_m=0.0):
        self.seen_queries.append(target_object)
        self.seen_lift_heights.append(lift_height_m)
        return {
            "ok": True,
            "open_width": 0.06,
            "q_pre": [0.1, 0.7, -0.8, 0.0, 0.9, 0.0],
            "approach_qs": [[0.1, 0.8, -0.9, 0.0, 0.9, 0.0]],
            "q_grasp": [0.1, 0.8, -0.9, 0.0, 0.9, 0.0],
            "q_lift": [0.1, 0.65, -0.75, 0.0, 0.9, 0.0],
            "q_place_above": [0.0, 0.6, -0.7, 0.0, 0.9, 0.0],
            "q_place": [0.0, 0.72, -0.82, 0.0, 0.9, 0.0],
            "q_handover": self.q_handover.tolist(),
            "is_flat_fallback": False,
        }


def _make_obs(gripper_mm: float = 25.0) -> dict:
    return {
        "joint_1.pos": 0.0,
        "joint_2.pos": 25.0,
        "joint_3.pos": -30.0,
        "joint_4.pos": 0.0,
        "joint_5.pos": 45.0,
        "joint_6.pos": 0.0,
        "gripper.pos": gripper_mm,
        "head": np.zeros((48, 64, 3), dtype=np.uint8),
        "wrist": np.zeros((48, 64, 3), dtype=np.uint8),
    }


def test_unit_conversion_roundtrip() -> None:
    q_rad = np.array([0.1, 0.5, -0.7, 0.2, 0.85, -0.3], dtype=np.float64)
    action = q_rad_and_gripper_m_to_action(q_rad, 0.045)
    assert np.isclose(action["gripper.pos"], 45.0)
    recovered = obs_to_q_rad(action)
    assert np.allclose(recovered, q_rad, atol=1e-6)


def test_infer_candidate_objects_and_kettle_cup_mapping() -> None:
    assert infer_candidate_objects("Put the kettle in the center of the green plate.") == ["kettle"]
    assert resolve_detector_query("kettle") == "cup"
    assert resolve_detector_query("ring") == "ring"
    assert resolve_detector_query("kettle", "custom") == "custom"


def test_vlm_two_option_guard_returns_to_policy_when_object_in_gripper() -> None:
    cfg = GraspRecoveryConfig(enable=True)
    vlm = GraspDiagnosisVLM(cfg, task="Put the kettle in the center of the green plate.")
    raw = '{"object_in_gripper": true, "tipped_over": false, "decision": "GRASP_RECOVERY", "target_object": "kettle", "reason": "held"}'
    parsed = vlm._parse_response(raw, ["kettle"])
    assert parsed["object_in_gripper"] is True
    assert parsed["decision"] == "RETURN_TO_POLICY"
    assert parsed["target_object"] is None

    raw_tipped = '{"object_in_gripper": false, "tipped_over": true, "decision": "GRASP_RECOVERY", "target_object": "kettle", "reason": "tipped"}'
    parsed_tipped = vlm._parse_response(raw_tipped, ["kettle"])
    assert parsed_tipped["tipped_over"] is True
    assert parsed_tipped["decision"] == "RETURN_TO_POLICY"
    assert parsed_tipped["target_object"] is None

    raw_on_plate = '{"reason": "on plate", "object_in_gripper": "false", "tipped_over": "false", "separate_empty_plate_visible": false, "on_or_touching_plate": true, "decision": "GRASP_RECOVERY", "target_object": "kettle"}'
    parsed_on_plate = vlm._parse_response(raw_on_plate, ["kettle"])
    assert parsed_on_plate["object_in_gripper"] is False
    assert parsed_on_plate["tipped_over"] is False
    assert parsed_on_plate["separate_empty_plate_visible"] is False
    assert parsed_on_plate["on_or_touching_plate"] is True
    assert parsed_on_plate["decision"] == "RETURN_TO_POLICY"
    assert parsed_on_plate["target_object"] is None

    raw_valid_pos = '{"reason": "1) clean rim; 2) upright; 3) two green items; 4) separated", "object_in_gripper": "false", "tipped_over": "false", "separate_empty_plate_visible": "true", "on_or_touching_plate": "false", "decision": "GRASP_RECOVERY", "target_object": "kettle"}'
    parsed_valid_pos = vlm._parse_response(raw_valid_pos, ["kettle"])
    assert parsed_valid_pos["decision"] == "GRASP_RECOVERY"
    assert parsed_valid_pos["target_object"] == "kettle"


def test_kettle_full_cycle_queries_cup_places_20cm_and_verifies_with_vlm() -> None:
    cfg = GraspRecoveryConfig(
        enable=True,
        review_mode="auto",
        segment_duration_s=0.1,
        settle_s=0.05,
        grasp_verify_min_width_mm=5.0,
    )
    worker = _FakeWorker()
    ctrl = GraspRecoveryController(
        cfg, task="Put the kettle in the center of the green plate.", worker=worker
    )
    ctrl.vlm.diagnose = lambda img, objs, mode="place_reset": {
        "object_in_gripper": False,
        "decision": "GRASP_RECOVERY",
        "target_object": "kettle",
        "reason": "kettle upright on table",
    }
    before_seen: list[bool] = []

    def _fake_verify_placement(after_img, obj, before_img=None):
        before_seen.append(before_img is not None)
        return {
            "completed": True,
            "reason": "kettle moved upright into front area",
        }

    ctrl.vlm.verify_placement = _fake_verify_placement
    robot = _FakeRobot()
    obs = _make_obs(gripper_mm=32.0)

    # Simulate manual 'b' key force trigger
    assert ctrl.trigger(obs, fps=20, frame_index=10, force=True) is True
    assert ctrl.state == "RETREAT_TO_OBS"

    stages_seen: set[str] = set()
    hold_stages: set[str] = set()
    motion_stages: set[str] = set()
    first_step = ctrl.step(obs, robot, fps=20)
    assert first_step["action"] is not None
    assert np.isclose(first_step["action"]["gripper.pos"], 32.0)
    assert first_step["is_grasp_motion"] is False
    stages_seen.add(first_step["stage"])
    hold_stages.add(first_step["stage"])

    handover_done = False
    for _ in range(500):
        step = ctrl.step(obs, robot, fps=20)
        stages_seen.add(step["stage"])
        if step["is_grasp_motion"]:
            motion_stages.add(step["stage"])
        else:
            hold_stages.add(step["stage"])
        if step["handover_complete"]:
            handover_done = True
            assert step["outcome_update"] == 1
            break
        time.sleep(0.002)

    assert handover_done is True
    assert ctrl.state == "IDLE"
    assert cfg.collector_policy_id == "grasp_policy"
    assert cfg.hold_collector_policy_id == "recovery_hold"
    assert "retreat_to_obs" in hold_stages and "retreat_to_obs" not in motion_stages
    assert "vlm_diagnose" in hold_stages and "vlm_diagnose" not in motion_stages
    assert "vlm_verify" in hold_stages and "vlm_verify" not in motion_stages
    assert "open_gripper" in motion_stages and "lift_object" in motion_stages
    assert "place_down" in motion_stages and "release_gripper" in motion_stages
    assert before_seen == [True]
    assert worker.seen_queries == ["cup", "cup"]
    for required_stage in ("place_above", "place_down", "release_gripper", "retreat_after_place", "vlm_verify"):
        assert required_stage in stages_seen, f"Missing stage {required_stage}"


def test_kettle_verify_failure_returns_to_policy_with_outcome_zero() -> None:
    cfg = GraspRecoveryConfig(
        enable=True,
        review_mode="auto",
        segment_duration_s=0.1,
        settle_s=0.05,
        grasp_verify_min_width_mm=5.0,
    )
    ctrl = GraspRecoveryController(
        cfg, task="Put the kettle in the center of the green plate.", worker=_FakeWorker()
    )
    ctrl.vlm.diagnose = lambda img, objs, mode="place_reset": {
        "object_in_gripper": False,
        "decision": "GRASP_RECOVERY",
        "target_object": "kettle",
        "reason": "kettle upright on table",
    }
    ctrl.vlm.verify_placement = lambda after_img, obj, before_img=None: {
        "completed": False,
        "reason": "kettle still off-center",
    }
    robot = _FakeRobot()
    obs = _make_obs(gripper_mm=28.0)
    ctrl.trigger(obs, fps=20, frame_index=0)

    done = False
    for _ in range(500):
        step = ctrl.step(obs, robot, fps=20)
        if step["handover_complete"]:
            done = True
            assert step["outcome_update"] == 0
            assert step["stage"] == "verify_failed_return"
            break
        time.sleep(0.002)

    assert done is True
    assert ctrl.state == "IDLE"


def test_insert_ring_grasp_lift_mode_lifts_5cm_and_verifies_without_releasing() -> None:
    cfg = GraspRecoveryConfig(
        enable=True,
        mode="auto",
        review_mode="auto",
        detector="qwen3vl",
        segment_duration_s=0.1,
        settle_s=0.05,
    )
    worker = _FakeWorker()
    ctrl = GraspRecoveryController(
        cfg,
        task="Insert the ring onto the peg.",
        worker=worker,
        task_profile_id="insert_ring_onto_peg",
    )
    assert ctrl.recovery_mode == "grasp_lift"
    assert np.isclose(ctrl.effective_lift_height_m, 0.05)
    assert np.isclose(ctrl.effective_grasp_z_offset_m, -0.005)
    assert ctrl.candidate_objects == ["blue ring"]

    ctrl.vlm.diagnose = lambda img, objs, mode="grasp_lift": {
        "object_in_gripper": False,
        "decision": "GRASP_RECOVERY",
        "target_object": "blue ring",
        "reason": "blue ring on table",
    }
    verify_view_counts: list[int] = []

    def _fake_verify(images, obj):
        verify_view_counts.append(len(images))
        return {"completed": True, "reason": "blue ring held in gripper off table"}

    ctrl.vlm.verify_grasp_lift = _fake_verify
    robot = _FakeRobot()
    obs = _make_obs(gripper_mm=15.0)
    ctrl.trigger(obs, fps=20, frame_index=0, force=True)

    stages_seen: set[str] = set()
    done = False
    for _ in range(500):
        step = ctrl.step(obs, robot, fps=20)
        stages_seen.add(step["stage"])
        if step["handover_complete"]:
            done = True
            assert step["outcome_update"] == 1
            break
        time.sleep(0.002)

    assert done is True
    assert ctrl.state == "IDLE"
    assert worker.seen_queries == ["blue ring", "blue ring"]
    assert worker.seen_lift_heights == [0.05, 0.05]
    assert verify_view_counts == [2]  # head + wrist views
    assert "lift_object" in stages_seen
    assert "vlm_verify" in stages_seen
    assert "place_down" not in stages_seen
    assert "release_gripper" not in stages_seen
    assert ctrl.format_recovery_language("blue ring") == "grasp blue ring and lift 5cm for handover"


def test_no_mid_execution_gripper_abort_runs_full_motion_then_vlm_verifies() -> None:
    cfg = GraspRecoveryConfig(
        enable=True,
        review_mode="auto",
        segment_duration_s=0.1,
        settle_s=0.05,
    )
    ctrl = GraspRecoveryController(
        cfg, task="Put the kettle in the center of the green plate.", worker=_FakeWorker()
    )
    ctrl.vlm.diagnose = lambda img, objs, mode="place_reset": {
        "object_in_gripper": False,
        "decision": "GRASP_RECOVERY",
        "target_object": "kettle",
        "reason": "kettle on table",
    }
    ctrl.vlm.verify_placement = lambda after_img, obj, before_img=None: {
        "completed": False,
        "reason": "kettle not placed at front 20cm",
    }
    robot = _FakeRobot()
    # Even with gripper=68.5mm (or 1.0mm), must NOT abort mid-execution; completes motion then VLM verifies.
    obs = _make_obs(gripper_mm=68.5)
    ctrl.trigger(obs, fps=20, frame_index=0)

    done = False
    for _ in range(500):
        step = ctrl.step(obs, robot, fps=20)
        assert ctrl.state != "HUMAN_ESCALATE_WAIT"
        if step["handover_complete"]:
            done = True
            assert step["outcome_update"] == 0
            assert step["stage"] == "verify_failed_return"
            break
        time.sleep(0.002)

    assert done is True
    assert ctrl.state == "IDLE"


def test_insert_ring_grasp_lift_mode_lifts_5cm_and_verifies_without_releasing() -> None:
    cfg = GraspRecoveryConfig(
        enable=True,
        mode="auto",
        review_mode="auto",
        detector="qwen3vl",
        segment_duration_s=0.1,
        settle_s=0.05,
    )
    worker = _FakeWorker()
    ctrl = GraspRecoveryController(
        cfg,
        task="Insert the ring onto the peg.",
        worker=worker,
        task_profile_id="insert_ring_onto_peg",
    )
    assert ctrl.recovery_mode == "grasp_lift"
    assert np.isclose(ctrl.effective_lift_height_m, 0.05)
    assert np.isclose(ctrl.effective_grasp_z_offset_m, -0.005)
    assert ctrl.candidate_objects == ["blue ring"]

    ctrl.vlm.diagnose = lambda img, objs, mode="grasp_lift": {
        "object_in_gripper": False,
        "decision": "GRASP_RECOVERY",
        "target_object": "blue ring",
        "reason": "blue ring on table",
    }
    verify_view_counts: list[int] = []

    def _fake_verify(images, obj):
        verify_view_counts.append(len(images))
        return {"completed": True, "reason": "blue ring held in gripper off table"}

    ctrl.vlm.verify_grasp_lift = _fake_verify
    robot = _FakeRobot()
    obs = _make_obs(gripper_mm=15.0)
    ctrl.trigger(obs, fps=20, frame_index=0, force=True)

    stages_seen: set[str] = set()
    done = False
    for _ in range(500):
        step = ctrl.step(obs, robot, fps=20)
        stages_seen.add(step["stage"])
        if step["handover_complete"]:
            done = True
            assert step["outcome_update"] == 1
            break
        time.sleep(0.002)

    assert done is True
    assert ctrl.state == "IDLE"
    assert worker.seen_queries == ["blue ring", "blue ring"]
    assert worker.seen_lift_heights == [0.05, 0.05]
    assert verify_view_counts == [2]  # head + wrist views
    assert "lift_object" in stages_seen
    assert "vlm_verify" in stages_seen
    assert "place_down" not in stages_seen
    assert "release_gripper" not in stages_seen
    assert ctrl.format_recovery_language("blue ring") == "grasp blue ring and lift 5cm for handover"


def test_auto_trigger_sources_and_max_attempts_default_one() -> None:
    vlac_evt = {"source": "vlac", "kind": "value_stalled"}
    sam2_evt = {"source": "sam2", "kind": "placement_misaligned"}
    lost_evt = {"source": "sam2", "kind": "placement_tracking_lost"}

    # Default: auto_trigger_sources="vlac", max_attempts_per_episode=1
    cfg_vlac = GraspRecoveryConfig(enable=True)
    assert cfg_vlac.auto_trigger_sources == "vlac"
    assert cfg_vlac.max_attempts_per_episode == 1
    ctrl_vlac = GraspRecoveryController(cfg_vlac, task="Put the kettle in the center of the green plate.", worker=_FakeWorker())
    assert ctrl_vlac.should_auto_trigger(vlac_evt) is True
    assert ctrl_vlac.should_auto_trigger(sam2_evt) is False
    assert ctrl_vlac.should_auto_trigger(lost_evt) is False

    # After 1 attempt, auto can_trigger() is False, but manual 'b' (force=True) still triggers!
    obs = _make_obs(gripper_mm=20.0)
    assert ctrl_vlac.trigger(obs, fps=20, frame_index=0) is True
    ctrl_vlac.abort()
    assert ctrl_vlac.can_trigger() is False
    assert ctrl_vlac.trigger(obs, fps=20, frame_index=10, force=True) is True
    ctrl_vlac.abort()

    # auto_trigger_sources="none"
    ctrl_none = GraspRecoveryController(
        GraspRecoveryConfig(enable=True, auto_trigger_sources="none"),
        task="Put the kettle in the center of the green plate.",
        worker=_FakeWorker(),
    )
    assert ctrl_none.should_auto_trigger(vlac_evt) is False
    assert ctrl_none.should_auto_trigger(sam2_evt) is False

    # auto_trigger_sources="all"
    ctrl_all = GraspRecoveryController(
        GraspRecoveryConfig(enable=True, auto_trigger_sources="all"),
        task="Put the kettle in the center of the green plate.",
        worker=_FakeWorker(),
    )
    assert ctrl_all.should_auto_trigger(vlac_evt) is True
    assert ctrl_all.should_auto_trigger(sam2_evt) is True
    assert ctrl_all.should_auto_trigger(lost_evt) is False
