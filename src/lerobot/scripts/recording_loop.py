# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Core recording loop used by `lerobot_record.py`."""

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from lerobot.datasets.image_writer import safe_stop_image_writer
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import build_dataset_frame
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import make_robot_action
from lerobot.processor import (
    PolicyAction,
    PolicyProcessorPipeline,
    RobotAction,
    RobotObservation,
    RobotProcessorPipeline,
)
from lerobot.robots import Robot
from lerobot.scripts.recording_hil import (
    INTERVENTION_STATE_ACTIVE,
    INTERVENTION_STATE_POLICY,
    INTERVENTION_STATE_RELEASE,
    ACPInferenceConfig,
    PolicySyncDualArmExecutor,
    _capture_policy_runtime_state,
    _predict_policy_action_with_acp_inference,
)
from lerobot.scripts.recovery_vlm_monitor import recovery_expectation
from lerobot.teleoperators import Teleoperator, koch_leader, omx_leader, so_leader
from lerobot.teleoperators.keyboard.teleop_keyboard import KeyboardTeleop
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.recording_annotations import resolve_collector_policy_id
from lerobot.utils.task_profiles import TaskProfile, get_task_profile
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import get_safe_torch_device
from lerobot.utils.visualization_utils import log_rerun_data

T = TypeVar("T")


""" --------------- record_loop() data flow --------------------------
       [ Robot ]
           V
     [ robot.get_observation() ] ---> raw_obs
           V
     [ robot_observation_processor ] ---> processed_obs
           V
     .-----( ACTION LOGIC )------------------.
     V                                       V
     [ From Teleoperator ]                   [ From Policy ]
     |                                       |
     |  [teleop.get_action] -> raw_action    |   [predict_action]
     |          |                            |          |
     |          V                            |          V
     | [teleop_action_processor]             |          |
     |          |                            |          |
     '---> processed_teleop_action           '---> processed_policy_action
     |                                       |
     '-------------------------.-------------'
                               V
                  [ robot_action_processor ] --> robot_action_to_send
                               V
                    [ robot.send_action() ] -- (Robot Executes)
                               V
                    ( Save to Dataset )
                               V
                  ( Rerun Log / Loop Wait )
"""


@safe_stop_image_writer
def record_loop(
    robot: Robot,
    events: dict,
    fps: int,
    teleop_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],  # runs after teleop
    robot_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],  # runs before robot
    robot_observation_processor: RobotProcessorPipeline[
        RobotObservation, RobotObservation
    ],  # runs after robot
    dataset: LeRobotDataset | None = None,
    teleop: Teleoperator | list[Teleoperator] | None = None,
    policy: PreTrainedPolicy | None = None,
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None,
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None,
    recovery_execution_enabled: bool = False,
    recovery_language_auto_select: bool = True,
    recovery_attempt_timeout_s: float = 20.0,
    recovery_progress_grace_s: float = 3.0,
    recovery_timeout_completion_wait_s: float = 5.0,
    recovery_max_replans: int = 1,
    recovery_outcome_mode: str = "auto",
    recovery_outcome_log_path: str = "./outputs/recovery_outcomes.jsonl",
    recovery_outcome_timeout_s: float = 10.0,
    recovery_expectation_switch: bool = False,
    recovery_expectation_check_interval_s: float = 10.0,
    post_return_recovery_cooldown_s: float = 10.0,
    recovery_policy: PreTrainedPolicy | None = None,
    recovery_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None,
    recovery_postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None,
    recovery_policy_device: str | None = None,
    original_policy_device: str | None = None,
    control_time_s: int | None = None,
    single_task: str | None = None,
    display_data: bool = False,
    display_compressed_images: bool = False,
    policy_sync_executor: PolicySyncDualArmExecutor | None = None,
    intervention_state_machine_enabled: bool = True,
    collector_policy_id_policy: str = "policy",
    collector_policy_id_human: str = "human",
    acp_inference: ACPInferenceConfig | None = None,
    vlac_detector: Any | None = None,
    recovery_vlm_monitor: Any | None = None,
    grasp_recovery_controller: Any | None = None,
    recovery_language_labeling_enabled: bool = False,
    recovery_language_labeling_source: str = "human",
    recovery_language_labeling_output_path: str = "./outputs/recovery_human_labels.jsonl",
    communication_retry_timeout_s: float = 2.0,
    communication_retry_interval_s: float = 0.1,
    task_profile: str | TaskProfile | None = None,
):
    profile = task_profile if isinstance(task_profile, TaskProfile) else get_task_profile(task_profile)
    recovery_languages = profile.recovery_languages
    recovery_language_choices = profile.language_choices
    if acp_inference is None:
        acp_inference = ACPInferenceConfig()
    for name, value in (
        ("recovery_attempt_timeout_s", recovery_attempt_timeout_s),
        ("recovery_progress_grace_s", recovery_progress_grace_s),
        ("recovery_timeout_completion_wait_s", recovery_timeout_completion_wait_s),
        ("recovery_expectation_check_interval_s", recovery_expectation_check_interval_s),
        ("recovery_outcome_timeout_s", recovery_outcome_timeout_s),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite.")
    if (
        not isinstance(recovery_max_replans, int)
        or isinstance(recovery_max_replans, bool)
        or recovery_max_replans < 0
    ):
        raise ValueError("recovery_max_replans must be a non-negative integer.")
    if recovery_outcome_mode not in {"manual", "auto"}:
        raise ValueError("recovery_outcome_mode must be 'manual' or 'auto'.")
    if not recovery_outcome_log_path:
        raise ValueError("recovery_outcome_log_path must be non-empty.")
    if not np.isfinite(post_return_recovery_cooldown_s) or post_return_recovery_cooldown_s < 0:
        raise ValueError("post_return_recovery_cooldown_s must be non-negative and finite.")

    if dataset is not None and dataset.fps != fps:
        raise ValueError(f"The dataset fps should be equal to requested fps ({dataset.fps} != {fps}).")

    teleop_arm = teleop_keyboard = None
    if isinstance(teleop, list):
        teleop_keyboard = next((t for t in teleop if isinstance(t, KeyboardTeleop)), None)
        teleop_arm = next(
            (
                t
                for t in teleop
                if isinstance(
                    t,
                    (
                        so_leader.SO100Leader
                        | so_leader.SO101Leader
                        | koch_leader.KochLeader
                        | omx_leader.OmxLeader
                    ),
                )
            ),
            None,
        )

        if not (teleop_arm and teleop_keyboard and len(teleop) == 2 and robot.name == "lekiwi_client"):
            raise ValueError(
                "For multi-teleop, the list must contain exactly one KeyboardTeleop and one arm teleoperator. Currently only supported for LeKiwi robot."
            )

    if dataset is None and policy is not None:
        raise ValueError("Policy-driven recording requires a dataset for feature mapping.")

    action_feature_names = dataset.features[ACTION]["names"] if dataset is not None else None
    if action_feature_names is None:
        if hasattr(robot.action_features, "keys"):
            action_feature_names = list(robot.action_features.keys())
        else:
            action_feature_names = list(robot.action_features)
    zero_policy_action = dict.fromkeys(action_feature_names, 0.0)
    if recovery_execution_enabled:
        if any(component is None for component in (
            policy, preprocessor, postprocessor, recovery_policy,
            recovery_preprocessor, recovery_postprocessor, recovery_vlm_monitor,
        )):
            raise ValueError("Recovery execution requires both policies, their processors, and a Recovery VLM monitor.")
        if (
            teleop is None
            or not callable(getattr(teleop, "get_action", None))
            or not callable(getattr(teleop, "send_feedback", None))
            or policy_sync_executor is None
        ):
            raise ValueError("Recovery execution requires one feedback-capable teleoperator and synchronized arm executor.")
    else:
        # A caller may supply a recovery model, but disabled execution must never use/reset it.
        recovery_policy = recovery_preprocessor = recovery_postprocessor = None
    has_teleop = isinstance(teleop, (Teleoperator, list))
    intervention_enabled = intervention_state_machine_enabled and policy is not None and has_teleop
    intervention_state = INTERVENTION_STATE_POLICY
    last_teleop_action: RobotAction | None = None
    teleop_fallback_warned = False
    recovery_intervention_start: int | None = None
    recovery_intervention_id = 0
    selected_recovery_label: dict[str, Any] | None = None
    pending_recovery_label: dict[str, Any] | None = None
    manual_recovery_choice: dict[str, Any] | None = None
    advisory_request_id: int | None = None
    advisory_request_started_t: float | None = None
    recovery_plan_started_t: float | None = None
    recovery_plan_language_id: str | None = None
    recovery_plan_started_this_loop = False
    recovery_completion_wait_started_t: float | None = None
    recovery_evidence: list[dict[str, Any]] = []
    recovery_human_notice_logged = False
    recovery_replan_count = 0
    recovery_attempt_sequence = 0
    active_recovery_attempt: dict[str, Any] | None = None
    pending_recovery_outcome: dict[str, Any] | None = None
    pending_recovery_outcome_started_t: float | None = None
    pending_recovery_followup: dict[str, Any] | None = None
    replan_request_id: int | None = None
    replan_request_started_t: float | None = None
    pending_replan_label: dict[str, Any] | None = None
    manual_replan_choice: dict[str, Any] | None = None
    recovery_completion_latched = False
    episode_completion_confirmed = False
    expectation_request_id: int | None = None
    expectation_request_started_t: float | None = None
    expectation_next_check_t: float | None = None
    recovery_expectation_id: str | None = None
    recovery_auto_suppressed_until = 0.0
    recovery_cooldown_warning_logged = False
    control_mode = "original_running"
    held_follower_action: RobotAction | None = None
    held_leader_action: RobotAction | None = None
    recovery_hold_refresh_pending = False
    recovery_task: str | None = None
    recovery_request_id: int | None = None
    recovery_request_started_t: float | None = None
    recovery_retry_from_human_required = False
    original_policy_device = str(
        original_policy_device or getattr(getattr(policy, "config", None), "device", "cpu")
    )
    recovery_policy_device = str(
        recovery_policy_device or getattr(getattr(recovery_policy, "config", None), "device", "cpu")
    )
    if recovery_execution_enabled and policy is not None and recovery_policy is not None:
        logging.info(
            "Policy residency: original=%s, recovery=%s; both remain resident during rollout.",
            original_policy_device,
            recovery_policy_device,
        )
        if not (
            original_policy_device.startswith("cuda")
            and recovery_policy_device.startswith("cuda")
        ):
            logging.warning(
                "Persistent dual-policy mode is active, but at least one policy is not configured "
                "for CUDA. Set both --policy.device=cuda and --recovery_policy.device=cuda."
            )

    def reset_policy_runtime(
        active_policy: PreTrainedPolicy | None,
        active_preprocessor: PolicyProcessorPipeline | None,
        active_postprocessor: PolicyProcessorPipeline | None,
    ) -> None:
        if active_policy is None or active_preprocessor is None or active_postprocessor is None:
            return
        active_policy.reset()
        active_preprocessor.reset()
        active_postprocessor.reset()

    def activate_recovery_policy() -> None:
        nonlocal cond_policy_runtime_state, uncond_policy_runtime_state
        nonlocal recovery_cond_runtime_state, recovery_uncond_runtime_state
        reset_policy_runtime(policy, preprocessor, postprocessor)
        cond_policy_runtime_state = None
        uncond_policy_runtime_state = None
        reset_policy_runtime(recovery_policy, recovery_preprocessor, recovery_postprocessor)
        if acp_inference.enable and acp_inference.use_cfg and recovery_policy is not None:
            recovery_cond_runtime_state = _capture_policy_runtime_state(recovery_policy)
            recovery_uncond_runtime_state = _capture_policy_runtime_state(recovery_policy)
        else:
            recovery_cond_runtime_state = None
            recovery_uncond_runtime_state = None

    def restore_original_policy() -> None:
        nonlocal cond_policy_runtime_state, uncond_policy_runtime_state
        nonlocal recovery_cond_runtime_state, recovery_uncond_runtime_state
        reset_policy_runtime(recovery_policy, recovery_preprocessor, recovery_postprocessor)
        recovery_cond_runtime_state = None
        recovery_uncond_runtime_state = None
        reset_policy_runtime(policy, preprocessor, postprocessor)
        if policy is not None and acp_inference.enable and acp_inference.use_cfg:
            cond_policy_runtime_state = _capture_policy_runtime_state(policy)
            uncond_policy_runtime_state = _capture_policy_runtime_state(policy)
        else:
            cond_policy_runtime_state = None
            uncond_policy_runtime_state = None

    def recovery_event_is_actionable(event: dict[str, Any]) -> bool:
        if str(event.get("kind", "")).lower() == "placement_tracking_lost":
            # Localization loss is never authoritative evidence of placement
            # failure and must never trigger VLM or recovery by itself.
            return False
        return True

    grasp_exec_start_frame: int | None = None
    grasp_exec_end_frame: int | None = None

    def backfill_grasp_recovery_outcome(start_frame: int | None, end_frame: int, outcome: int) -> None:
        if (
            start_frame is None
            or dataset is None
            or not isinstance(dataset.episode_buffer, dict)
            or "complementary_info.is_recovery_success" not in dataset.features
        ):
            return
        values = dataset.episode_buffer.get("complementary_info.is_recovery_success")
        if values is None:
            return
        upper = min(end_frame, len(values))
        for idx in range(max(0, start_frame), upper):
            values[idx] = np.array([int(outcome)], dtype=np.int64)

    def begin_recovery_analysis(*, source: str, trigger_events: list[dict], observation: RobotObservation) -> None:
        nonlocal control_mode, recovery_request_id, recovery_request_started_t, pending_recovery_label
        if not recovery_execution_enabled or control_mode != "original_running":
            return
        # Stop both arms before resetting caches or submitting a potentially slow VLM request.
        capture_hold_pose(observation)
        send_held_pose(observation)
        reset_policy_runtime(policy, preprocessor, postprocessor)
        pending_recovery_label = None
        events["recovery_language_choice"] = None
        control_mode = "recovery_analyzing"
        recovery_request_started_t = time.monotonic()
        logging.warning(
            "Recovery analysis started (%s): 原始策略已暂停，两臂保持当前姿态；等待 %s 分析。",
            source,
            getattr(getattr(recovery_vlm_monitor, "config", None), "provider", "VLM"),
        )
        try:
            recovery_request_id = recovery_vlm_monitor.request_analysis(observation, trigger_events)
        except Exception:
            logging.exception("Recovery VLM request failed to queue.")
            recovery_request_id = None
        if recovery_request_id is None:
            logging.error("VLM 请求不可用；fallback 使用原始任务执行恢复策略。")
            start_recovery_policy(
                None,
                observation=observation,
                evidence="Recovery VLM request unavailable.",
                selection_source="Recovery fallback",
                recovery_task_override=single_task,
            )

    def return_to_original(*, manual: bool = False) -> bool:
        nonlocal control_mode, recovery_request_id, recovery_request_started_t, recovery_task
        nonlocal selected_recovery_label, pending_recovery_label, manual_recovery_choice
        nonlocal advisory_request_id, advisory_request_started_t
        nonlocal recovery_plan_started_t, recovery_plan_language_id, recovery_replan_count
        nonlocal replan_request_id, replan_request_started_t, pending_replan_label, manual_replan_choice
        nonlocal recovery_completion_latched
        nonlocal recovery_completion_wait_started_t, recovery_evidence, recovery_human_notice_logged
        nonlocal recovery_retry_from_human_required
        nonlocal expectation_request_id, expectation_request_started_t, expectation_next_check_t
        nonlocal recovery_expectation_id
        nonlocal recovery_auto_suppressed_until, recovery_cooldown_warning_logged
        nonlocal cond_policy_runtime_state, uncond_policy_runtime_state
        try:
            restore_original_policy()
        except Exception:
            control_mode = "human_required"
            logging.exception("Could not restore the original policy device; arms remain in hold mode.")
            return False
        recovery_request_id = None
        recovery_request_started_t = None
        recovery_task = None
        selected_recovery_label = None
        pending_recovery_label = None
        manual_recovery_choice = None
        advisory_request_id = None
        advisory_request_started_t = None
        recovery_plan_started_t = None
        recovery_plan_language_id = None
        recovery_replan_count = 0
        recovery_retry_from_human_required = False
        recovery_completion_wait_started_t = None
        recovery_evidence = []
        recovery_human_notice_logged = False
        replan_request_id = None
        replan_request_started_t = None
        pending_replan_label = None
        manual_replan_choice = None
        expectation_request_id = None
        expectation_request_started_t = None
        expectation_next_check_t = None
        recovery_expectation_id = None
        recovery_completion_latched = episode_completion_confirmed
        if recovery_expectation_switch and recovery_vlm_monitor is not None:
            clear_completion_tracking = getattr(recovery_vlm_monitor, "clear_completion_tracking", None)
            if callable(clear_completion_tracking):
                clear_completion_tracking()
        if manual:
            recovery_auto_suppressed_until = time.monotonic() + post_return_recovery_cooldown_s
            recovery_cooldown_warning_logged = False
        events["recovery_language_choice"] = None
        detector_end = getattr(vlac_detector, "end_recovery_segment", None)
        if callable(detector_end):
            try:
                detector_end(
                    preserve_placement_state=True,
                    preserve_completion=episode_completion_confirmed,
                )
            except Exception:
                logging.exception("Could not clear VLAC/SAM2 recovery evidence after returning to original.")
        control_mode = "original_running"
        logging.info("Returned to original policy.")
        return True

    def recovery_label_choice(label: dict[str, Any] | None) -> int | None:
        if label is None:
            return None
        recovery_language_id = label.get("recovery_language_id")
        return next(
            (
                choice
                for choice, (_, language_id) in recovery_language_choices.items()
                if language_id == recovery_language_id
            ),
            None,
        )

    def log_recovery_label(label: dict[str, Any] | None, *, prefix: str) -> None:
        if label is None:
            logging.info(
                "%s Recovery language pending: Qwen/DeepSeek has not produced a valid recovery label yet.",
                prefix,
            )
            return
        if recovery_expectation_switch:
            logging.info(
                "%s Recovery language selected: choice=%s, failure_reason_id=%s, "
                "recovery_language_id=%s, expectation=%s, provider=%s, recovery_language=%s",
                prefix,
                recovery_label_choice(label),
                label.get("failure_reason_id"),
                label.get("recovery_language_id"),
                label.get("expectation"),
                label.get("provider", "unknown"),
                label.get("recovery_language"),
            )
        else:
            logging.info(
                "%s Recovery language selected: choice=%s, failure_reason_id=%s, "
                "recovery_language_id=%s, provider=%s, recovery_language=%s",
                prefix,
                recovery_label_choice(label),
                label.get("failure_reason_id"),
                label.get("recovery_language_id"),
                label.get("provider", "unknown"),
                label.get("recovery_language"),
            )

    def write_recovery_outcome_log(
        attempt: dict[str, Any],
        *,
        outcome: int | None,
        outcome_source: str,
        reason: str,
    ) -> None:
        payload = {
            "event": "recovery_attempt_outcome",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "episode_index": (
                int(dataset.episode_buffer.get("episode_index", -1))
                if dataset is not None and isinstance(dataset.episode_buffer, dict)
                else None
            ),
            "recovery_attempt_id": attempt["attempt_id"],
            "recovery_language_id": attempt.get("recovery_language_id"),
            "start_frame": attempt.get("start_frame"),
            "end_frame": attempt.get("end_frame"),
            "outcome": outcome,
            "outcome_source": outcome_source,
            "reason": reason,
            "attempt_end_reason": attempt.get("end_reason"),
        }
        path = Path(recovery_outcome_log_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
            stream.flush()

    def apply_recovery_attempt_outcome(attempt: dict[str, Any], outcome: int) -> None:
        start_frame = attempt.get("start_frame")
        end_frame = attempt.get("end_frame")
        if (
            dataset is None
            or dataset.episode_buffer is None
            or start_frame is None
            or end_frame is None
            or "complementary_info.is_recovery_success" not in dataset.features
        ):
            return
        for frame_index in range(int(start_frame), int(end_frame)):
            dataset.episode_buffer["complementary_info.is_recovery_success"][frame_index] = np.array(
                [outcome], dtype=np.int64
            )

    def finalize_active_recovery_attempt(
        outcome: int,
        *,
        reason: str,
        outcome_source: str,
        followup: dict[str, Any] | None = None,
    ) -> bool:
        nonlocal active_recovery_attempt, control_mode, recovery_hold_refresh_pending
        nonlocal pending_recovery_outcome, pending_recovery_outcome_started_t
        nonlocal pending_recovery_followup
        attempt = active_recovery_attempt
        if attempt is None:
            return False
        active_recovery_attempt = None
        if attempt.get("start_frame") is None or attempt.get("end_frame") is None:
            return False

        if recovery_outcome_mode == "manual":
            if pending_recovery_outcome is not None:
                logging.error(
                    "Refusing to queue recovery attempt %s: attempt %s is still awaiting an outcome label.",
                    attempt["attempt_id"],
                    pending_recovery_outcome["attempt_id"],
                )
                return True
            attempt["outcome"] = None
            attempt["end_reason"] = reason
            pending_recovery_outcome = attempt
            pending_recovery_outcome_started_t = time.monotonic()
            pending_recovery_followup = followup
            control_mode = "recovery_outcome_wait"
            # A recovery attempt updates the follower continuously. Reuse of the
            # pose captured when recovery started would pull the arms back to an
            # old target, so the next hold send must use the current observation.
            recovery_hold_refresh_pending = True
            events["recovery_outcome_choice"] = None
            write_recovery_outcome_log(
                attempt,
                outcome=None,
                outcome_source="manual_pending",
                reason=reason,
            )
            logging.warning(
                "Recovery attempt %s ended and arms are holding. "
                "Press y=success, n=failure, or u=uncertain within %.1fs.",
                attempt["attempt_id"],
                recovery_outcome_timeout_s,
            )
            return True

        attempt["outcome"] = outcome
        apply_recovery_attempt_outcome(attempt, outcome)
        write_recovery_outcome_log(
            attempt,
            outcome=outcome,
            outcome_source=outcome_source,
            reason=reason,
        )
        logging.info(
            "Recovery attempt %s outcome=%s source=%s reason=%s frames=[%s,%s)",
            attempt["attempt_id"],
            outcome,
            outcome_source,
            reason,
            attempt["start_frame"],
            attempt["end_frame"],
        )
        return False

    def start_recovery_policy(
        label: dict[str, Any] | None,
        *,
        observation: RobotObservation,
        evidence: str = "",
        selection_source: str = "VLM",
        is_replan: bool = False,
        recovery_task_override: str | None = None,
    ) -> None:
        nonlocal control_mode, recovery_task, selected_recovery_label, pending_recovery_label
        nonlocal recovery_plan_started_t, recovery_plan_language_id, recovery_replan_count
        nonlocal recovery_plan_started_this_loop
        nonlocal replan_request_id, replan_request_started_t, pending_replan_label, manual_replan_choice
        nonlocal recovery_completion_latched
        nonlocal recovery_completion_wait_started_t, recovery_evidence, recovery_human_notice_logged
        nonlocal recovery_retry_from_human_required
        nonlocal active_recovery_attempt, recovery_attempt_sequence
        nonlocal expectation_request_id, expectation_request_started_t, expectation_next_check_t
        nonlocal recovery_expectation_id
        if active_recovery_attempt is not None:
            if finalize_active_recovery_attempt(
                -1,
                reason="new_recovery_attempt_started",
                outcome_source="auto",
            ):
                return
        expectation_definition = None
        if (
            recovery_expectation_switch
            and label is not None
            and label.get("recovery_language_id") in recovery_languages
        ):
            definition = profile.recovery_expectation(label["recovery_language_id"])
            label = {**label, "expectation": definition["expectation"]}
            expectation_definition = definition
        elif recovery_expectation_switch:
            expectation_definition = profile.recovery_expectation(None)
        selected_recovery_label = label
        recovery_expectation_id = (
            str(expectation_definition["expectation"])
            if expectation_definition is not None
            else None
        )
        recovery_task = (
            profile.build_recovery_task(single_task or "", label["recovery_language_id"])
            if label is not None
            else (recovery_task_override if recovery_task_override is not None else single_task or "")
        )
        try:
            activate_recovery_policy()
        except Exception:
            control_mode = "human_required"
            logging.exception(
                "Could not activate the recovery policy; both arms remain held. "
                "Press p to restore original policy."
            )
            return
        detector_begin = getattr(vlac_detector, "begin_recovery_segment", None)
        if callable(detector_begin):
            try:
                detector_begin()
            except Exception:
                logging.exception(
                    "Could not reset VLAC/SAM2 recovery evidence; entering human-required hold."
                )
                control_mode = "human_required"
                return
        pending_recovery_label = None
        pending_replan_label = None
        manual_replan_choice = None
        replan_request_id = None
        replan_request_started_t = None
        recovery_plan_started_t = time.monotonic()
        recovery_plan_started_this_loop = True
        recovery_completion_wait_started_t = None
        recovery_evidence = []
        recovery_human_notice_logged = False
        recovery_plan_language_id = label["recovery_language_id"] if label is not None else None
        recovery_replan_count = recovery_replan_count + 1 if is_replan else 0
        recovery_completion_latched = False
        recovery_retry_from_human_required = False
        recovery_attempt_sequence += 1
        active_recovery_attempt = {
            "attempt_id": recovery_attempt_sequence,
            "recovery_language_id": label["recovery_language_id"] if label is not None else None,
            "start_frame": None,
            "end_frame": None,
        }
        expectation_request_id = None
        expectation_request_started_t = None
        expectation_next_check_t = None
        control_mode = "recovery_running"
        if recovery_expectation_switch and recovery_vlm_monitor is not None:
            if expectation_definition is None:
                raise RuntimeError("Missing expectation definition for enabled expectation switching.")
            begin_tracking = getattr(recovery_vlm_monitor, "begin_completion_tracking", None)
            if callable(begin_tracking):
                try:
                    tracking_started = begin_tracking(
                        observation,
                        label["recovery_language_id"] if label is not None else None,
                    )
                except Exception:
                    tracking_started = False
                    logging.exception("Could not capture the Completion VLM baseline.")
                if tracking_started:
                    expectation_next_check_t = (
                        time.monotonic() + recovery_expectation_check_interval_s
                    )
                else:
                    logging.error(
                        "Completion VLM tracking is unavailable; expectation switching will not "
                        "hand control back until VLAC/SAM2 completion or timeout."
                    )
            else:
                logging.error(
                    "Recovery VLM monitor does not support completion expectation tracking."
                )
        if selected_recovery_label is not None:
            log_recovery_label(selected_recovery_label, prefix=f"{selection_source} result received.")
        else:
            logging.warning(
                "%s: VLM 无合法恢复 language，fallback 使用原始任务：%s",
                selection_source,
                recovery_task,
            )
        logging.info("Recovery target judgment condition/evidence: %s", evidence)
        logging.warning("Recovery policy started with task: %s", recovery_task)

    def log_recovery_confirmation_options(label: dict[str, Any]) -> None:
        suggested_choice = recovery_label_choice(label)
        logging.warning(
            "VLM 建议恢复语言：choice=%s, failure_reason_id=%s, recovery_language_id=%s, "
            "recovery_language=%s",
            suggested_choice,
            label.get("failure_reason_id"),
            label.get("recovery_language_id"),
            label.get("recovery_language"),
        )
        logging.warning(
            "原始策略继续运行。请按 1、2 或 3 选择恢复语言，选择后再按 r 才会暂停并切换："
        )
        for choice, (failure_reason_id, recovery_language_id) in recovery_language_choices.items():
            marker = " (VLM 建议)" if choice == suggested_choice else ""
            logging.warning(
                "%s=%s / %s%s",
                choice,
                failure_reason_id,
                recovery_language_id,
                marker,
            )

    def request_background_recovery_analysis(
        *,
        observation: RobotObservation,
        trigger_events: list[dict[str, Any]],
        source: str,
    ) -> None:
        nonlocal advisory_request_id, advisory_request_started_t
        if recovery_vlm_monitor is None:
            logging.warning("Recovery VLM is unavailable; original policy continues.")
            return
        try:
            request_id = recovery_vlm_monitor.request_analysis(observation, trigger_events)
        except Exception:
            logging.exception("Recovery VLM background request failed; original policy continues.")
            return
        if request_id is None:
            logging.warning("Recovery VLM background request was not queued; original policy continues.")
            return
        advisory_request_id = request_id
        advisory_request_started_t = time.monotonic()
        logging.warning(
            "Recovery VLM background analysis started (%s): 原始策略继续运行；"
            "分析完成后按 1/2/3 选择恢复语言，再按 r 执行切换。",
            source,
        )

    def begin_recovery_replanning(
        *,
        observation: RobotObservation,
        trigger_events: list[dict[str, Any]],
        reason: str,
    ) -> None:
        nonlocal control_mode, replan_request_id, replan_request_started_t
        if not recovery_execution_enabled or control_mode != "recovery_running":
            return
        capture_hold_pose(observation)
        send_held_pose(observation)
        reset_policy_runtime(recovery_policy, recovery_preprocessor, recovery_postprocessor)
        control_mode = "recovery_replanning"
        replan_request_started_t = time.monotonic()
        logging.warning(
            "Recovery plan stalled (%s). 恢复策略已暂停，两臂保持姿态；请求 VLM 重新分析当前状态。",
            reason,
        )
        try:
            replan_request_id = (
                recovery_vlm_monitor.request_analysis(observation, trigger_events)
                if recovery_vlm_monitor is not None
                else None
            )
        except Exception:
            logging.exception("Recovery replanning VLM request failed.")
            replan_request_id = None
        if replan_request_id is None:
            logging.error(
                "Recovery VLM 无法重新规划；fallback 使用原始任务执行下一次恢复尝试。"
            )
            start_recovery_policy(
                None,
                observation=observation,
                evidence="Recovery replanning VLM request unavailable.",
                selection_source="Recovery fallback",
                is_replan=True,
                recovery_task_override=single_task,
            )

    def resolve_pending_recovery_outcome(
        observation: RobotObservation,
        outcome: int,
        *,
        outcome_source: str,
        reason: str,
    ) -> None:
        nonlocal pending_recovery_outcome, pending_recovery_outcome_started_t
        nonlocal pending_recovery_followup, control_mode
        nonlocal hold_pose_this_loop, returned_to_original_this_loop
        attempt = pending_recovery_outcome
        if attempt is None:
            return
        followup = pending_recovery_followup
        pending_recovery_outcome = None
        pending_recovery_outcome_started_t = None
        pending_recovery_followup = None

        attempt["outcome"] = outcome
        apply_recovery_attempt_outcome(attempt, outcome)
        write_recovery_outcome_log(
            attempt,
            outcome=outcome,
            outcome_source=outcome_source,
            reason=reason,
        )
        outcome_name = {1: "success", 0: "failure", -1: "uncertain"}[outcome]
        logging.info(
            "Recovery attempt %s -> %s (%s), source=%s.",
            attempt["attempt_id"],
            outcome_name,
            outcome,
            outcome_source,
        )

        followup = followup or {"kind": "completed_hold"}
        kind = followup.get("kind")
        if kind in {"return_original", "return_or_hold"}:
            capture_hold_pose(observation)
            send_held_pose(observation)
            hold_pose_this_loop = True
            should_return = bool(followup.get("return_to_original", True))
            if should_return:
                returned_to_original_this_loop = return_to_original(
                    manual=bool(followup.get("manual", False))
                )
            else:
                control_mode = "recovery_completed_hold"
                logging.warning("恢复策略已停止并保持当前姿态。按 p 切换回原始策略。")
        elif kind == "recovery_replanning":
            control_mode = "recovery_running"
            begin_recovery_replanning(
                observation=observation,
                trigger_events=list(followup.get("trigger_events", [])),
                reason=str(followup.get("reason", "recovery attempt outcome resolved")),
            )
        elif kind in {"human_required", "human_required_running"}:
            control_mode = kind
        elif kind == "keep_manual_takeover":
            control_mode = "recovery_manual_takeover"
        else:
            control_mode = "recovery_completed_hold"

    def log_replan_confirmation_options(label: dict[str, Any]) -> None:
        suggested_choice = recovery_label_choice(label)
        logging.warning(
            "恢复策略已暂停。VLM 建议改用 choice=%s, recovery_language_id=%s, recovery_language=%s",
            suggested_choice,
            label.get("recovery_language_id"),
            label.get("recovery_language"),
        )
        logging.warning("请按 1、2 或 3 选择新的恢复语言，再按 r 应用：")
        for choice, (failure_reason_id, recovery_language_id) in recovery_language_choices.items():
            marker = " (VLM 建议)" if choice == suggested_choice else ""
            logging.warning(
                "%s=%s / %s%s",
                choice,
                failure_reason_id,
                recovery_language_id,
                marker,
            )

    def begin_confirmed_recovery(
        label: dict[str, Any],
        *,
        observation: RobotObservation,
        evidence: str,
    ) -> None:
        nonlocal control_mode, pending_recovery_label, advisory_request_id, advisory_request_started_t
        if not recovery_execution_enabled or control_mode != "original_running":
            return
        # The original policy keeps running until this point. Only an explicit
        # r press after a valid 1/2/3 selection may freeze the robot.
        capture_hold_pose(observation)
        send_held_pose(observation)
        reset_policy_runtime(policy, preprocessor, postprocessor)
        pending_recovery_label = None
        advisory_request_id = None
        advisory_request_started_t = None
        control_mode = "recovery_analyzing"
        start_recovery_policy(
            label,
            observation=observation,
            evidence=evidence,
            selection_source="Human-selected recovery language",
        )

    def begin_fallback_recovery(
        *,
        observation: RobotObservation,
        evidence: str,
        is_replan: bool = False,
    ) -> None:
        nonlocal control_mode, pending_recovery_label, advisory_request_id, advisory_request_started_t
        if not recovery_execution_enabled or control_mode != "original_running":
            return
        capture_hold_pose(observation)
        send_held_pose(observation)
        reset_policy_runtime(policy, preprocessor, postprocessor)
        pending_recovery_label = None
        advisory_request_id = None
        advisory_request_started_t = None
        control_mode = "recovery_analyzing"
        start_recovery_policy(
            None,
            observation=observation,
            evidence=evidence,
            selection_source="Recovery fallback",
            is_replan=is_replan,
            recovery_task_override=single_task,
        )

    def retry_recovery_from_human_required(
        *,
        observation: RobotObservation,
    ) -> None:
        nonlocal control_mode, recovery_request_id, recovery_request_started_t
        nonlocal recovery_retry_from_human_required
        if control_mode != "human_required":
            return
        recovery_retry_from_human_required = True
        control_mode = "recovery_analyzing"
        recovery_request_started_t = time.monotonic()
        logging.warning("human_required 状态下收到 r：重新请求 Recovery VLM。")
        trigger_event = {
            "source": "keyboard",
            "kind": "manual_recovery_request",
            "reason": "manual recovery retry requested by the r key",
            "timestamp": time.monotonic(),
        }
        try:
            recovery_request_id = (
                recovery_vlm_monitor.request_analysis(observation, [trigger_event])
                if recovery_vlm_monitor is not None
                else None
            )
        except Exception:
            logging.exception("human_required recovery retry VLM request failed; using fallback.")
            recovery_request_id = None
        if recovery_request_id is None:
            recovery_request_started_t = None
            start_recovery_policy(
                None,
                observation=observation,
                evidence="Recovery VLM unavailable; fallback to original task.",
                selection_source="Recovery fallback",
                recovery_task_override=single_task,
            )

    def append_recovery_label_log(
        *,
        start_frame: int,
        end_frame: int,
        label: dict[str, Any] | None,
        status: str,
    ) -> None:
        if not recovery_language_labeling_enabled:
            return
        payload = {
            "event": "recovery_language_label",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "episode_index": (
                int(dataset.episode_buffer["episode_index"])
                if dataset is not None and dataset.episode_buffer is not None
                else None
            ),
            "intervention_id": recovery_intervention_id,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "label_source": recovery_language_labeling_source,
            "status": status,
            "choice": recovery_label_choice(label),
            "failure_reason_id": label.get("failure_reason_id") if label else None,
            "recovery_language_id": label.get("recovery_language_id") if label else None,
            "recovery_language": label.get("recovery_language") if label else None,
            "task": (
                profile.build_recovery_task(single_task, label["recovery_language_id"])
                if label and single_task and label.get("recovery_language_id") in recovery_languages
                else single_task
            ),
            "vlm_provider": label.get("provider") if label else None,
        }
        if recovery_expectation_switch:
            payload["expectation"] = label.get("expectation") if label else None
        output_path = Path(recovery_language_labeling_output_path).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
            stream.flush()

    def finalize_recovery_intervention(end_frame: int, *, status: str) -> None:
        nonlocal recovery_intervention_start, selected_recovery_label, recovery_intervention_id
        if recovery_intervention_start is None:
            return
        label = selected_recovery_label
        if dataset is not None and label is not None:
            recovery_task = profile.build_recovery_task(single_task or "", label["recovery_language_id"])
            for frame_index in range(recovery_intervention_start, end_frame):
                dataset.episode_buffer["task"][frame_index] = recovery_task
                if "complementary_info.recovery_language_id" in dataset.features:
                    dataset.episode_buffer["complementary_info.recovery_language_id"][frame_index] = label[
                        "recovery_language_id"
                    ]
                if "complementary_info.recovery_language" in dataset.features:
                    dataset.episode_buffer["complementary_info.recovery_language"][frame_index] = label[
                        "recovery_language"
                    ]
        append_recovery_label_log(
            start_frame=recovery_intervention_start,
            end_frame=end_frame,
            label=label,
            status=status if label is not None else "unlabeled",
        )
        recovery_intervention_start = None
        selected_recovery_label = None
        recovery_intervention_id += 1

    teleop_arm_for_mode_switch: Any | None = None
    if isinstance(teleop, Teleoperator):
        teleop_arm_for_mode_switch = teleop
    elif isinstance(teleop, list):
        teleop_arm_for_mode_switch = teleop_arm

    def set_teleop_manual_control(enabled: bool) -> None:
        if teleop_arm_for_mode_switch is None:
            return
        if not hasattr(teleop_arm_for_mode_switch, "set_manual_control"):
            return
        teleop_arm_for_mode_switch.set_manual_control(enabled)

    def begin_recovery_manual_takeover() -> None:
        nonlocal control_mode, intervention_state, recovery_intervention_start
        nonlocal selected_recovery_label
        set_teleop_manual_control(True)
        intervention_state = INTERVENTION_STATE_ACTIVE
        if recovery_language_labeling_enabled:
            recovery_intervention_start = (
                int(dataset.episode_buffer["size"])
                if dataset is not None and dataset.episode_buffer is not None
                else 0
            )
            if recovery_language_labeling_source == "human":
                selected_recovery_label = None
                logging.warning(
                    "Manual recovery started. Select recovery language: "
                    "1=GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE, "
                    "2=UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE, "
                    "3=REGRASP_KETTLE_AND_CENTER_ON_PLATE."
                )
            elif selected_recovery_label is None and recovery_vlm_monitor is not None:
                selected_recovery_label = recovery_vlm_monitor.get_latest_recovery_label()
            log_recovery_label(selected_recovery_label, prefix="Intervention started.")
        control_mode = "recovery_manual_takeover"
        logging.info(
            "Recovery interrupted by 'i': recovery attempt stopped and teleop intervention is active."
        )

    def release_recovery_manual_takeover() -> bool:
        nonlocal intervention_state, recovery_intervention_start
        nonlocal selected_recovery_label, control_mode
        if recovery_language_labeling_enabled:
            current_end_frame = (
                int(dataset.episode_buffer["size"])
                if dataset is not None and dataset.episode_buffer is not None
                else 0
            )
            log_recovery_label(selected_recovery_label, prefix="Intervention ended.")
            finalize_recovery_intervention(
                current_end_frame,
                status="labeled" if selected_recovery_label is not None else "unlabeled",
            )
        events["recovery_language_choice"] = None
        set_teleop_manual_control(False)
        intervention_state = INTERVENTION_STATE_RELEASE
        logging.info("Intervention release requested (S2): returning control to the original policy.")
        restored = return_to_original()
        if not restored:
            logging.error(
                "Could not restore the original policy after manual recovery takeover; "
                "both arms remain in the safe hold mode."
            )
        return restored

    if policy is None:
        # During reset/teleop-only loops keep leader backdrivable for manual dragging.
        set_teleop_manual_control(True)

    # Reset policy and processor if they are provided
    reset_policy_runtime(policy, preprocessor, postprocessor)
    reset_policy_runtime(recovery_policy, recovery_preprocessor, recovery_postprocessor)

    cond_policy_runtime_state: dict[str, Any] | None = None
    uncond_policy_runtime_state: dict[str, Any] | None = None
    if policy is not None and acp_inference.enable and acp_inference.use_cfg:
        cond_policy_runtime_state = _capture_policy_runtime_state(policy)
        uncond_policy_runtime_state = _capture_policy_runtime_state(policy)
    recovery_cond_runtime_state: dict[str, Any] | None = None
    recovery_uncond_runtime_state: dict[str, Any] | None = None
    if recovery_policy is not None and acp_inference.enable and acp_inference.use_cfg:
        recovery_cond_runtime_state = _capture_policy_runtime_state(recovery_policy)
        recovery_uncond_runtime_state = _capture_policy_runtime_state(recovery_policy)

    if intervention_enabled:
        # Start in S0: policy drives both arms, teleop arm should accept feedback commands.
        set_teleop_manual_control(False)

    def run_with_connection_retry(action_name: str, fn: Callable[[], T]) -> T:
        timeout_s = max(communication_retry_timeout_s, 0.0)
        interval_s = max(communication_retry_interval_s, 0.0)
        deadline_t = time.perf_counter() + timeout_s
        attempts = 0
        first_error: ConnectionError | None = None

        while True:
            attempts += 1
            try:
                result = fn()
                if attempts > 1:
                    elapsed_s = timeout_s - max(deadline_t - time.perf_counter(), 0.0)
                    logging.warning(
                        "%s recovered after %d retries in %.2fs.",
                        action_name,
                        attempts - 1,
                        elapsed_s,
                    )
                return result
            except ConnectionError as error:
                if first_error is None:
                    first_error = error
                    logging.warning(
                        "%s failed with transient communication error; retrying for up to %.2fs (%s)",
                        action_name,
                        timeout_s,
                        error,
                    )

                if timeout_s <= 0.0:
                    raise

                remaining_s = deadline_t - time.perf_counter()
                if remaining_s <= 0.0:
                    raise

                sleep_s = interval_s if interval_s > 0.0 else remaining_s
                time.sleep(min(sleep_s, remaining_s))

    def capture_hold_pose(observation: RobotObservation) -> None:
        nonlocal held_follower_action, held_leader_action

        def measured_action(values: dict, names: list[str], arm: str) -> RobotAction:
            if not names or any(not key.endswith(".pos") for key in names):
                raise ValueError("Recovery pose holding requires joint-position action fields.")
            missing = [key for key in names if key not in values]
            if missing:
                raise RuntimeError(f"Cannot hold {arm}: measured joint positions missing: {missing}")
            action = {key: float(values[key]) for key in names}
            if not all(np.isfinite(value) for value in action.values()):
                raise RuntimeError(f"Cannot hold {arm}: non-finite measured joint positions.")
            return action

        # Use raw physical joint coordinates, not policy-normalized targets or camera processing.
        held_follower_action = measured_action(observation, list(robot.action_features), "follower")
        held_leader_action = None
        if policy_sync_executor is not None:
            leader_pose = run_with_connection_retry("teleop.get_action for hold pose", teleop.get_action)
            held_leader_action = measured_action(leader_pose, list(teleop.action_features), "leader")

    def send_held_pose(observation: RobotObservation, processed_action: RobotAction | None = None) -> RobotAction:
        if held_follower_action is None:
            raise RuntimeError("No measured follower pose is available for holding.")
        follower_command = processed_action or robot_action_processor((held_follower_action, observation))
        if policy_sync_executor is not None:
            if held_leader_action is None:
                raise RuntimeError("No measured leader pose is available for holding.")
            return run_with_connection_retry(
                "policy_sync_executor.send_hold_action",
                lambda: policy_sync_executor.send_hold_action(follower_command, held_leader_action),
            )
        return run_with_connection_retry("robot.send_action (hold)", lambda: robot.send_action(follower_command))

    timestamp = 0
    start_episode_t = time.perf_counter()
    while timestamp < control_time_s:
        start_loop_t = time.perf_counter()

        if events["exit_early"]:
            events["exit_early"] = False
            break

        manual_recovery_requested = bool(events.get("request_recovery", False))
        events["request_recovery"] = False
        manual_grasp_recovery_requested = bool(events.get("request_grasp_recovery", False))
        events["request_grasp_recovery"] = False
        returned_to_original_this_loop = False
        hold_pose_this_loop = False
        recovery_plan_started_this_loop = False
        return_requested = recovery_execution_enabled and bool(events.get("return_to_original", False))
        grasp_return_requested = (
            grasp_recovery_controller is not None
            and not recovery_execution_enabled
            and bool(events.get("return_to_original", False))
        )
        if recovery_execution_enabled or grasp_recovery_controller is not None:
            events["return_to_original"] = False

        if grasp_return_requested and grasp_recovery_controller is not None:
            if grasp_recovery_controller.is_active:
                _, gr_attempt = grasp_recovery_controller.abort()
                if grasp_exec_start_frame is not None and grasp_exec_end_frame is not None:
                    backfill_grasp_recovery_outcome(grasp_exec_start_frame, grasp_exec_end_frame, 0)
                grasp_exec_start_frame = None
                grasp_exec_end_frame = None
                grasp_recovery_controller.cooldown_until_t = (
                    time.monotonic() + grasp_recovery_controller.config.post_handover_cooldown_s
                )
                restore_original_policy()
                logging.info(
                    "[GraspRecovery #%d] 'p' key pressed -> aborted grasp_recovery and returned to original policy.",
                    gr_attempt,
                )
            else:
                logging.info("'p' ignored because grasp_recovery is not active.")

        if control_mode == "recovery_outcome_wait":
            blocked_actions = []
            if events.get("toggle_intervention", False):
                events["toggle_intervention"] = False
                blocked_actions.append("i")
            if return_requested:
                return_requested = False
                blocked_actions.append("p")
            if manual_recovery_requested:
                manual_recovery_requested = False
                events["request_recovery"] = False
                blocked_actions.append("r")
            if blocked_actions:
                attempt_id = (
                    pending_recovery_outcome["attempt_id"]
                    if pending_recovery_outcome is not None
                    else "?"
                )
                logging.warning(
                    "Recovery attempt %s is awaiting y/n/u; ignored %s until its outcome is recorded.",
                    attempt_id,
                    "/".join(blocked_actions),
                )

        if control_mode == "recovery_manual_takeover" and events.get(
            "toggle_intervention", False
        ):
            events["toggle_intervention"] = False
            if pending_recovery_outcome is not None:
                logging.warning(
                    "Finish labeling recovery attempt %s with y/n/u before leaving manual takeover.",
                    pending_recovery_outcome["attempt_id"],
                )
            else:
                release_recovery_manual_takeover()

        if events.get("toggle_intervention", False):
            events["toggle_intervention"] = False
            if intervention_enabled and recovery_execution_enabled and control_mode != "original_running":
                finalize_active_recovery_attempt(
                    -1,
                    reason="manual_takeover",
                    outcome_source="manual_abort",
                    followup={"kind": "keep_manual_takeover"},
                )
                begin_recovery_manual_takeover()
            elif intervention_enabled and control_mode == "original_running":
                if grasp_recovery_controller is not None and grasp_recovery_controller.is_active:
                    _, gr_attempt = grasp_recovery_controller.abort()
                    if grasp_exec_start_frame is not None and grasp_exec_end_frame is not None:
                        backfill_grasp_recovery_outcome(grasp_exec_start_frame, grasp_exec_end_frame, 0)
                    grasp_exec_start_frame = None
                    grasp_exec_end_frame = None
                    logging.info(
                        "[GraspRecovery #%d] Aborted by manual takeover ('i'); handing control to teleop.",
                        gr_attempt,
                    )
                if intervention_state == INTERVENTION_STATE_POLICY:
                    set_teleop_manual_control(True)
                    intervention_state = INTERVENTION_STATE_ACTIVE
                    if recovery_language_labeling_enabled:
                        recovery_intervention_start = (
                            int(dataset.episode_buffer["size"])
                            if dataset is not None and dataset.episode_buffer is not None
                            else 0
                        )
                        selected_recovery_label = None
                        if recovery_language_labeling_source == "human":
                            choice_summary = ", ".join(
                                f"{choice}={lang_id}"
                                for choice, (_, lang_id) in sorted(recovery_language_choices.items())
                            )
                            logging.warning(
                                "Manual recovery started. Select recovery language: %s.",
                                choice_summary,
                            )
                        elif recovery_language_labeling_source == "auto":
                            selected_recovery_label = (
                                recovery_vlm_monitor.get_latest_recovery_label()
                                if recovery_vlm_monitor is not None
                                else None
                            )
                            log_recovery_label(selected_recovery_label, prefix="Intervention started.")
                    logging.info("Intervention enabled (S1): teleop actions now override policy execution.")
                else:
                    pending_choice = events.get("recovery_language_choice")
                    if (
                        recovery_language_labeling_enabled
                        and recovery_language_labeling_source == "human"
                        and selected_recovery_label is None
                        and not isinstance(pending_choice, dict)
                    ):
                        sorted_keys = [str(k) for k in sorted(recovery_language_choices)]
                        if len(sorted_keys) == 1:
                            key_hint = sorted_keys[0]
                        elif len(sorted_keys) == 2:
                            key_hint = f"{sorted_keys[0]} or {sorted_keys[1]}"
                        else:
                            key_hint = f"{', '.join(sorted_keys[:-1])}, or {sorted_keys[-1]}"
                        logging.warning(
                            "Recovery language is not selected. Press %s before pressing 'i' again.",
                            key_hint,
                        )
                    else:
                        if recovery_language_labeling_enabled:
                            if recovery_language_labeling_source == "human":
                                if isinstance(pending_choice, dict):
                                    selected_recovery_label = pending_choice
                            elif recovery_vlm_monitor is not None:
                                selected_recovery_label = recovery_vlm_monitor.get_latest_recovery_label()
                            log_recovery_label(selected_recovery_label, prefix="Intervention ended.")
                            current_end_frame = (
                                int(dataset.episode_buffer["size"])
                                if dataset is not None and dataset.episode_buffer is not None
                                else 0
                            )
                            finalize_recovery_intervention(
                                current_end_frame,
                                status="labeled" if selected_recovery_label is not None else "unlabeled",
                            )
                        events["recovery_language_choice"] = None
                        set_teleop_manual_control(False)
                        intervention_state = INTERVENTION_STATE_RELEASE
                        if policy is not None and preprocessor is not None and postprocessor is not None:
                            policy.reset()
                            preprocessor.reset()
                            postprocessor.reset()
                            if acp_inference.enable and acp_inference.use_cfg:
                                cond_policy_runtime_state = _capture_policy_runtime_state(policy)
                                uncond_policy_runtime_state = _capture_policy_runtime_state(policy)
                        if policy is not None and preprocessor is not None and postprocessor is not None:
                            logging.info("Policy cache reset on release: next policy action is recomputed.")
                        logging.info("Intervention release requested (S2): returning control to policy.")
            elif control_mode != "original_running":
                logging.info("'i' ignored while control mode is %s.", control_mode)
            else:
                logging.info("Intervention toggle ignored because policy+teleop are not both active.")

        pending_choice = events.get("recovery_language_choice")
        if (
            recovery_language_labeling_enabled
            and recovery_language_labeling_source == "human"
            and intervention_state == INTERVENTION_STATE_ACTIVE
            and isinstance(pending_choice, dict)
        ):
            selected_recovery_label = pending_choice
            events["recovery_language_choice"] = None

        # Get robot observation
        obs = robot.get_observation()

        if control_mode in {"recovery_outcome_wait", "recovery_manual_takeover"}:
            manual_outcome_choice = events.get("recovery_outcome_choice")
            if manual_outcome_choice is not None:
                events["recovery_outcome_choice"] = None
                resolve_pending_recovery_outcome(
                    obs,
                    int(manual_outcome_choice),
                    outcome_source="manual",
                    reason="manual keyboard label",
                )
            elif (
                pending_recovery_outcome_started_t is not None
                and time.monotonic() - pending_recovery_outcome_started_t
                >= recovery_outcome_timeout_s
            ):
                resolve_pending_recovery_outcome(
                    obs,
                    -1,
                    outcome_source="timeout_uncertain",
                    reason=f"manual outcome timeout after {recovery_outcome_timeout_s:.1f}s",
                )
        elif events.get("recovery_outcome_choice") is not None:
            events["recovery_outcome_choice"] = None
            logging.warning(
                "Recovery outcome key ignored: the current recovery attempt action has not ended."
            )

        if return_requested:
            if control_mode == "recovery_manual_takeover":
                if pending_recovery_outcome is not None:
                    logging.warning(
                        "Finish labeling recovery attempt %s with y/n/u before returning "
                        "to the original policy.",
                        pending_recovery_outcome["attempt_id"],
                    )
                else:
                    release_recovery_manual_takeover()
                return_requested = False
            elif control_mode in {
                "recovery_analyzing",
                "recovery_running",
                "recovery_replanning",
                "recovery_replan_awaiting_confirmation",
                "recovery_outcome_wait",
                "recovery_completed_hold",
                "human_required",
                "human_required_running",
            }:
                logging.info("Manual return requested by 'p'; holding current pose before restoring original policy.")
                waiting_for_outcome = finalize_active_recovery_attempt(
                    -1,
                    reason="manual_return",
                    outcome_source="manual_abort",
                    followup={"kind": "return_original", "manual": True},
                )
                if not waiting_for_outcome:
                    capture_hold_pose(obs)
                    send_held_pose(obs)
                    returned_to_original_this_loop = return_to_original(manual=True)
                    hold_pose_this_loop = True
            else:
                logging.info("'p' ignored because recovery strategy is not active.")

        # The monitor only consumes existing RGB observations; it never opens a camera.
        intervention_events = []
        completion_status: dict[str, Any] = {}
        if vlac_detector is not None:
            vlac_detector.update(
                obs,
                # Enabled recovery keeps monitoring through holds and recovery; disabled mode
                # retains the original commit's policy-active/manual-intervention behavior.
                policy_active=(
                    recovery_execution_enabled or (
                        policy is not None and preprocessor is not None and postprocessor is not None
                        and not (intervention_enabled and intervention_state == INTERVENTION_STATE_ACTIVE)
                        and not (grasp_recovery_controller is not None and grasp_recovery_controller.is_active)
                    )
                ),
            )
            drain_events = getattr(vlac_detector, "drain_intervention_events", None)
            if callable(drain_events):
                intervention_events = drain_events()
                if not isinstance(intervention_events, list):
                    intervention_events = []
            get_completion_status = getattr(
                vlac_detector, "get_recovery_completion_status", None
            )
            if callable(get_completion_status):
                status = get_completion_status()
                if isinstance(status, dict):
                    completion_status = status

        # Trigger autonomous SAM2 + GraspGenX + Pinocchio grasp recovery on manual 'b' key or VLAC/SAM2 stall.
        if (
            grasp_recovery_controller is not None
            and not recovery_execution_enabled
            and control_mode == "original_running"
            and intervention_state == INTERVENTION_STATE_POLICY
            and not grasp_recovery_controller.is_active
        ):
            cur_sz = (
                int(dataset.episode_buffer.get("size", 0))
                if dataset is not None and isinstance(dataset.episode_buffer, dict)
                else 0
            )
            if manual_grasp_recovery_requested:
                logging.info("'b' key pressed -> manually triggering grasp_recovery (VLM + grasp skill).")
                if grasp_recovery_controller.trigger(obs, fps=fps, frame_index=cur_sz, force=True):
                    capture_hold_pose(obs)
            elif intervention_events:
                actionable_grasp_events = [
                    event for event in intervention_events if recovery_event_is_actionable(event)
                ]
                auto_grasp_events = [
                    event
                    for event in actionable_grasp_events
                    if grasp_recovery_controller.should_auto_trigger(event)
                ]
                if auto_grasp_events:
                    if grasp_recovery_controller.can_trigger():
                        if grasp_recovery_controller.trigger(obs, fps=fps, frame_index=cur_sz):
                            capture_hold_pose(obs)
                    elif (
                        grasp_recovery_controller.attempt_count
                        >= grasp_recovery_controller.config.max_attempts_per_episode
                    ):
                        logging.warning(
                            "[GraspRecovery] 本 episode 已达自主触发上限 (%d 次)，不再自动触发抓取；"
                            "请按 'i' 人工干预或按 'b' 手动强制触发抓取。",
                            grasp_recovery_controller.config.max_attempts_per_episode,
                        )
                elif actionable_grasp_events:
                    if grasp_recovery_controller.config.auto_trigger_sources == "none":
                        logging.warning(
                            "[GraspRecovery] auto_trigger_sources=none：检测到干预信号，不自动触发；"
                            "请按 'b' 触发抓取恢复或按 'i' 进入人工干预。"
                        )
                    else:
                        logging.warning(
                            "[GraspRecovery] SAM2 检测到放置偏移 (placement_misaligned)，不自动触发抓取复位；"
                            "请按 'i' 进行人工精细纠错（或按 'b' 强制触发抓取）。"
                        )

        # A p key press cancels a simultaneously queued r request or detector
        # event, even if both arrive between loop iterations. It is only a mode
        # switch when recovery is active, but remains the highest-priority key.
        return_key_pending = recovery_execution_enabled and bool(events.get("return_to_original", False))
        if return_key_pending:
            manual_recovery_requested = False
            events["request_recovery"] = False

        if recovery_execution_enabled and not return_key_pending:
            if control_mode == "human_required" and manual_recovery_requested:
                manual_recovery_requested = False
                retry_recovery_from_human_required(observation=obs)
            completable_modes = {
                "recovery_analyzing",
                "recovery_running",
                "recovery_replanning",
                "recovery_replan_awaiting_confirmation",
                "human_required",
                "human_required_running",
            }
            if (
                completion_status.get("confirmed", False)
                and not recovery_completion_latched
                and control_mode in completable_modes
            ):
                completion = completion_status
                recovery_completion_latched = True
                episode_completion_confirmed = True
                logging.warning(
                    "检测到任务已完成：VLAC 与 SAM2 联合确认持续 %.1fs。"
                    "episode 的 success/fail 标记和是否结束仍由人工通过 s/f 决定。",
                    float(completion.get("confirm_s", 0.0)),
                )
                should_return_on_completion = bool(
                    recovery_expectation_switch or recovery_language_auto_select
                )
                waiting_for_outcome = finalize_active_recovery_attempt(
                    1,
                    reason="vlac_sam2_completion",
                    outcome_source="auto",
                    followup={
                        "kind": "return_or_hold",
                        "return_to_original": should_return_on_completion,
                    },
                )
                capture_hold_pose(obs)
                send_held_pose(obs)
                hold_pose_this_loop = True
                recovery_request_id = None
                recovery_request_started_t = None
                replan_request_id = None
                replan_request_started_t = None
                pending_replan_label = None
                manual_replan_choice = None
                events["recovery_language_choice"] = None
                if not waiting_for_outcome:
                    if should_return_on_completion:
                        returned_to_original_this_loop = return_to_original()
                    else:
                        control_mode = "recovery_completed_hold"
                        logging.warning(
                            "恢复策略已停止并保持当前姿态。按 p 切换回原始策略。"
                        )

            if (
                recovery_expectation_switch
                and recovery_vlm_monitor is not None
                and control_mode == "recovery_running"
                and not recovery_completion_latched
            ):
                now = time.monotonic()
                if expectation_request_id is not None:
                    result = recovery_vlm_monitor.poll_result(expectation_request_id)
                    if result is not None:
                        request_started_t = expectation_request_started_t
                        expectation_request_id = None
                        expectation_request_started_t = None
                        selected_language_id = (
                            selected_recovery_label.get("recovery_language_id")
                            if selected_recovery_label is not None
                            else None
                        )
                        expected_definition = profile.recovery_expectation(selected_language_id)
                        result_matches = (
                            result.get("ok")
                            and result.get("expectation") == expected_definition["expectation"]
                        )
                        if result_matches and result.get("satisfies_expectation") is True:
                            sam2_ready = (
                                not expected_definition["requires_sam2"]
                                or (
                                    completion_status.get("sam2_required", False)
                                    and completion_status.get("sam2_complete", False)
                                )
                            )
                            if sam2_ready:
                                logging.warning(
                                    "Completion VLM 已确认局部 expectation=%s；"
                                    "恢复策略完成纠错，准备切回原始策略。evidence=%s",
                                    expected_definition["expectation"],
                                    str(result.get("evidence", "")).replace("\n", " "),
                                )
                                waiting_for_outcome = finalize_active_recovery_attempt(
                                    1,
                                    reason="completion_vlm_expectation",
                                    outcome_source="auto",
                                    followup={"kind": "return_original"},
                                )
                                recovery_completion_latched = True
                                capture_hold_pose(obs)
                                send_held_pose(obs)
                                hold_pose_this_loop = True
                                if not waiting_for_outcome:
                                    returned_to_original_this_loop = return_to_original()
                            else:
                                logging.info(
                                    "Completion VLM 满足 expectation=%s，但 SAM2 尚未确认水壶放准；"
                                    "继续执行恢复策略。",
                                    expected_definition["expectation"],
                                )
                        else:
                            logging.info(
                                "Completion VLM 尚未满足 expectation=%s：%s",
                                expected_definition["expectation"],
                                str(result.get("error") or result.get("evidence", "")).replace(
                                    "\n", " "
                                ),
                            )
                        expectation_next_check_t = (
                            (request_started_t if request_started_t is not None else now)
                            + recovery_expectation_check_interval_s
                        )
                if (
                    expectation_request_id is None
                    and expectation_next_check_t is not None
                    and now >= expectation_next_check_t
                ):
                    request_completion = getattr(
                        recovery_vlm_monitor, "request_completion", None
                    )
                    if callable(request_completion):
                        selected_language_id = (
                            selected_recovery_label.get("recovery_language_id")
                            if selected_recovery_label is not None
                            else None
                        )
                        try:
                            expectation_request_id = request_completion(
                                obs,
                                selected_language_id,
                                now=now,
                                check_interval_s=recovery_expectation_check_interval_s,
                                recovery_replan_count=recovery_replan_count,
                            )
                        except Exception:
                            logging.exception("Completion VLM request failed; continuing recovery.")
                            expectation_request_id = None
                        if expectation_request_id is not None:
                            expectation_request_started_t = now
                            logging.info(
                                "Completion VLM 开始检查 recovery_language=%s, expectation=%s, "
                                "replan_count=%s, interval=%.1fs。",
                                selected_language_id or "NO_VALID_RECOVERY_LANGUAGE",
                                recovery_expectation_id,
                                recovery_replan_count,
                                recovery_expectation_check_interval_s,
                            )
                        else:
                            expectation_next_check_t = (
                                now + recovery_expectation_check_interval_s
                            )

            if (
                control_mode == "recovery_replanning"
                and replan_request_id is not None
            ):
                result = (
                    recovery_vlm_monitor.poll_result(replan_request_id)
                    if recovery_vlm_monitor is not None
                    else None
                )
                if result is not None:
                    replan_request_id = None
                    replan_request_started_t = None
                    if result.get("ok") and result.get("recovery_language_id") in recovery_languages:
                        replan_label = {
                            "failure_reason_id": result.get("failure_reason_id"),
                            "recovery_language_id": result["recovery_language_id"],
                            "recovery_language": recovery_languages[result["recovery_language_id"]],
                            "provider": result.get("provider", "unknown"),
                            "confidence": result.get("confidence"),
                            "evidence": result.get("evidence", ""),
                        }
                        if recovery_language_auto_select:
                            start_recovery_policy(
                                replan_label,
                                observation=obs,
                                evidence=str(result.get("evidence", "")),
                                selection_source="Recovery replan VLM",
                                is_replan=True,
                            )
                        else:
                            pending_replan_label = replan_label
                            control_mode = "recovery_replan_awaiting_confirmation"
                            events["recovery_language_choice"] = None
                            log_replan_confirmation_options(replan_label)
                    else:
                        error = str(
                            result.get("error", "VLM returned no valid recovery language")
                        )
                        logging.error(
                            "Recovery VLM 重新规划未返回合法恢复语言 (%s)；"
                            "fallback 使用原始任务执行下一次恢复尝试。",
                            error,
                        )
                        start_recovery_policy(
                            None,
                            observation=obs,
                            evidence=error,
                            selection_source="Recovery fallback",
                            is_replan=True,
                            recovery_task_override=single_task,
                        )
                elif replan_request_started_t is not None:
                    timeout_s = float(
                        getattr(
                            getattr(recovery_vlm_monitor, "config", None),
                            "request_timeout_s",
                            90.0,
                        )
                    )
                    if time.monotonic() - replan_request_started_t > timeout_s + 1.0:
                        replan_request_id = None
                        replan_request_started_t = None
                        logging.error(
                            "Recovery VLM 重新规划超时；"
                            "fallback 使用原始任务执行下一次恢复尝试。"
                        )
                        start_recovery_policy(
                            None,
                            observation=obs,
                            evidence="Recovery replanning VLM timed out.",
                            selection_source="Recovery fallback",
                            is_replan=True,
                            recovery_task_override=single_task,
                        )

            if control_mode == "recovery_replan_awaiting_confirmation":
                pending_choice = events.get("recovery_language_choice")
                if isinstance(pending_choice, dict):
                    events["recovery_language_choice"] = None
                    manual_replan_choice = pending_choice
                    logging.warning(
                        "已选择恢复语言：choice=%s, recovery_language_id=%s。按 r 应用。",
                        pending_choice.get("choice"),
                        pending_choice.get("recovery_language_id"),
                    )
                elif pending_choice is not None:
                    events["recovery_language_choice"] = None
                if manual_recovery_requested:
                    manual_recovery_requested = False
                    if manual_replan_choice is not None:
                        start_recovery_policy(
                            manual_replan_choice,
                            observation=obs,
                            evidence=str((pending_replan_label or {}).get("evidence", "")),
                            selection_source="Human-selected recovery replan",
                            is_replan=True,
                        )
                    else:
                        logging.warning("按 r 前请先按 1/2/3 选择新的恢复语言。")

            if (
                control_mode == "recovery_running"
                and recovery_plan_started_t is not None
                and not recovery_plan_started_this_loop
            ):
                now = time.monotonic()
                evidence_kinds = {
                    "stalled",
                    "regressed",
                    "negative_progress",
                    "stage1_timeout",
                    "stage2_timeout",
                    "placement_misaligned",
                    "placement_tracking_lost",
                }
                recovery_evidence.extend(
                    event
                    for event in intervention_events
                    if str(event.get("kind", "")).lower() in evidence_kinds
                )
                if len(recovery_evidence) > 64:
                    recovery_evidence = recovery_evidence[-64:]
                elapsed_s = now - recovery_plan_started_t
                if elapsed_s >= recovery_attempt_timeout_s:
                    if recovery_completion_wait_started_t is None:
                        recovery_completion_wait_started_t = now
                        logging.warning(
                            "恢复计划已执行 %.1fs，当前策略继续运行；额外等待 %.1fs 用于完成确认。",
                            elapsed_s,
                            recovery_timeout_completion_wait_s,
                        )
                    elif (
                        now - recovery_completion_wait_started_t
                        >= recovery_timeout_completion_wait_s
                    ):
                        reason = (
                            str(
                                recovery_evidence[0].get(
                                    "reason",
                                    "VLAC reported no progress",
                                )
                            )
                            if recovery_evidence
                            else f"当前恢复计划超过 {recovery_attempt_timeout_s:.1f}s 未完成"
                        )
                        if recovery_replan_count >= recovery_max_replans:
                            if not recovery_human_notice_logged:
                                recovery_human_notice_logged = True
                                if recovery_expectation_switch:
                                    waiting_for_outcome = finalize_active_recovery_attempt(
                                        0,
                                        reason="max_replans_exhausted",
                                        outcome_source="auto",
                                        followup={"kind": "return_original"},
                                    )
                                    logging.error(
                                        "恢复方案已切换 %d 次，Completion VLM 仍未确认 "
                                        "expectation=%s（%s）。需要人工干预，即将回到原始策略。",
                                        recovery_replan_count,
                                        recovery_expectation_id,
                                        reason,
                                    )
                                    if not waiting_for_outcome:
                                        capture_hold_pose(obs)
                                        send_held_pose(obs)
                                        hold_pose_this_loop = True
                                        returned_to_original_this_loop = return_to_original()
                                else:
                                    waiting_for_outcome = finalize_active_recovery_attempt(
                                        0,
                                        reason="max_replans_exhausted",
                                        outcome_source="auto",
                                        followup={"kind": "human_required_running"},
                                    )
                                    if not waiting_for_outcome:
                                        control_mode = "human_required_running"
                                    logging.error(
                                        "恢复方案已切换 %d 次且完成等待期结束（%s）。"
                                        "需要人工接管，但当前恢复策略继续执行；按 p 返回原始策略。",
                                        recovery_replan_count,
                                        reason,
                                    )
                        else:
                            trigger_events = [
                                *recovery_evidence,
                                {
                                    "source": "vlac",
                                    "kind": "stalled",
                                    "reason": (
                                        f"当前恢复语言 {recovery_plan_language_id} 的完整尝试时段"
                                        f"和完成等待期均已结束：{reason}；"
                                        "请根据当前状态重新选择恢复 language。"
                                    ),
                                    "previous_recovery_language_id": recovery_plan_language_id,
                                    "recovery_replan_index": recovery_replan_count + 1,
                                    "timestamp": now,
                                },
                            ]
                            waiting_for_outcome = finalize_active_recovery_attempt(
                                0,
                                reason="recovery_attempt_timeout",
                                outcome_source="auto",
                                followup={
                                    "kind": "recovery_replanning",
                                    "trigger_events": trigger_events,
                                    "reason": reason,
                                },
                            )
                            if not waiting_for_outcome:
                                begin_recovery_replanning(
                                    observation=obs,
                                    trigger_events=trigger_events,
                                    reason=reason,
                                )

        # Resolve a previously displayed 1/2/3 choice before processing r, so
        # selecting a language and pressing r in the same loop can switch.
        if (
            recovery_execution_enabled
            and not recovery_language_auto_select
            and control_mode == "original_running"
        ):
            pending_choice = events.get("recovery_language_choice")
            if isinstance(pending_choice, dict) and pending_recovery_label is not None:
                events["recovery_language_choice"] = None
                manual_recovery_choice = pending_choice
                logging.warning(
                    "已选择恢复语言：choice=%s, recovery_language_id=%s。"
                    "原始策略继续运行；按 r 执行切换。",
                    pending_choice.get("choice"),
                    pending_choice.get("recovery_language_id"),
                )
            elif pending_choice is not None:
                events["recovery_language_choice"] = None
                if pending_recovery_label is None:
                    logging.warning("请等待 VLM 返回建议后，再按 1/2/3 选择恢复语言。")

        if not recovery_execution_enabled:
            # Legacy advisory path: detector events may request a VLM diagnosis, but never
            # pause or change the controller (including when no recovery checkpoint exists).
            if recovery_vlm_monitor is not None:
                try:
                    recovery_vlm_monitor.update(
                        obs,
                        trigger_events=[
                            event
                            for event in intervention_events
                            if recovery_event_is_actionable(event)
                        ],
                    )
                except Exception:
                    logging.exception("Recovery VLM sampling failed; recording continues.")
        elif (
            not returned_to_original_this_loop
            and control_mode == "original_running"
            and intervention_state == INTERVENTION_STATE_POLICY
            and not return_key_pending
        ):
            actionable_events = [event for event in intervention_events if recovery_event_is_actionable(event)]
            manual_trigger_event = {
                "source": "keyboard",
                "kind": "manual_recovery_request",
                "reason": "manual recovery requested by the r key",
                "timestamp": time.monotonic(),
            }
            cooldown_active = time.monotonic() < recovery_auto_suppressed_until
            if cooldown_active and not manual_recovery_requested:
                if actionable_events and not recovery_cooldown_warning_logged:
                    recovery_cooldown_warning_logged = True
                    remaining_s = max(
                        0.0,
                        recovery_auto_suppressed_until - time.monotonic(),
                    )
                    logging.info(
                        "p 返回后的自动恢复冷却中，剩余 %.1fs；自动检测事件仅记录，手动 r 仍可用。",
                        remaining_s,
                    )
            elif episode_completion_confirmed:
                if manual_recovery_requested:
                    if recovery_language_auto_select:
                        begin_recovery_analysis(
                            source="keyboard:r",
                            trigger_events=[manual_trigger_event],
                            observation=obs,
                        )
                    elif manual_recovery_choice is not None:
                        begin_confirmed_recovery(
                            manual_recovery_choice,
                            observation=obs,
                            evidence=str((pending_recovery_label or {}).get("evidence", "")),
                        )
                    elif advisory_request_id is None and pending_recovery_label is None:
                        request_background_recovery_analysis(
                            observation=obs,
                            trigger_events=[manual_trigger_event],
                            source="keyboard:r",
                        )
                    else:
                        logging.warning(
                            "'r' 暂不切换：等待 VLM 分析完成并按 1/2/3 "
                            "选择恢复语言后，再按 r。"
                        )
            elif recovery_language_auto_select and actionable_events:
                begin_recovery_analysis(
                    source=f"automatic:{actionable_events[0].get('source', 'detector')}/"
                    f"{actionable_events[0].get('kind', 'intervention')}",
                    trigger_events=actionable_events,
                    observation=obs,
                )
            elif recovery_language_auto_select and manual_recovery_requested:
                begin_recovery_analysis(
                    source="keyboard:r",
                    trigger_events=[manual_trigger_event],
                    observation=obs,
                )
            elif not recovery_language_auto_select:
                if (
                    actionable_events
                    and advisory_request_id is None
                    and pending_recovery_label is None
                ):
                    request_background_recovery_analysis(
                        observation=obs,
                        trigger_events=actionable_events,
                        source=(
                            f"automatic:{actionable_events[0].get('source', 'detector')}/"
                            f"{actionable_events[0].get('kind', 'intervention')}"
                        ),
                    )
                if manual_recovery_requested:
                    if manual_recovery_choice is not None:
                        begin_confirmed_recovery(
                            manual_recovery_choice,
                            observation=obs,
                            evidence=str((pending_recovery_label or {}).get("evidence", "")),
                        )
                    elif advisory_request_id is None and pending_recovery_label is None:
                        request_background_recovery_analysis(
                            observation=obs,
                            trigger_events=[manual_trigger_event],
                            source="keyboard:r",
                        )
                    else:
                        logging.warning(
                            "'r' 暂不切换：原始策略继续运行；等待 VLM 分析完成并按 1/2/3 "
                            "选择恢复语言后，再按 r。"
                        )
        elif recovery_execution_enabled and manual_recovery_requested:
            logging.info("'r' ignored because control mode is %s or manual intervention is active.", control_mode)

        background_result_received_this_loop = False
        if (
            recovery_execution_enabled
            and not recovery_language_auto_select
            and control_mode == "original_running"
            and advisory_request_id is not None
        ):
            result = recovery_vlm_monitor.poll_result(advisory_request_id) if recovery_vlm_monitor else None
            if result is not None:
                advisory_request_id = None
                advisory_request_started_t = None
                if result.get("ok") and result.get("recovery_language_id") in recovery_languages:
                    pending_recovery_label = {
                        "failure_reason_id": result.get("failure_reason_id"),
                        "recovery_language_id": result["recovery_language_id"],
                        "recovery_language": recovery_languages[result["recovery_language_id"]],
                        "provider": result.get("provider", "unknown"),
                        "confidence": result.get("confidence"),
                        "evidence": result.get("evidence", ""),
                    }
                    manual_recovery_choice = None
                    events["recovery_language_choice"] = None
                    background_result_received_this_loop = True
                    log_recovery_confirmation_options(pending_recovery_label)
                    logging.warning(
                        "原始策略仍在运行。请按 1/2/3 选择恢复语言；选择后再按 r 才会暂停并切换。"
                    )
                else:
                    error = str(result.get("error", "VLM returned no valid recovery language"))
                    logging.warning(
                        "Recovery VLM 未返回合法恢复语言 (%s)；fallback 使用原始任务执行恢复策略。",
                        error,
                    )
                    begin_fallback_recovery(
                        observation=obs,
                        evidence=error,
                    )
            elif advisory_request_started_t is not None:
                timeout_s = float(
                    getattr(
                        getattr(recovery_vlm_monitor, "config", None),
                        "request_timeout_s",
                        90.0,
                    )
                )
                if time.monotonic() - advisory_request_started_t > timeout_s + 1.0:
                    advisory_request_id = None
                    advisory_request_started_t = None
                    logging.warning(
                        "Recovery VLM 后台分析超时；fallback 使用原始任务执行恢复策略。"
                    )
                    begin_fallback_recovery(
                        observation=obs,
                        evidence="Recovery VLM background analysis timed out.",
                    )

        if (
            recovery_execution_enabled
            and not recovery_language_auto_select
            and control_mode == "original_running"
        ):
            pending_choice = events.get("recovery_language_choice")
            if isinstance(pending_choice, dict) and pending_recovery_label is not None:
                events["recovery_language_choice"] = None
                if not background_result_received_this_loop:
                    manual_recovery_choice = pending_choice
                    logging.warning(
                        "已选择恢复语言：choice=%s, recovery_language_id=%s。"
                        "原始策略继续运行；按 r 执行切换。",
                        pending_choice.get("choice"),
                        pending_choice.get("recovery_language_id"),
                    )
            elif pending_choice is not None:
                events["recovery_language_choice"] = None
                if pending_recovery_label is None:
                    logging.warning("请等待 VLM 返回建议后，再按 1/2/3 选择恢复语言。")

        if recovery_execution_enabled and control_mode == "recovery_analyzing" and recovery_request_id is not None:
            result = recovery_vlm_monitor.poll_result(recovery_request_id) if recovery_vlm_monitor else None
            if result is not None:
                recovery_request_id = None
                recovery_request_started_t = None
                if result.get("ok") and result.get("recovery_language_id") in recovery_languages:
                    vlm_recovery_label = {
                        "failure_reason_id": result.get("failure_reason_id"),
                        "recovery_language_id": result["recovery_language_id"],
                        "recovery_language": recovery_languages[result["recovery_language_id"]],
                        "provider": result.get("provider", "unknown"),
                        "confidence": result.get("confidence"),
                        "evidence": result.get("evidence", ""),
                    }
                    start_recovery_policy(
                        vlm_recovery_label,
                        observation=obs,
                        evidence=str(result.get("evidence", "")),
                        selection_source="Recovery VLM",
                    )
                else:
                    error = str(result.get("error", "VLM returned no valid recovery language"))
                    logging.error(
                        "Recovery VLM 未返回合法恢复语言 (%s)；fallback 使用原始任务执行恢复策略。",
                        error,
                    )
                    start_recovery_policy(
                        None,
                        observation=obs,
                        evidence=error,
                        selection_source="Recovery fallback",
                        recovery_task_override=single_task,
                    )
            elif recovery_request_started_t is not None:
                timeout_s = float(getattr(getattr(recovery_vlm_monitor, "config", None), "request_timeout_s", 90.0))
                if time.monotonic() - recovery_request_started_t > timeout_s + 1.0:
                    recovery_request_id = None
                    recovery_request_started_t = None
                    logging.error(
                        "Recovery VLM timed out; fallback 使用原始任务执行恢复策略。"
                    )
                    start_recovery_policy(
                        None,
                        observation=obs,
                        evidence="Recovery VLM timed out.",
                        selection_source="Recovery fallback",
                        recovery_task_override=single_task,
                    )

        # Applies a pipeline to the raw robot observation, default is IdentityProcessor
        obs_processed = robot_observation_processor(obs)

        if dataset is not None:
            observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)

        # Get action from policy and/or teleop
        act_processed_policy: RobotAction | None = None
        act_processed_teleop: RobotAction | None = None
        grasp_recovery_active = (
            grasp_recovery_controller is not None
            and grasp_recovery_controller.is_active
            and control_mode == "original_running"
            and not (intervention_enabled and intervention_state == INTERVENTION_STATE_ACTIVE)
        )
        grasp_recovery_step: dict[str, Any] | None = None
        grasp_recovery_motion_active = False
        grasp_recovery_stage = ""
        grasp_recovery_attempt_id = 0
        grasp_recovery_target: str | None = None
        grasp_recovery_send_sync = False

        if (
            control_mode == "original_running"
            and not grasp_recovery_active
            and
            policy is not None
            and preprocessor is not None
            and postprocessor is not None
            and not (intervention_enabled and intervention_state == INTERVENTION_STATE_ACTIVE)
            and not hold_pose_this_loop
        ):
            policy_action = _predict_policy_action_with_acp_inference(
                observation_frame=observation_frame,
                policy=policy,
                device=get_safe_torch_device(policy.config.device),
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=policy.config.use_amp,
                task=single_task,
                robot_type=robot.robot_type,
                acp_inference=acp_inference,
                cond_runtime_state=cond_policy_runtime_state,
                uncond_runtime_state=uncond_policy_runtime_state,
            )
            act_processed_policy = make_robot_action(policy_action, dataset.features)
        elif (
            control_mode in {"recovery_running", "human_required_running"}
            and recovery_policy is not None
            and recovery_preprocessor is not None
            and recovery_postprocessor is not None
            and recovery_task is not None
        ):
            try:
                recovery_action = _predict_policy_action_with_acp_inference(
                    observation_frame=observation_frame,
                    policy=recovery_policy,
                    device=get_safe_torch_device(recovery_policy.config.device),
                    preprocessor=recovery_preprocessor,
                    postprocessor=recovery_postprocessor,
                    use_amp=recovery_policy.config.use_amp,
                    task=recovery_task,
                    robot_type=robot.robot_type,
                    acp_inference=acp_inference,
                    cond_runtime_state=recovery_cond_runtime_state,
                    uncond_runtime_state=recovery_uncond_runtime_state,
                )
                act_processed_policy = make_robot_action(recovery_action, dataset.features)
            except Exception:
                # A recovery inference failure must not escape the recording loop
                # and leave the arms at an uncontrolled last command. Freeze at a
                # fresh measured pose and require p/manual takeover.
                waiting_for_outcome = finalize_active_recovery_attempt(
                    0,
                    reason="recovery_inference_failed",
                    outcome_source="auto",
                    followup={"kind": "human_required"},
                )
                try:
                    latest_observation = robot.get_observation()
                    capture_hold_pose(latest_observation)
                except Exception:
                    logging.exception(
                        "Could not refresh the measured pose after recovery inference failed; "
                        "falling back to the last captured hold target."
                    )
                if not waiting_for_outcome:
                    control_mode = "human_required"
                act_processed_policy = None
                logging.exception("Recovery policy inference failed; holding both arms. Press p to return.")

        if recovery_execution_enabled:
            # Inference is synchronous. A key pressed during inference must discard its result
            # before dispatch; the next loop processes the request using a fresh camera frame.
            late_return = events.get("return_to_original", False) and control_mode in {
                "recovery_analyzing",
                "recovery_running",
                "recovery_replanning",
                "recovery_replan_awaiting_confirmation",
                "recovery_outcome_wait",
                "recovery_completed_hold",
                "human_required",
                "human_required_running",
            }
            late_recovery = events.get("request_recovery", False) and (
                control_mode == "original_running" and intervention_state == INTERVENTION_STATE_POLICY
                and not returned_to_original_this_loop
                and not events.get("return_to_original", False)
            )
            if late_return or late_recovery:
                current_observation = robot.get_observation()
                capture_hold_pose(current_observation)
                send_held_pose(current_observation)
                hold_pose_this_loop = True
                act_processed_policy = None

        if isinstance(teleop, Teleoperator) and (
            not recovery_execution_enabled
            or control_mode in {"original_running", "recovery_manual_takeover"}
        ):
            act = run_with_connection_retry("teleop.get_action", teleop.get_action)

            # Applies a pipeline to the raw teleop action, default is IdentityProcessor
            act_processed_teleop = teleop_action_processor((act, obs))

        elif isinstance(teleop, list) and (
            not recovery_execution_enabled
            or control_mode in {"original_running", "recovery_manual_takeover"}
        ):
            arm_action = run_with_connection_retry("teleop_arm.get_action", teleop_arm.get_action)
            arm_action = {f"arm_{k}": v for k, v in arm_action.items()}
            keyboard_action = teleop_keyboard.get_action()
            base_action = robot._from_keyboard_to_base_action(keyboard_action)
            act = {**arm_action, **base_action} if len(base_action) > 0 else arm_action
            act_processed_teleop = teleop_action_processor((act, obs))

        if (
            act_processed_policy is None
            and act_processed_teleop is None
            and control_mode == "original_running"
            and not hold_pose_this_loop
        ):
            logging.info(
                "No policy or teleoperator provided, skipping action generation."
                "This is likely to happen when resetting the environment without a teleop device."
                "The robot won't be at its rest position at the start of the next episode."
            )
            continue

        if act_processed_teleop is not None:
            last_teleop_action = act_processed_teleop
            teleop_fallback_warned = False

        policy_action_for_storage = act_processed_policy if act_processed_policy is not None else zero_policy_action

        is_intervention = 0.0
        hold_pose = recovery_execution_enabled and (
            control_mode in {
                "recovery_analyzing",
                "recovery_replanning",
                "recovery_replan_awaiting_confirmation",
                "recovery_outcome_wait",
                "recovery_completed_hold",
                "human_required",
            }
            or hold_pose_this_loop
        )
        if grasp_recovery_active:
            grasp_recovery_attempt_id = grasp_recovery_controller.current_attempt_id
            grasp_recovery_step = grasp_recovery_controller.step(obs, robot, fps=fps)
            grasp_recovery_motion_active = bool(grasp_recovery_step.get("is_grasp_motion", False))
            grasp_recovery_stage = str(grasp_recovery_step.get("stage", ""))
            grasp_recovery_target = grasp_recovery_controller.target_object
            cur_sz = (
                int(dataset.episode_buffer.get("size", 0))
                if dataset is not None and isinstance(dataset.episode_buffer, dict)
                else 0
            )
            if grasp_recovery_motion_active:
                if grasp_exec_start_frame is None:
                    grasp_exec_start_frame = cur_sz
                grasp_exec_end_frame = cur_sz + 1
            if grasp_recovery_step.get("outcome_update") is not None:
                if grasp_exec_start_frame is not None and grasp_exec_end_frame is not None:
                    backfill_grasp_recovery_outcome(
                        grasp_exec_start_frame,
                        grasp_exec_end_frame,
                        int(grasp_recovery_step["outcome_update"]),
                    )
            if grasp_recovery_step.get("handover_complete") or grasp_recovery_step.get("cancelled_to_policy"):
                grasp_exec_start_frame = None
                grasp_exec_end_frame = None
                restore_original_policy()
                capture_hold_pose(obs)
                hold_pose = True
                action_values = held_follower_action
            elif grasp_recovery_step.get("hold_pose") or grasp_recovery_step.get("action") is None:
                capture_hold_pose(obs)
                hold_pose = True
                action_values = held_follower_action
            else:
                hold_pose = False
                action_values = grasp_recovery_step["action"]
                grasp_recovery_send_sync = True
        elif hold_pose:
            if recovery_hold_refresh_pending:
                capture_hold_pose(obs)
                recovery_hold_refresh_pending = False
            elif held_follower_action is None:
                capture_hold_pose(obs)
            action_values = held_follower_action
        elif control_mode in {"recovery_running", "human_required_running"}:
            if act_processed_policy is not None:
                action_values = act_processed_policy
            else:
                capture_hold_pose(obs)
                hold_pose = True
                control_mode = "human_required"
                logging.error("Recovery policy produced no action; holding current posture. Press p or i.")
                action_values = held_follower_action
        elif intervention_enabled and intervention_state == INTERVENTION_STATE_ACTIVE:
            is_intervention = 1.0
            if act_processed_teleop is not None:
                action_values = act_processed_teleop
            elif last_teleop_action is not None:
                action_values = last_teleop_action
                if not teleop_fallback_warned:
                    logging.warning(
                        "Intervention is active but no fresh teleop action is available; reusing last teleop action."
                    )
                    teleop_fallback_warned = True
            elif act_processed_policy is not None:
                action_values = act_processed_policy
                if not teleop_fallback_warned:
                    logging.warning(
                        "Intervention is active but teleop action is unavailable; falling back to policy action."
                    )
                    teleop_fallback_warned = True
            else:
                action_values = zero_policy_action
                if not teleop_fallback_warned:
                    logging.warning(
                        "Intervention is active but no teleop/policy action is available; sending zero action."
                    )
                    teleop_fallback_warned = True
        else:
            action_values = act_processed_policy if act_processed_policy is not None else act_processed_teleop

        # Applies a pipeline to the action, default is IdentityProcessor
        robot_action_to_send = robot_action_processor((action_values, obs))

        # Send action to robot
        # Action can eventually be clipped using `max_relative_target`,
        # so action actually sent is saved in the dataset. action = postprocessor.process(action)
        # TODO(steven, pepijn, adil): we should use a pipeline step to clip the action, so the sent action is the action that we input to the robot.
        selected_from_policy = act_processed_policy is not None and action_values is act_processed_policy
        recovery_policy_action_active = (
            recovery_execution_enabled
            and dataset is not None
            and isinstance(dataset.episode_buffer, dict)
            and control_mode in {"recovery_running", "human_required_running"}
            and selected_from_policy
            and not hold_pose
        )
        sync_policy_action = selected_from_policy and control_mode in {
            "original_running",
            "recovery_running",
            "human_required_running",
        }
        if hold_pose:
            _sent_action = send_held_pose(obs, processed_action=robot_action_to_send)
        elif policy_sync_executor is not None and (
            grasp_recovery_send_sync
            or (
                sync_policy_action
                and (control_mode == "original_running" or recovery_execution_enabled)
            )
        ):
            _sent_action = run_with_connection_retry(
                "policy_sync_executor.send_action",
                lambda robot_action_to_send=robot_action_to_send: policy_sync_executor.send_action(
                    robot_action_to_send
                ),
            )
        else:
            _sent_action = run_with_connection_retry(
                "robot.send_action",
                lambda robot_action_to_send=robot_action_to_send: robot.send_action(robot_action_to_send),
            )

        # Write to dataset
        if dataset is not None:
            recorded_action = (
                dataset.prepare_action_for_dataset(action_values)
                if hasattr(dataset, "prepare_action_for_dataset")
                else action_values
            )
            action_frame = build_dataset_frame(dataset.features, recorded_action, prefix=ACTION)
            policy_action_frame = build_dataset_frame(
                dataset.features, policy_action_for_storage, prefix="complementary_info.policy_action"
            )
            frame = {
                **observation_frame,
                **action_frame,
                **policy_action_frame,
                "task": (
                    recovery_task
                    if recovery_task is not None and control_mode != "original_running"
                    else single_task
                ),
            }

            recorded_frame_index = (
                int(dataset.episode_buffer.get("size", 0))
                if isinstance(dataset.episode_buffer, dict)
                else 0
            )
            if recovery_policy_action_active:
                if active_recovery_attempt is None:
                    recovery_attempt_sequence += 1
                    active_recovery_attempt = {
                        "attempt_id": recovery_attempt_sequence,
                        "recovery_language_id": (
                            selected_recovery_label.get("recovery_language_id")
                            if selected_recovery_label is not None
                            else None
                        ),
                        "start_frame": None,
                        "end_frame": None,
                    }
                if active_recovery_attempt["start_frame"] is None:
                    active_recovery_attempt["start_frame"] = recorded_frame_index
                active_recovery_attempt["end_frame"] = recorded_frame_index + 1

            if "complementary_info.is_intervention" in dataset.features:
                frame["complementary_info.is_intervention"] = np.array([is_intervention], dtype=np.float32)
            if "complementary_info.is_recoverypolicy" in dataset.features:
                frame["complementary_info.is_recoverypolicy"] = np.array(
                    [1.0 if (recovery_policy_action_active or grasp_recovery_motion_active) else 0.0],
                    dtype=np.float32,
                )
            if "complementary_info.recovery_attempt_id" in dataset.features:
                frame["complementary_info.recovery_attempt_id"] = np.array(
                    [
                        grasp_recovery_attempt_id
                        if grasp_recovery_motion_active
                        else (
                            active_recovery_attempt["attempt_id"]
                            if recovery_policy_action_active and active_recovery_attempt is not None
                            else 0
                        )
                    ],
                    dtype=np.int64,
                )
            if "complementary_info.is_recovery_success" in dataset.features:
                initial_recovery_success = (
                    int(grasp_recovery_step["outcome_update"])
                    if grasp_recovery_motion_active
                    and grasp_recovery_step is not None
                    and grasp_recovery_step.get("outcome_update") is not None
                    else -1
                )
                frame["complementary_info.is_recovery_success"] = np.array(
                    [initial_recovery_success], dtype=np.int64
                )
            if "complementary_info.state" in dataset.features:
                frame["complementary_info.state"] = np.array(
                    [
                        INTERVENTION_STATE_ACTIVE
                        if (
                            grasp_recovery_active
                            or control_mode in {
                                "recovery_analyzing",
                                "recovery_running",
                                "recovery_replanning",
                                "recovery_replan_awaiting_confirmation",
                                "recovery_outcome_wait",
                                "recovery_completed_hold",
                                "human_required",
                                "human_required_running",
                            }
                        )
                        else intervention_state
                    ],
                    dtype=np.float32,
                )
            if "complementary_info.recovery_language_id" in dataset.features:
                frame["complementary_info.recovery_language_id"] = (
                    (
                        f"grasp_policy:{grasp_recovery_stage}"
                        if grasp_recovery_motion_active
                        else f"recovery_hold:{grasp_recovery_stage}"
                    )
                    if grasp_recovery_active
                    else (
                        selected_recovery_label.get("recovery_language_id", "")
                        if selected_recovery_label is not None
                        else ""
                    )
                )
            if "complementary_info.recovery_language" in dataset.features:
                frame["complementary_info.recovery_language"] = (
                    (
                        (
                            grasp_recovery_controller.format_recovery_language(grasp_recovery_target)
                            if grasp_recovery_controller is not None
                            else "grasp_policy"
                        )
                        if grasp_recovery_motion_active
                        else "recovery_hold"
                    )
                    if grasp_recovery_active
                    else (
                        selected_recovery_label.get("recovery_language", "")
                        if selected_recovery_label is not None
                        else ""
                    )
                )
            if "complementary_info.collector_policy_id" in dataset.features:
                frame["complementary_info.collector_policy_id"] = (
                    (
                        grasp_recovery_controller.config.collector_policy_id
                        if grasp_recovery_motion_active
                        else grasp_recovery_controller.config.hold_collector_policy_id
                    )
                    if grasp_recovery_active
                    else resolve_collector_policy_id(
                        intervention_enabled=intervention_enabled,
                        is_intervention=bool(is_intervention),
                        selected_from_policy=selected_from_policy,
                        policy_id=collector_policy_id_policy,
                        human_id=collector_policy_id_human,
                    )
                )
            dataset.add_frame(frame)

        if display_data:
            log_rerun_data(
                observation=obs_processed, action=action_values, compress_images=display_compressed_images
            )

        if intervention_state == INTERVENTION_STATE_RELEASE:
            intervention_state = INTERVENTION_STATE_POLICY

        dt_s = time.perf_counter() - start_loop_t
        precise_sleep(max(1 / fps - dt_s, 0.0))

        timestamp = time.perf_counter() - start_episode_t

    finalize_active_recovery_attempt(
        -1,
        reason="episode_ended",
        outcome_source="auto",
    )
    if pending_recovery_outcome is not None:
        logging.warning(
            "Recovery attempt %s remains pending at episode end; "
            "it will stay is_recovery_success=-1.",
            pending_recovery_outcome["attempt_id"],
        )

    if recovery_intervention_start is not None:
        end_frame = (
            int(dataset.episode_buffer["size"])
            if dataset is not None and dataset.episode_buffer is not None
            else recovery_intervention_start
        )
        finalize_recovery_intervention(end_frame, status="episode_ended")

    # A new episode must always begin with the original policy on its configured
    # inference device, even if the preceding episode ended during recovery.
    if recovery_execution_enabled:
        try:
            restore_original_policy()
        except Exception:
            logging.exception(
                "Could not restore original policy at episode end; the next episode cannot safely start."
            )
            raise
