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

import logging
import json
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
from lerobot.teleoperators import Teleoperator, koch_leader, omx_leader, so_leader
from lerobot.teleoperators.keyboard.teleop_keyboard import KeyboardTeleop
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.recording_annotations import resolve_collector_policy_id
from lerobot.utils.recovery_language import RECOVERY_LANGUAGE_CHOICES, RECOVERY_LANGUAGES, build_recovery_task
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
    recovery_language_labeling_enabled: bool = False,
    recovery_language_labeling_source: str = "human",
    recovery_language_labeling_output_path: str = "./outputs/recovery_human_labels.jsonl",
    communication_retry_timeout_s: float = 2.0,
    communication_retry_interval_s: float = 0.1,
):
    if acp_inference is None:
        acp_inference = ACPInferenceConfig()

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
    has_teleop = isinstance(teleop, (Teleoperator, list))
    intervention_enabled = intervention_state_machine_enabled and policy is not None and has_teleop
    intervention_state = INTERVENTION_STATE_POLICY
    last_teleop_action: RobotAction | None = None
    teleop_fallback_warned = False
    recovery_intervention_start: int | None = None
    recovery_intervention_id = 0
    selected_recovery_label: dict[str, Any] | None = None

    def recovery_label_choice(label: dict[str, Any] | None) -> int | None:
        if label is None:
            return None
        recovery_language_id = label.get("recovery_language_id")
        return next(
            (
                choice
                for choice, (_, language_id) in RECOVERY_LANGUAGE_CHOICES.items()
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
                build_recovery_task(single_task, label["recovery_language_id"])
                if label and single_task and label.get("recovery_language_id") in RECOVERY_LANGUAGES
                else single_task
            ),
            "vlm_provider": label.get("provider") if label else None,
        }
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
            recovery_task = build_recovery_task(single_task or "", label["recovery_language_id"])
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

    if policy is None:
        # During reset/teleop-only loops keep leader backdrivable for manual dragging.
        set_teleop_manual_control(True)

    # Reset policy and processor if they are provided
    if policy is not None and preprocessor is not None and postprocessor is not None:
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

    cond_policy_runtime_state: dict[str, Any] | None = None
    uncond_policy_runtime_state: dict[str, Any] | None = None
    if policy is not None and acp_inference.enable and acp_inference.use_cfg:
        cond_policy_runtime_state = _capture_policy_runtime_state(policy)
        uncond_policy_runtime_state = _capture_policy_runtime_state(policy)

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

    timestamp = 0
    start_episode_t = time.perf_counter()
    while timestamp < control_time_s:
        start_loop_t = time.perf_counter()

        if events["exit_early"]:
            events["exit_early"] = False
            break

        if events.get("toggle_intervention", False):
            events["toggle_intervention"] = False
            if intervention_enabled:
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
                            logging.warning(
                                "Manual recovery started. Select recovery language: "
                                "1=GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE, "
                                "2=UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE, "
                                "3=REGRASP_KETTLE_AND_CENTER_ON_PLATE."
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
                        logging.warning(
                            "Recovery language is not selected. Press 1, 2, or 3 before pressing 'i' again."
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

        # The monitor only consumes existing RGB observations; it never opens a camera.
        intervention_events = []
        if vlac_detector is not None:
            vlac_detector.update(
                obs,
                policy_active=(
                    policy is not None
                    and preprocessor is not None
                    and postprocessor is not None
                    and not (intervention_enabled and intervention_state == INTERVENTION_STATE_ACTIVE)
                ),
            )
            drain_events = getattr(vlac_detector, "drain_intervention_events", None)
            if callable(drain_events):
                intervention_events = drain_events()

        # Advisory Qwen monitor reuses the frames already captured by the robot cameras and
        # only analyzes the current single head image when VLAC/SAM2 has emitted a new intervention event.
        if recovery_vlm_monitor is not None:
            try:
                recovery_vlm_monitor.update(obs, trigger_events=intervention_events)
            except Exception:
                logging.exception("Recovery VLM sampling failed; recording continues.")

        # Applies a pipeline to the raw robot observation, default is IdentityProcessor
        obs_processed = robot_observation_processor(obs)

        if dataset is not None:
            observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)

        # Get action from policy and/or teleop
        act_processed_policy: RobotAction | None = None
        act_processed_teleop: RobotAction | None = None
        if (
            policy is not None
            and preprocessor is not None
            and postprocessor is not None
            and not (intervention_enabled and intervention_state == INTERVENTION_STATE_ACTIVE)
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

        if isinstance(teleop, Teleoperator):
            act = run_with_connection_retry("teleop.get_action", teleop.get_action)

            # Applies a pipeline to the raw teleop action, default is IdentityProcessor
            act_processed_teleop = teleop_action_processor((act, obs))

        elif isinstance(teleop, list):
            arm_action = run_with_connection_retry("teleop_arm.get_action", teleop_arm.get_action)
            arm_action = {f"arm_{k}": v for k, v in arm_action.items()}
            keyboard_action = teleop_keyboard.get_action()
            base_action = robot._from_keyboard_to_base_action(keyboard_action)
            act = {**arm_action, **base_action} if len(base_action) > 0 else arm_action
            act_processed_teleop = teleop_action_processor((act, obs))

        if act_processed_policy is None and act_processed_teleop is None:
            logging.info(
                "No policy or teleoperator provided, skipping action generation."
                "This is likely to happen when resetting the environment without a teleop device."
                "The robot won't be at its rest position at the start of the next episode."
            )
            continue

        if act_processed_teleop is not None:
            last_teleop_action = act_processed_teleop
            teleop_fallback_warned = False

        policy_action_for_storage = (
            act_processed_policy if act_processed_policy is not None else zero_policy_action
        )

        is_intervention = 0.0
        if intervention_enabled and intervention_state == INTERVENTION_STATE_ACTIVE:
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
        if policy_sync_executor is not None and selected_from_policy:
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
            frame = {**observation_frame, **action_frame, **policy_action_frame, "task": single_task}

            if "complementary_info.is_intervention" in dataset.features:
                frame["complementary_info.is_intervention"] = np.array([is_intervention], dtype=np.float32)
            if "complementary_info.state" in dataset.features:
                frame["complementary_info.state"] = np.array([intervention_state], dtype=np.float32)
            if "complementary_info.recovery_language_id" in dataset.features:
                frame["complementary_info.recovery_language_id"] = ""
            if "complementary_info.recovery_language" in dataset.features:
                frame["complementary_info.recovery_language"] = ""
            if "complementary_info.collector_policy_id" in dataset.features:
                frame["complementary_info.collector_policy_id"] = resolve_collector_policy_id(
                    intervention_enabled=intervention_enabled,
                    is_intervention=bool(is_intervention),
                    selected_from_policy=selected_from_policy,
                    policy_id=collector_policy_id_policy,
                    human_id=collector_policy_id_human,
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

    if recovery_intervention_start is not None:
        end_frame = (
            int(dataset.episode_buffer["size"])
            if dataset is not None and dataset.episode_buffer is not None
            else recovery_intervention_start
        )
        finalize_recovery_intervention(end_frame, status="episode_ended")
