#!/usr/bin/env python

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

import logging
import time
from functools import cached_property
from typing import Any

from lerobot.processor import RobotAction
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.piper_sdk import (
    PIPER_ACTION_KEYS,
    PIPER_JOINT_ACTION_KEYS,
    PIPER_JOINT_NAMES,
    PIPER_ROLE_FOLLOWER,
    PIPER_ROLE_LEADER,
    get_piper_sdk,
    milli_to_unit,
    parse_piper_log_level,
    resolve_piper_can_interface,
    set_piper_role,
    unit_to_milli,
    wait_enable_piper,
)

from ..teleoperator import Teleoperator
from .config_piper_leader import PiperLeaderConfig, PiperXLeaderConfig

logger = logging.getLogger(__name__)


class PiperLeader(Teleoperator):
    """Piper leader arm used as a teleoperator through Piper SDK CAN messages."""

    config_class = PiperLeaderConfig
    name = "piper_leader"

    def __init__(self, config: PiperLeaderConfig | PiperXLeaderConfig):
        self.id = config.id
        self.config = config
        self._is_connected = False
        self._manual_control_enabled: bool | None = None
        self._follower_role_configured = False
        self._manual_action: RobotAction | None = None
        self._last_control_joint_timestamp = 0.0
        self._last_control_gripper_timestamp = 0.0
        self._last_mode_refresh_t = 0.0

        interface_cls, _ = get_piper_sdk()
        self.arm = interface_cls(
            can_name=resolve_piper_can_interface(self.config.port),
            judge_flag=self.config.judge_flag,
            can_auto_init=self.config.can_auto_init,
            logger_level=parse_piper_log_level(self.config.log_level),
        )

    @cached_property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(PIPER_ACTION_KEYS, float)

    @cached_property
    def feedback_features(self) -> dict[str, type]:
        return dict.fromkeys(PIPER_ACTION_KEYS, float)

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        self.arm.ConnectPort()
        if self.config.startup_sleep_s > 0:
            time.sleep(self.config.startup_sleep_s)

        self._is_connected = True
        self._manual_control_enabled = None
        self._follower_role_configured = False
        self._manual_action = None
        try:
            self.configure()
        except Exception:
            self.arm.DisconnectPort()
            self._is_connected = False
            self._manual_control_enabled = None
            self._manual_action = None
            raise

        logger.info("%s connected.", self)

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def _send_command_mode(self) -> None:
        mit_mode = 0xAD if self.config.command_high_follow else 0x00
        self.arm.MotionCtrl_2(0x01, 0x01, self.config.command_speed_ratio, mit_mode)
        self._last_mode_refresh_t = time.monotonic()

    def _refresh_command_mode_if_needed(self) -> None:
        interval_s = self.config.mode_refresh_interval_s
        if interval_s <= 0:
            return
        now = time.monotonic()
        if now - self._last_mode_refresh_t >= interval_s:
            self._send_command_mode()

    def _send_gripper_ctrl(self, gripper_pos_raw: int, enabled: bool) -> None:
        self.arm.GripperCtrl(
            gripper_pos_raw,
            self.config.gripper_effort_default if enabled else 0,
            self.config.gripper_status_code if enabled else 0x00,
            0x00,
        )

    def _set_gripper_enabled(self, enabled: bool) -> None:
        gripper_pos_raw = 0
        try:
            gripper_msg = self.arm.GetArmGripperMsgs()
            gripper_state = getattr(gripper_msg, "gripper_state", None)
            if gripper_state is not None:
                gripper_pos_raw = abs(int(getattr(gripper_state, "grippers_angle", 0)))
        except Exception:
            logger.debug("Could not read current gripper angle before setting enable=%s.", enabled)
        self._send_gripper_ctrl(gripper_pos_raw, enabled)

    @staticmethod
    def _drag_teach_mode_confirmed(status: Any) -> bool:
        feedback = status.arm_status
        # 0x2A1 reports the control channel and teaching state separately.
        # The observed firmware keeps ctrl_mode=CAN while teach_status=RECORDING.
        return (
            int(feedback.ctrl_mode) in (0x01, 0x02)
            and int(feedback.teach_status) == 0x01
            and int(feedback.arm_status) in (0x00, 0x0B)
            and int(feedback.err_code) == 0
        )

    def _command_mode_confirmed(self, status: Any) -> bool:
        feedback = status.arm_status
        if int(feedback.ctrl_mode) != 0x01:
            return False
        return (
            int(feedback.teach_status) in (0x00, 0x02)
            and int(feedback.arm_status) == 0x00
            and int(feedback.err_code) == 0
        )

    @staticmethod
    def _format_control_status(status: Any) -> str:
        feedback = status.arm_status
        return (
            f"ctrl_mode=0x{int(feedback.ctrl_mode):02X}, "
            f"teach_status=0x{int(feedback.teach_status):02X}, "
            f"arm_status=0x{int(feedback.arm_status):02X}, "
            f"err_code=0x{int(feedback.err_code):04X}, "
            f"status_timestamp={status.time_stamp}"
        )

    def _stop_teaching(self, settle_s: float) -> None:
        self.arm.MotionCtrl_1(0x00, 0x00, 0x02)
        time.sleep(settle_s)
        self.arm.MotionCtrl_1(0x00, 0x00, 0x00)
        time.sleep(settle_s)

    def _prepare_command_mode(self, enable_timeout_s: float) -> None:
        if self.config.manual_control_mode == "drag_teach":
            if not self._follower_role_configured:
                set_piper_role(self.arm, PIPER_ROLE_FOLLOWER)
            self.arm.MotionCtrl_1(0x00, 0x00, 0x02)
            self._send_command_mode()
        else:
            self._stop_teaching(0.15)
            set_piper_role(self.arm, PIPER_ROLE_FOLLOWER)
            time.sleep(0.25)
            self.arm.MotionCtrl_2(0x01, 0x01, min(15, self.config.command_speed_ratio), 0x00)
            time.sleep(0.1)
        if not wait_enable_piper(self.arm, enable_timeout_s):
            raise RuntimeError(
                f"[{self.config.port}] Piper leader did not enable after switching to follower role."
            )
        if self.config.manual_control_mode != "drag_teach":
            time.sleep(0.15)

    def _enter_command_mode(self) -> None:
        status_timestamp = self.arm.GetArmStatus().time_stamp
        self._prepare_command_mode(self.config.enable_timeout_s)
        deadline = time.monotonic() + self.config.enable_timeout_s
        attempts = 1
        while True:
            retry_at = min(deadline, time.monotonic() + 0.1)
            while True:
                status = self.arm.GetArmStatus()
                if status.time_stamp > status_timestamp and self._command_mode_confirmed(status):
                    self._follower_role_configured = True
                    if self.config.manual_control_mode != "drag_teach":
                        self._send_command_mode()
                    logger.info(
                        "[%s] Piper leader CAN control mode confirmed (attempts=%d, %s).",
                        self.config.port,
                        attempts,
                        self._format_control_status(status),
                    )
                    return
                remaining_s = retry_at - time.monotonic()
                if remaining_s <= 0:
                    break
                time.sleep(min(0.01, remaining_s))

            if time.monotonic() >= deadline:
                hint = "Check the reported teaching state and arm faults before retrying."
                if status.time_stamp <= status_timestamp:
                    hint = (
                        "No fresh status was received after exiting teaching and restoring the follower role. "
                        "Check the CAN connection and the arm's current control state."
                    )
                raise RuntimeError(
                    f"[{self.config.port}] Piper leader did not confirm CAN control mode "
                    f"({self._format_control_status(status)}, previous_timestamp={status_timestamp}). "
                    f"{hint}"
                )
            if attempts == 1:
                logger.warning(
                    "[%s] Piper leader has not confirmed CAN control mode (%s); "
                    "retrying control-mode transition.",
                    self.config.port,
                    self._format_control_status(status),
                )
            attempts += 1
            self._prepare_command_mode(max(0.0, deadline - time.monotonic()))

    def _enter_drag_teach_mode(self) -> None:
        if not self._follower_role_configured:
            self._enter_command_mode()

        status_timestamp = self.arm.GetArmStatus().time_stamp
        deadline = time.monotonic() + self.config.enable_timeout_s
        while True:
            # The SDK documents 0x01/0x02 as entering/exiting runtime drag teaching.
            # Never use emergency-stop recovery here: ResetPiper can drop the arm.
            self.arm.MotionCtrl_1(0x00, 0x00, 0x01)
            retry_at = min(deadline, time.monotonic() + 0.1)
            while True:
                status = self.arm.GetArmStatus()
                if status.time_stamp > status_timestamp and self._drag_teach_mode_confirmed(status):
                    logger.info(
                        "[%s] Piper leader drag teaching mode confirmed (%s).",
                        self.config.port,
                        self._format_control_status(status),
                    )
                    return
                remaining_s = retry_at - time.monotonic()
                if remaining_s <= 0:
                    break
                time.sleep(min(0.01, remaining_s))
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"[{self.config.port}] Piper leader did not confirm drag teaching mode "
                    f"({self._format_control_status(status)}, previous_timestamp={status_timestamp}). "
                    "Check the reported teaching state, arm faults, and firmware support for "
                    "MotionCtrl_1 drag teaching; no hardware leader-role fallback was attempted."
                )

    def set_manual_control(self, enabled: bool) -> None:
        if not self._is_connected:
            raise RuntimeError(f"{self} is not connected.")
        if enabled == self._manual_control_enabled:
            if enabled and self.config.manual_control_mode != "drag_teach":
                return
            status = self.arm.GetArmStatus()
            confirmed = (
                self._drag_teach_mode_confirmed(status) if enabled else self._command_mode_confirmed(status)
            )
            if status.time_stamp > 0 and confirmed:
                return
            logger.warning(
                "[%s] Piper leader left the requested control mode; restoring manual_control=%s.",
                self.config.port,
                enabled,
            )

        self._manual_control_enabled = None
        if enabled:
            self._manual_action = None
            seed_action = None
            joint_timestamp = self.arm.GetArmJointMsgs().time_stamp
            gripper_timestamp = self.arm.GetArmGripperMsgs().time_stamp if self.config.sync_gripper else 0.0
            if self.config.manual_control_mode == "drag_teach":
                self._enter_drag_teach_mode()
                seed_action = self._wait_for_feedback_action(joint_timestamp, gripper_timestamp)
                if self.config.sync_gripper:
                    self._set_gripper_enabled(False)
            else:
                self._stop_teaching(0.1)
                set_piper_role(self.arm, PIPER_ROLE_FOLLOWER)
                time.sleep(0.2)
                seed_action = self._wait_for_feedback_action(joint_timestamp, gripper_timestamp)

            if seed_action is None:
                raise RuntimeError(
                    f"[{self.config.port}] no complete fresh Piper feedback received while initializing "
                    "manual control."
                )

            self._manual_action = seed_action
            self._last_control_joint_timestamp = self.arm.GetArmJointCtrl().time_stamp
            self._last_control_gripper_timestamp = (
                self.arm.GetArmGripperCtrl().time_stamp if self.config.sync_gripper else 0.0
            )
            if self.config.manual_control_mode != "drag_teach":
                set_piper_role(self.arm, PIPER_ROLE_LEADER)
                self._follower_role_configured = False
                time.sleep(0.2)
                self.arm.MotionCtrl_1(0x00, 0x00, 0x01)
                time.sleep(0.2)
        else:
            self._manual_action = None
            self._enter_command_mode()
            if self.config.sync_gripper:
                self._set_gripper_enabled(True)

        self._manual_control_enabled = enabled

    def configure(self) -> None:
        logger.info("[%s] Piper manual control mode: %s.", self.config.port, self.config.manual_control_mode)
        self.set_manual_control(self.config.manual_control)

    def _read_joint_from_feedback(self, after_timestamp: float = 0.0) -> dict[str, float] | None:
        message = self.arm.GetArmJointMsgs()
        if message.time_stamp <= after_timestamp:
            return None
        return {
            f"{joint_name}.pos": milli_to_unit(getattr(message.joint_state, joint_name))
            for joint_name in PIPER_JOINT_NAMES
        }

    def _read_gripper_from_feedback(self, after_timestamp: float = 0.0) -> float | None:
        message = self.arm.GetArmGripperMsgs()
        if message.time_stamp <= after_timestamp:
            return None
        return abs(milli_to_unit(message.gripper_state.grippers_angle))

    def _wait_for_feedback_action(
        self, joint_timestamp: float, gripper_timestamp: float
    ) -> RobotAction | None:
        # SDK getters retain messages from earlier roles/episodes. Seed manual
        # control only after both joint and gripper feedback have advanced.
        deadline = time.monotonic() + self.config.enable_timeout_s
        while True:
            action = self._read_joint_from_feedback(joint_timestamp)
            gripper_pos = (
                self._read_gripper_from_feedback(gripper_timestamp) if self.config.sync_gripper else 0.0
            )
            if action is not None and gripper_pos is not None:
                action["gripper.pos"] = gripper_pos
                return action
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.01)

    def _read_manual_action(self) -> RobotAction:
        if self._manual_action is None:
            return {}

        joint_message = self.arm.GetArmJointCtrl()
        if joint_message.time_stamp > 0 and joint_message.time_stamp != self._last_control_joint_timestamp:
            self._manual_action.update(
                {
                    f"{joint_name}.pos": milli_to_unit(getattr(joint_message.joint_ctrl, joint_name))
                    for joint_name in PIPER_JOINT_NAMES
                }
            )
            self._last_control_joint_timestamp = joint_message.time_stamp

        if self.config.sync_gripper:
            gripper_message = self.arm.GetArmGripperCtrl()
            if (
                gripper_message.time_stamp > 0
                and gripper_message.time_stamp != self._last_control_gripper_timestamp
            ):
                self._manual_action["gripper.pos"] = abs(
                    milli_to_unit(gripper_message.gripper_ctrl.grippers_angle)
                )
                self._last_control_gripper_timestamp = gripper_message.time_stamp

        return dict(self._manual_action)

    def _read_raw_action(self) -> RobotAction:
        if self._manual_control_enabled is True and self.config.manual_control_mode != "drag_teach":
            return self._read_manual_action()
        elif self._manual_control_enabled is not None:
            action = self._read_joint_from_feedback()
            gripper_pos = self._read_gripper_from_feedback() if self.config.sync_gripper else None
        else:
            raise RuntimeError(f"[{self.config.port}] Piper leader control mode is unknown.")

        if action is None:
            return {}
        if self.config.sync_gripper:
            if gripper_pos is None:
                return {}
            action["gripper.pos"] = gripper_pos
        else:
            action["gripper.pos"] = 0.0
        return action

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        return self._read_raw_action()

    @check_if_not_connected
    def send_feedback(self, feedback: dict[str, Any]) -> None:
        self.set_manual_control(False)
        self._refresh_command_mode_if_needed()

        joint_keys = PIPER_JOINT_ACTION_KEYS
        has_all_joints = all(key in feedback for key in joint_keys)
        if has_all_joints:
            joint_targets = [feedback[key] for key in joint_keys]
            joint_commands = [unit_to_milli(value) for value in joint_targets]
            self.arm.JointCtrl(*joint_commands)

        if self.config.sync_gripper and "gripper.pos" in feedback:
            gripper_pos_raw = unit_to_milli(feedback["gripper.pos"])
            self._send_gripper_ctrl(gripper_pos_raw, enabled=True)

    @check_if_not_connected
    def disconnect(self) -> None:
        try:
            self.set_manual_control(True)
            if self.config.disable_on_disconnect:
                self.arm.DisableArm(7)
        finally:
            self.arm.DisconnectPort()
            self._is_connected = False
            self._manual_control_enabled = None
            self._manual_action = None
            logger.info("%s disconnected.", self)


class PiperXLeader(PiperLeader):
    config_class = PiperXLeaderConfig
    name = "piperx_leader"
