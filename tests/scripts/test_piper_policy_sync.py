# ruff: noqa: N802
from types import SimpleNamespace
from unittest.mock import Mock

import draccus
import pytest
import torch

import lerobot.teleoperators.piper_leader.piper_leader as piper_leader_module
from lerobot.scripts import recording_loop
from lerobot.scripts.recording_hil import PolicySyncDualArmExecutor
from lerobot.teleoperators.piper_leader import PiperLeader, PiperLeaderConfig
from lerobot.utils.piper_sdk import PIPER_ACTION_KEYS, PIPER_ROLE_FOLLOWER, PIPER_ROLE_LEADER
from tests.test_piper_teleop import FakeLogLevel, FakePiperInterface, patch_fake_sdk


class OrderedRolePiperInterface(FakePiperInterface):
    """Exercise the settling and teaching-exit requirements of the pistar sequence."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hardware_leader = False
        self.manual_drag_enabled = False
        self.stop_at = None
        self.close_at = None
        self.follower_at = None
        self.normal_mode_at = None
        self.ready_at = float("inf")

    def MotionCtrl_1(self, *args):
        super().MotionCtrl_1(*args)
        now = piper_leader_module.time.monotonic()
        if args[2] == 2:
            self.stop_at = now
            self.close_at = None
            self.manual_drag_enabled = False
        elif args[2] == 0 and self.stop_at is not None and now - self.stop_at >= 0.1 - 1e-9:
            self.close_at = now
        elif args[2] == 1 and self.hardware_leader:
            self.manual_drag_enabled = True
            self.stop_at = None
            self.close_at = None

    def MasterSlaveConfig(self, *args):
        now = piper_leader_module.time.monotonic()
        if args[0] == PIPER_ROLE_FOLLOWER:
            if self.hardware_leader and (self.close_at is None or now - self.close_at < 0.1 - 1e-9):
                self.role_commands.append(args)
                self.command_log.append(("role", args))
                return
            super().MasterSlaveConfig(*args)
            self.hardware_leader = False
            self.follower_at = now
            self.normal_mode_at = None
            self.ready_at = float("inf")
        else:
            assert args[0] == PIPER_ROLE_LEADER
            assert self.follower_at is not None and now - self.follower_at >= 0.2 - 1e-9
            super().MasterSlaveConfig(*args)
            self.hardware_leader = True

    def MotionCtrl_2(self, *args):
        now = piper_leader_module.time.monotonic()
        if self.hardware_leader or (self.follower_at is not None and now - self.follower_at < 0.25 - 1e-9):
            self.mode_commands.append(args)
            self.command_log.append(("motion_mode", args))
            return
        super().MotionCtrl_2(*args)
        if args[3] == 0 and self.normal_mode_at is None:
            self.normal_mode_at = now

    def EnablePiper(self):
        result = super().EnablePiper()
        now = piper_leader_module.time.monotonic()
        if self.normal_mode_at is not None and now - self.normal_mode_at >= 0.1 - 1e-9:
            self.ready_at = now + 0.15
        return result

    def GetArmStatus(self):
        if self.hardware_leader:
            return self._arm_status
        status = super().GetArmStatus()
        status.arm_status.ctrl_mode = 1 if piper_leader_module.time.monotonic() >= self.ready_at - 1e-9 else 0
        return status

    def GetArmJointMsgs(self):
        if self.hardware_leader:
            return self._joint_state
        return super().GetArmJointMsgs()

    def GetArmGripperMsgs(self):
        if self.hardware_leader:
            return self._gripper_state
        return super().GetArmGripperMsgs()

    def JointCtrl(self, *args):
        assert not self.hardware_leader
        assert piper_leader_module.time.monotonic() >= self.ready_at - 1e-9
        super().JointCtrl(*args)


@pytest.mark.parametrize("parallel_dispatch", [False, True])
@pytest.mark.parametrize(
    ("manual_control_mode", "dropped_command"),
    [
        ("hardware_leader", "stop"),
        ("hardware_leader", "close"),
        ("hardware_leader", "role"),
        ("drag_teach", "stop"),
    ],
)
def test_policy_mirroring_survives_reset_and_intervention(
    monkeypatch, parallel_dispatch, manual_control_mode, dropped_command
):
    patch_fake_sdk(monkeypatch)
    if manual_control_mode == "hardware_leader":
        monkeypatch.setattr(
            piper_leader_module, "get_piper_sdk", lambda: (OrderedRolePiperInterface, FakeLogLevel)
        )
    teleop = PiperLeader(
        PiperLeaderConfig(
            port="can1",
            startup_sleep_s=0,
            enable_timeout_s=3.0,
            manual_control_mode=manual_control_mode,
        )
    )
    teleop.connect()
    frames = []
    sent_actions = []
    events = {"exit_early": False, "toggle_intervention": False}
    features = {
        name: {"dtype": "float32", "shape": (7,), "names": list(PIPER_ACTION_KEYS)}
        for name in ("observation.state", "action", "complementary_info.policy_action")
    }
    features["complementary_info.is_intervention"] = {}
    features["complementary_info.state"] = {}
    dataset = SimpleNamespace(fps=30, features=features, add_frame=frames.append)
    robot = SimpleNamespace(
        robot_type="piper_follower",
        action_features=dict.fromkeys(PIPER_ACTION_KEYS, float),
        get_observation=lambda: dict.fromkeys(PIPER_ACTION_KEYS, 0.0),
    )

    def send_action(action):
        sent_actions.append(dict(action))
        return action

    robot.send_action = send_action
    policy = SimpleNamespace(config=SimpleNamespace(device="cpu", use_amp=False), reset=Mock())
    processor = Mock(side_effect=lambda value: value)
    policy_values = iter([1.0, 2.0, 3.0])
    monkeypatch.setattr(
        recording_loop,
        "_predict_policy_action_with_acp_inference",
        lambda **kwargs: torch.full((1, 7), next(policy_values)),
    )
    executor = PolicySyncDualArmExecutor(robot, teleop, parallel_dispatch=parallel_dispatch)

    def run_frames(with_policy, count, toggle_after=()):
        steps = 0

        def finish_frame(_duration):
            nonlocal steps
            steps += 1
            if steps in toggle_after:
                events["toggle_intervention"] = True
            if steps == count:
                events["exit_early"] = True

        monkeypatch.setattr(recording_loop, "precise_sleep", finish_frame)
        recording_loop.record_loop(
            robot=robot,
            events=events,
            fps=30,
            teleop_action_processor=lambda value: value[0],
            robot_action_processor=lambda value: value[0],
            robot_observation_processor=lambda value: value,
            dataset=dataset if with_policy else None,
            teleop=teleop,
            policy=policy if with_policy else None,
            preprocessor=processor if with_policy else None,
            postprocessor=processor if with_policy else None,
            control_time_s=10,
            single_task="test",
            policy_sync_executor=executor,
        )
        assert steps == count

    try:
        run_frames(with_policy=True, count=1)
        assert teleop.arm.last_joint == (1000,) * 6
        assert sent_actions[-1] == dict.fromkeys(PIPER_ACTION_KEYS, 1.0)

        run_frames(with_policy=False, count=1)  # Between-episode reset.
        assert teleop._manual_control_enabled is True
        if manual_control_mode == "hardware_leader":
            assert teleop.arm.hardware_leader
            assert teleop.arm.manual_drag_enabled

        switch_role = teleop.arm.MasterSlaveConfig
        switch_teaching = teleop.arm.MotionCtrl_1
        dropped = False

        def lose_resumed_policy_role_once(*args):
            nonlocal dropped
            if args[0] == PIPER_ROLE_FOLLOWER and not dropped:
                dropped = True
                return
            switch_role(*args)

        def lose_teaching_exit_once(*args):
            nonlocal dropped
            if args[2] == (0 if dropped_command == "close" else 2) and not dropped:
                dropped = True
                return
            switch_teaching(*args)

        with monkeypatch.context() as patch:
            if dropped_command == "role":
                patch.setattr(teleop.arm, "MasterSlaveConfig", lose_resumed_policy_role_once)
            else:
                patch.setattr(teleop.arm, "MotionCtrl_1", lose_teaching_exit_once)
            run_frames(with_policy=True, count=3, toggle_after=(1, 2))

        assert dropped
        assert teleop._manual_control_enabled is False
        assert teleop.arm.GetArmStatus().arm_status.ctrl_mode == 0x01
        assert teleop.arm.last_joint == (3000,) * 6
        assert sent_actions[-1] == dict.fromkeys(PIPER_ACTION_KEYS, 3.0)
        assert [frame["complementary_info.is_intervention"][0] for frame in frames] == [0, 0, 1, 0]
        assert [frame["complementary_info.state"][0] for frame in frames] == [0, 0, 1, 2]
        assert [frame["action"][0] for frame in frames] == [1.0, 2.0, 11.0, 3.0]
        assert policy.reset.call_count == 3  # Two episodes plus intervention release.
        if manual_control_mode == "drag_teach":
            assert teleop.arm.role_commands == [(PIPER_ROLE_FOLLOWER, 0, 0, 0)]
        else:
            assert not teleop.arm.hardware_leader
            assert not teleop.arm.manual_drag_enabled
        assert teleop.arm.disable_calls == 0
    finally:
        executor.shutdown()
        teleop.disconnect()


def test_hardware_role_return_requires_teaching_exit_and_settling(monkeypatch):
    patch_fake_sdk(monkeypatch)
    monkeypatch.setattr(
        piper_leader_module, "get_piper_sdk", lambda: (OrderedRolePiperInterface, FakeLogLevel)
    )
    teleop = PiperLeader(PiperLeaderConfig(port="can1", startup_sleep_s=0))
    teleop.connect()
    try:
        previous_timestamp = teleop.arm.GetArmStatus().time_stamp
        teleop.arm.MasterSlaveConfig(PIPER_ROLE_FOLLOWER, 0, 0, 0)
        teleop.arm.MotionCtrl_2(1, 1, 100, 0xAD)
        assert teleop.arm.EnablePiper()
        assert teleop.arm.hardware_leader
        assert teleop.arm.GetArmStatus().time_stamp == previous_timestamp

        teleop.send_feedback(dict.fromkeys(PIPER_ACTION_KEYS, 1.0))
        assert not teleop.arm.hardware_leader
        assert teleop.arm.GetArmStatus().time_stamp > previous_timestamp
        assert teleop.arm.last_joint == (1000,) * 6
    finally:
        teleop.disconnect()


@pytest.mark.parametrize("with_policy", [False, True])
@pytest.mark.parametrize(
    "teleop_type", ["piper_leader", "piperx_leader", "bi_piper_leader", "bi_piperx_leader"]
)
def test_hil_auto_selects_hardware_leader(monkeypatch, with_policy, teleop_type):
    from lerobot.scripts import lerobot_human_inloop_record as hil

    robot_type = teleop_type.replace("leader", "follower")
    arguments = [
        f"--robot.type={robot_type}",
        f"--teleop.type={teleop_type}",
        "--dataset.repo_id=local/test",
        "--dataset.single_task=test",
        "--dataset.push_to_hub=false",
    ]
    for device in ("robot", "teleop"):
        if teleop_type.startswith("bi_"):
            arguments += [
                f"--{device}.left_arm_config.port=LEFT",
                f"--{device}.right_arm_config.port=RIGHT",
            ]
        else:
            arguments.append(f"--{device}.port=PORT")

    config = draccus.parse(hil.HumanInloopRecordConfig, args=arguments)
    config.policy = SimpleNamespace(pretrained_path=None) if with_policy else None
    config.collector_policy_id_policy = "test_policy"
    monkeypatch.setattr(hil.record, "__wrapped__", lambda config: config)
    assert hil.human_inloop_record(config) is config
    sides = (
        [config.teleop.left_arm_config, config.teleop.right_arm_config]
        if teleop_type.startswith("bi_")
        else [config.teleop]
    )
    assert all(side.manual_control_mode == ("hardware_leader" if with_policy else "auto") for side in sides)


@pytest.mark.parametrize("manual_control_mode", ["hardware_leader", "drag_teach"])
def test_hil_preserves_explicit_manual_control_mode(monkeypatch, manual_control_mode):
    from lerobot.scripts import lerobot_human_inloop_record as hil

    config = draccus.parse(
        hil.HumanInloopRecordConfig,
        args=[
            "--robot.type=piper_follower",
            "--robot.port=FOLLOWER",
            "--teleop.type=piper_leader",
            "--teleop.port=LEADER",
            f"--teleop.manual_control_mode={manual_control_mode}",
            "--dataset.repo_id=local/test",
            "--dataset.single_task=test",
        ],
    )
    config.policy = SimpleNamespace(pretrained_path=None)
    config.collector_policy_id_policy = "test_policy"
    monkeypatch.setattr(hil.record, "__wrapped__", lambda config: config)
    hil.human_inloop_record(config)
    assert config.teleop.manual_control_mode == manual_control_mode
