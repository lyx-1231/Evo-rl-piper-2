# PiPER 策略 rollout 与人工接管

带 policy 的 `lerobot-human-inloop-record` 默认将 PiPER 的
`manual_control_mode=auto` 解析为 `hardware_leader`。
策略执行时，主臂使用 `0xFC` 角色接受策略动作；
人工复位或按 `i` 接管时，切到 `0xFA` 硬件主臂角色，使用固件的示教拖动和重力补偿。

## 修复依据

用户提供的可运行参考是 pistar 的
`control_your_robot/example/deploy/piper_dagger_on_PI0.py`；
实际切换实现在 `control_your_robot/my_robot/piper_dagger.py` 的
`enable_master_drag_mode()` 和 `disable_master_drag_mode()`。

原驱动交还策略时连续发送角色、控制模式和使能指令，
没有参考实现中的退出示教和各阶段等待。
此前改为固定 `0xFC` 后，策略同步可以持续，但该设备仍保持位置控制，
仅有 `teach_status=1` 不能证明关节已经可以拖动或启用了重力补偿。

本次采用参考实现的角色切换顺序。重力补偿由机械臂固件提供，
驱动没有使用整臂失能或另写关节力矩控制来替代。
参考实现中可选的夹爪示教参数设置没有复制，以免覆盖不同型号的夹爪量程。

## 切换顺序

接管或人工复位：

1. `MotionCtrl_1(0, 0, 2)`，等待 0.1 秒。
2. `MotionCtrl_1(0, 0, 0)`，等待 0.1 秒。
3. 设置 `0xFC`，等待 0.2 秒，取得新的关节和夹爪反馈作为接管初值。
4. 记录旧控制帧时间戳，设置 `0xFA`，等待 0.2 秒。
5. `MotionCtrl_1(0, 0, 1)`，等待 0.2 秒，随后从主臂控制帧读取示教动作。

交还策略或开始下一段 episode：

1. `MotionCtrl_1(0, 0, 2)`，等待 0.15 秒。
2. `MotionCtrl_1(0, 0, 0)`，等待 0.15 秒。
3. 设置 `0xFC`，等待 0.25 秒。
4. 设置普通关节位置控制（`is_mit_mode=0`），过渡速度不超过 15%，等待 0.1 秒。
5. 使能并等待 0.15 秒，再确认新的状态反馈。
6. 确认 CAN 控制、示教已结束且无故障后，恢复配置的速度并允许策略动作。

默认 `command_high_follow=false`，与参考实现的普通位置控制一致。
`enable_timeout_s` 用于使能等待及准备完成后的状态确认；
完整切换本身还需要约 0.8 秒的固件等待时间。
如果确认失败，会在确认期限内重新执行退出和角色切换流程；
使能标志或缓存状态本身不能作为切换成功的依据。
切换期间录制循环暂停动作下发，成功后才进入对应的控制分支。

## 命令配置

之前显式添加的 `--teleop.manual_control_mode=drag_teach` 应替换为：

```text
--teleop.manual_control_mode=hardware_leader
```

也可以省略该参数，使用新的默认解析。双臂分别设置
`teleop.left_arm_config.manual_control_mode` 和
`teleop.right_arm_config.manual_control_mode`。

| 值 | 行为 |
| --- | --- |
| `auto`（默认） | HIL 和普通遥操作均使用硬件主臂切换 |
| `hardware_leader` | 按上述流程切换 `0xFC/0xFA`，适用于用户已验证的示教方式 |
| `drag_teach` | 保留旧的固定 `0xFC` 运行时示教路径；该设备上不能满足可拖动且有重力补偿的需求 |

## 验证范围

模拟回归覆盖跨 episode 人工复位、`i` 接管及释放、串行和并行同步、
退出示教/关闭示教/角色指令丢失后的重试、新反馈初始化及旧状态拒绝。
模拟测试验证软件时序和状态检查，不能验证实际拖动力或重力补偿效果。

实机验收需运行至少两个 episode，在各段按 `i` 接管并再次按 `i` 释放，
同时确认复位后主臂恢复策略同步，以及接管时主臂可拖动且保持重力补偿。
