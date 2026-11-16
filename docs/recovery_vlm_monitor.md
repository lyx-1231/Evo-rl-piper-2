# Qwen3-VL 水壶失败诊断与固定恢复 language

`qwenvl` 运行独立 Qwen3-VL-4B HTTP 服务；`evo-rl` 复用机器人已读取的 head RGB 图像，收到 VLAC/SAM2 干预事件后异步请求诊断。head 历史图像在每个 episode 内持续采样，但仅在检测器触发时发送请求。

Qwen 输出原因及固定英文恢复指令，用于终端展示和 JSONL 记录。当前实现不会自动执行恢复动作，也不会自动把建议写成 LeRobot 数据集的 task 标注。

## 启动服务

在项目根目录执行，保持终端开启。CPU 模式适用于需要给 VLA/VLAC/SAM2 留出显存的情况：

```bash
conda run --no-capture-output -n qwenvl python scripts/recovery_vlm_qwen_service.py \
  --model-path /home/zhiyu/.cache/huggingface/hub/models--unsloth--Qwen3-VL-4B-Instruct \
  --host 127.0.0.1 --port 8765 --device-map cpu
```

使用 GPU 时按实际资源情况改为 `--device-map auto`。模型从本地读取；服务依赖该环境中的 PyTorch、Transformers（包含 Qwen3VLForConditionalGeneration）、Accelerate 和 Pillow。HTTP 服务使用 Python 标准库。

```bash
curl http://127.0.0.1:8765/health
```

修改服务脚本后需要重启服务。客户端和服务端都使用新的 `frames` 请求格式，不再发送 `images.previous/current`。

## 录制参数

在原有 `lerobot-human-inloop-record` 命令后追加或替换以下选项，保留机器人、VLA、VLAC 和 SAM2 配置：

```bash
--recovery_vlm.enable=true \
--recovery_vlm.service_url=http://127.0.0.1:8765/predict \
--recovery_vlm.camera_keys='[head]' \
--recovery_vlm.sample_interval_s=1.0 \
--recovery_vlm.history_duration_s=8.0 \
--recovery_vlm.max_frames=9 \
--recovery_vlm.request_timeout_s=600.0 \
--recovery_vlm.max_new_tokens=160 \
--recovery_vlm.output_path=./outputs/kettle_recovery_vlm.jsonl
```

默认每秒保留一帧，保留最近 8 秒，单次请求最多 9 帧。触发时额外纳入当前图像，按时间排序并受帧数上限约束。历史帧复制保存，不受相机复用缓冲区影响；episode 开始/结束时清空历史。episode 刚开始时按已有帧数发送，不复制图像来凑满序列。`max_frames` 可设为 3–16；实际时间跨度取决于采样间隔、帧数上限和 episode 已持续时间。

CPU 多帧推理耗时需要实测，示例的 600 秒是 HTTP 等待上限，不是推理耗时保证。推理在后台执行；一个请求执行时最多保留一个待处理片段，新触发会更新待处理片段并合并待处理事件。合并请求使用最新触发的图像窗口，不保证覆盖更早事件发生时的全部动作；诊断须结合 `frame_elapsed_s` 判断有效时间范围。

## 三类诊断规则

提示词要求沿整个时间序列追踪水壶的位置、桌面支撑、姿态，以及水壶与夹爪、绿色盘子的关系，尤其检查水壶是否随着夹爪一起抬升。

| 场景 | 可支持诊断的证据 | 固定原因与恢复指令 ID |
| --- | --- | --- |
| A：VLAC 长期无进展或进展回退 | 夹爪尝试抓取后上升/退回，水壶仍在桌面原位置；或提起后滑落且仍直立 | `KETTLE_GRASP_FAILED` → `GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE` |
| B：触发后观察到姿态异常 | 水壶与夹爪明确无接触且不再由夹爪支撑；整个主体水平横躺；底部未离开桌面/盘面；主体侧面明确接触桌面/盘面 | `KETTLE_TIPPED_OVER` → `UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE` |
| C：SAM2 判断放置偏移 | 图像确认水壶至少有一部分在绿色盘子上但没有居中；SAM2 结果可作为辅助证据 | `KETTLE_PLACEMENT_MISALIGNED` → `REGRASP_KETTLE_AND_CENTER_ON_PLATE` |

翻倒必须同时满足上表 B 的全部条件。prompt 要求模型先填写 `tipped_gate`，其中 `gripper_clear_gap`、`side_contact_visible`、`body_horizontal`、`bottom_on_support` 必须全部为 `yes`，且置信度至少为 0.95；任一字段为 `no` 或 `uncertain` 时只能输出 `UNCERTAIN_FAILURE`。夹持倾斜、悬空倾斜、尚未放下时的倾斜、透视造成的倾斜，或底部/侧面支撑关系不清时，都不能判定为翻倒。尤其不能因为圆柱形水壶的壶身在画面中斜向延伸、壶口呈椭圆，或水壶位于画面下半部就推断横躺和桌面支撑。场景 B 是已有触发后的视觉诊断分支，不新增姿态检测触发器。SAM2 的 `placement_tracking_lost` 表示定位丢失，不直接等同于放置偏移。尚未抓起不能仅因为水壶不在盘子上而诊断为放置偏移。

水壶只要仍由桌面支撑、没有任何部位在绿色盘子上，就按空抓失败处理，不要求证明之前是否尝试抓取。`NO_CLEAR_FAILURE` 仅用于明确看到水壶直立且居中放在绿色盘子上的画面；不能仅以“画面未变”、稳定或未看到倾倒为依据。只有完全看不清姿态、支撑或盘面接触关系时才使用 `UNCERTAIN_FAILURE`。上述规则用于约束模型诊断，实际准确率仍需人工核对。

## 固定英文指令

客户端和服务端使用相同表，模型选择 ID，代码返回对应原文：

| ID | English language |
| --- | --- |
| `GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE` | Align the gripper above the kettle, grasp the kettle, and place it at the center of the green plate. |
| `UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE` | Upright the kettle, grasp the kettle, and place it at the center of the green plate. |
| `REGRASP_KETTLE_AND_CENTER_ON_PLATE` | Regrasp the kettle and place it at the center of the green plate. |

## 日志与验证

`intervention_detected` 立即记录 VLAC/SAM2 的告警时间、来源、类型和原始日志；`prediction` 记录触发事件、Qwen 固定原因、英文恢复指令、中文 evidence、置信度、原始回复和耗时。新增 `frame_count`、`frame_elapsed_s`（相对 episode 开始的秒数）、`clip_duration_s`，用于核对诊断所见的时间窗口。置信度是模型输出，没有经过准确率校准。

缺失有效 head 图像时记录 `inference_skipped`；请求或输出校验失败时记录 `inference_error`。检测器阈值与干预决策继续由原有 VLAC/SAM2 实现负责。

无需加载模型或连接机器人即可运行请求与时间序列检查：

```bash
PYTHONPATH=src conda run --no-capture-output -n evo-rl \
  python tests/scripts/test_recovery_vlm_monitor.py
```
