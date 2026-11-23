# Qwen3-VL 水壶失败诊断与固定恢复 language

`qwenvl` 运行独立 Qwen3-VL-4B HTTP 服务；`evo-rl` 复用机器人已读取的 head RGB 图像，收到 VLAC/SAM2 干预事件后异步请求诊断。当前恢复切换使用触发时冻结的一张 head RGB 图像，不新增相机读取，也不做周期性终端状态打印。

Qwen/DeepSeek 输出原因及固定英文恢复指令，用于终端展示和 JSONL 记录。默认情况下，原始策略会在可操作的 VLAC/SAM2 事件发生时立即暂停，并由 VLM 返回的三个固定恢复 language 之一直接启动恢复策略。关闭自动选择后，VLAC/SAM2 只在后台触发 VLM 分析，原始策略继续运行；VLM 结果仅作为建议显示，必须由操作员按下 `1`、`2` 或 `3` 选择 language，再按 `r` 才会暂停原始策略并启动恢复策略。`tracking_lost` 只产生告警，不直接触发切换。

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
--recovery_execution_enabled=true \
--recovery_language_auto_select=false \
--recovery_attempt_timeout_s=20 \
--recovery_progress_grace_s=3 \
--recovery_completion_confirm_s=2 \
--recovery_timeout_completion_wait_s=5 \
--recovery_max_replans=1 \
--post_return_recovery_cooldown_s=10 \
--recovery_policy.path=/path/to/recovery_policy \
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

`sample_interval_s`、`history_duration_s` 和 `max_frames` 保留为兼容参数；当前切换请求只冻结并发送触发当轮的一张 head 图像。图像复制保存，不受相机复用缓冲区影响。

CPU 推理耗时需要实测，示例的 600 秒是 HTTP 等待上限，不是推理耗时保证。推理在后台执行；一个请求执行时最多保留一个待处理请求，新触发会更新待处理请求并合并待处理事件。诊断须结合 `frame_elapsed_s` 判断触发时刻。

`--recovery_execution_enabled` 默认为 `false`：此时恢复模型不会加载或接管动作，录制沿用原有策略控制逻辑。设为 `true` 后，每个 episode 仍从原始策略开始；可操作的 VLAC/SAM2 事件或 `r` 会先暂停策略并保持两臂姿态，等待所选 provider 返回合法的固定恢复 language。

`--recovery_language_auto_select` 默认为 `true`，保留现有行为：VLM 返回合法 language 后立即启动恢复策略。设为 `false` 时，VLAC/SAM2 或 `r` 只触发后台 VLM 分析，原始策略持续输出动作；终端显示 VLM 建议以及三个固定选项。操作员按 `1`、`2`、`3` 选择与 VLM 建议相同或不同的 language 时仍不会暂停机械臂，只有随后按 `r` 才会进入姿态保持并启动恢复策略。恢复期间按 `p` 会先保持当前姿态，再切回原始策略。SAM2 `placement_tracking_lost` 始终只作为终端告警，不会触发 VLM、暂停或恢复策略。

`recovery_progress_grace_s` 仅为旧参数兼容保留。恢复策略执行期间不再根据该参数或中途干预事件提前重新规划。

## 恢复策略返回规则

恢复策略启动时，VLAC 的进展历史、累积干预证据和 SAM2 完成状态会重新建立基线。恢复期间 VLAC/SAM2 持续运行；只有 VLAC 完成状态与 SAM2 放置成功状态同时成立并持续 `recovery_completion_confirm_s`，才输出一次任务完成提示。若 `vlac.placement.enable=false`，则仅使用 VLAC 完成状态。完成状态由检测器持续查询，不再作为会被控制状态丢弃的一次性事件。

- `recovery_language_auto_select=true`：检测完成后先保持当前姿态，再自动切回原始策略。
- `recovery_language_auto_select=false`：检测完成后停止恢复策略并保持姿态，终端提示任务已完成；必须按 `p` 才切回原始策略。
- 两种情况都不会自动写入 episode 的 success/fail 标记，也不会自动结束 episode；`s/f` 和 episode 是否结束仍由人工控制。
- 完成确认后在当前 episode 内永久锁存。返回原始策略时保留完成标志和 SAM2 放置目标。VLAC/SAM2 继续运行并在终端输出，但自动检测事件不会触发 VLM 或恢复策略。手动 `r` 仍可显式重新请求恢复：自动模式直接请求 VLM，人工模式仍按 `1/2/3` 选择后再按 `r` 启动。

每个恢复计划有独立计时。在 `recovery_attempt_timeout_s` 内，即使 VLAC/SAM2 再次报告 `stalled`、回退、放置偏移或跟踪丢失，也只累积证据并继续执行当前恢复策略；不会调用 VLM、暂停动作或切换 language。达到尝试时限后，当前恢复策略继续运行 `recovery_timeout_completion_wait_s`，用于等待 VLAC/SAM2 联合完成确认。只有完成等待期结束且仍未完成，才根据累积证据请求 VLM 重新规划。

`recovery_max_replans=1` 表示初始方案后额外允许执行一次恢复尝试，不要求 language 与上次不同。第二次方案完成完整尝试和完成等待后仍未成功时，终端提示需要人工接管，但当前恢复策略继续执行；按 `p` 返回原始策略或按 `i` 人工控制。

自动模式下，VLM 返回合法 language 后自动重新启动恢复策略。人工模式下，VLM 结果只用于显示建议，需按 `1/2/3` 选择 language，再按 `r` 应用。

VLM 是否重复选择当前 language 不再限制恢复策略启动。任何合法 language 都会作为一次新的恢复尝试执行，恢复次数只由 `recovery_max_replans` 控制。任何 Recovery VLM 结果非法、缺失或请求失败时，都直接使用原始任务文本作为 fallback task 启动恢复策略；fallback 同样计入恢复尝试次数。

`human_required` 状态下允许按 `r` 重新请求 Recovery VLM；再次返回非法结果时同样使用 fallback task 启动恢复策略。

`--post_return_recovery_cooldown_s` 默认为 `10.0`。按 `p` 回到原始策略后，在该时间内 VLAC/SAM2 自动检测事件只记录、不触发 VLM 或恢复策略；手动 `r` 不受冷却限制。

## Expectation 局部完成切换（可选）

默认 `--recovery_expectation_switch=false`，保持上面的 VLAC/SAM2 整任务完成判定。设为 `true` 后：

- Intervention VLM 仍负责失败原因和恢复 language，同时输出固定 `expectation`：
  - `GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE` → `KETTLE_ON_PLATE`
  - `UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE` → `KETTLE_UPRIGHT`
  - `REGRASP_KETTLE_AND_CENTER_ON_PLATE` → `KETTLE_PLACED_AND_CENTERED`
  - 无合法 language / fallback → `KETTLE_PLACED_AND_CENTERED`
- Completion VLM 使用独立 prompt，只比较恢复策略启动时和当前的 head 图像，并明确回答当前场景是否满足该局部 expectation。
- Completion VLM 在初始恢复和一次或多次 re-plan 后，统一使用 `--recovery_expectation_check_interval_s`，默认 10 秒。
- `KETTLE_PLACED_AND_CENTERED` 同时要求 Completion VLM 满足和 SAM2 放置成功；其余 expectation 以 Completion VLM 为准。
- VLAC/SAM2 联合完成始终具有最高优先级，满足后不等待 Completion VLM，直接切回。
- 重规划次数耗尽且 expectation 仍未满足时，提示人工干预并回到原始策略。

Recovery 录制参数增加：

```bash
--recovery_expectation_switch=true \
--recovery_expectation_check_interval_s=10
```

Completion VLM 与 Intervention VLM 使用不同的 `prompt_mode` 和 JSON schema，避免将失败诊断 prompt 混用于恢复完成判断。

## 双策略 CUDA 常驻

原始策略和恢复策略在录制启动时分别加载到自身的 `device`：

```bash
--policy.device=cuda
--recovery_policy.device=cuda
```

录制过程中切换策略只重置 policy/processor 的运行时状态和 ACP 推理缓存，
不会把模型权重移动到 CPU，也不会调用 `torch.cuda.empty_cache()`。
因此两个策略在整个录制会话中始终驻留在 CUDA。

该模式需要更多显存。启动日志会打印：

```text
Policy residency: original=cuda, recovery=cuda; both remain resident during rollout.
```

如果任一策略配置为 CPU，程序会继续运行，但会打印显存驻留警告。

## Recovery 来源、attempt 与 outcome

新录制数据将来源和质量分开记录：

- `complementary_info.is_intervention=1`：仅表示按 `i` 后的人工 teleop 接管。
- `complementary_info.is_recoverypolicy=1`：仅表示当前帧实际由恢复策略输出动作；恢复分析、replan 等待和姿态保持均为 0。
- `complementary_info.recovery_attempt_id`：当前 episode 内恢复策略 attempt 编号；非恢复动作帧为 0。
- `complementary_info.is_recovery_success`：1=成功，0=失败，-1=不确定或尚未标注。

`--recovery_outcome_mode=auto` 使用以下结果：

- VLAC/SAM2 或 Completion VLM 明确完成：success；
- attempt 超时后 replan、达到最大 replan 后返回、恢复推理失败：failure；
- 操作员按 `p`/`i` 中止、episode 结束时仍未确认：uncertain。

`--recovery_outcome_mode=manual` 在 attempt 结束时暂停后续 replan/返回动作，
保持双臂姿态，并提示：

```text
y = success
n = failure
u = uncertain
```

等待时间由参数控制，默认 10 秒：

```bash
--recovery_outcome_timeout_s=10
```

等待期间 `i`、`p`、`r` 均不会跳过标注。按键只作用于当前显示的
attempt；标注完成或超时（超时记 `uncertain`）后，才继续原本的返回
原始策略或 replan 流程。因此同一时刻最多只有一个待标注 attempt。
进入等待时，系统会重新读取 follower 和 leader 的当前关节位置作为
hold target，不使用恢复开始时缓存的旧姿态。
如果 episode 在超时前结束，attempt 保持 `is_recovery_success=-1`。
每次 attempt 的边界和结果另写入：

```bash
--recovery_outcome_log_path=./outputs/recovery_outcomes.jsonl
```

恢复策略运行期间按 `i` 会立即：

1. 结束当前恢复策略动作；
2. 保留 attempt 并提示 `y/n/u`；
3. 同时进入 teleop 人工接管，机械臂不会先返回原始策略或零位；
4. 标注完成后继续人工接管；再按 `i` 才结束人工接管并恢复原始策略。

采集完成后执行：

```bash
python scripts/finalize_recovery_intervention_labels.py \
  --dataset ./datas/eval_kettle_recovery_example
```

后处理生成最终训练 mask：

```text
final is_intervention =
    manual human intervention
    OR (is_recoverypolicy AND is_recovery_success == 1)
```

因此人工接管和成功恢复被强制为 ACP Positive；失败恢复为 0，不确定恢复保持 0 且可后续排除或降权。脚本会同步更新全局及 episode 级 intervention stats，并运行完整数据集校验。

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

## 策略切换快捷键

- `r`：仅当原始策略正在运行且未处于旧 `i` 人工介入状态时有效。自动选择开启时，立即暂停原始策略并请求 VLM，返回合法固定 language 后启动恢复策略。自动选择关闭时，若尚未有 VLM 建议则只发起后台分析且原始策略继续运行；若已有 `1/2/3` 选择，则保持当前姿态并切换到所选恢复 language。
- `1/2/3`：仅在 `--recovery_language_auto_select=false` 且 VLM 已返回建议后有效，用于选择三个固定恢复 language，但不会立即切换；之后还需要按 `r`。VLM 建议项会在终端标记。
- `p`：恢复分析、恢复执行、重新规划、完成等待或人工接管期间有效；保持当前姿态后取消恢复流程并切回原始策略。
- 旧的 `i`、方向键、`Esc`、episode 标注键规则保持不变；配置中的旧干预/标注按键不能使用 `r` 或 `p`。

VLAC 和 SAM2 在原始策略、VLM 分析等待、恢复策略及旧 `i` 人工介入期间持续运行。短时间 `placement_tracking_lost` 只显示告警且不切换策略；超过定位超时的持续丢失会显示持续告警并请求 VLM 复核，但不会直接等同于物体放置失败。

## 日志与验证

`intervention_detected` 立即记录 VLAC/SAM2 的告警时间、来源、类型和原始日志；`prediction` 记录触发事件、Qwen 固定原因、英文恢复指令、中文 evidence、置信度、原始回复和耗时。新增 `frame_count`、`frame_elapsed_s`（相对 episode 开始的秒数）、`clip_duration_s`，用于核对诊断所见的时间窗口。置信度是模型输出，没有经过准确率校准。

缺失有效 head 图像时记录 `inference_skipped`；请求或输出校验失败时记录 `inference_error`。检测器阈值与干预决策继续由原有 VLAC/SAM2 实现负责。

无需加载模型或连接机器人即可运行请求与时间序列检查：

```bash
PYTHONPATH=src conda run --no-capture-output -n evo-rl \
  python tests/scripts/test_recovery_vlm_monitor.py
```
