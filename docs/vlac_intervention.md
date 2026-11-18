# VLAC 在线人工干预提示

默认使用 `decision_mode=value`，根据任务描述、成功参考轨迹和第三视角 RGB 图像，
只根据 value 判断长期无进展。持续高 value 标记“疑似完成”，暂停停滞提示；
本模块不判断最终结果是否正确。不同任务复用同一套规则，更换任务描述和成功参考即可。
不需要完整 rollout 视频，不读取机器人电流、关节状态等反馈。

可选启用 [Grounded SAM 2 放置复核](vlac_placement_verifier.md)：
使用 `vlac.placement.enable=true`，在疑似完成后用同一第三视角图像检查放置关系，
按放置物体底部中心与承托中心的像素距离复核，在原终端输出 success 或偏移的人工干预提示。

## 使用

保留原来的机器人、遥操作、策略和数据集参数，将原命令中的 VLAC 参数改为：

```bash
  --vlac.enable=true \
  --vlac.staged_completion_enabled=false \
  --vlac.python_executable="$HOME/miniconda3/envs/vlac/bin/python" \
  --vlac.vlac_root="$HOME/project/VLAC" \
  --vlac.model_path="$HOME/project/VLAC/models/VLAC" \
  --vlac.reference_video="$HOME/project/Evo-RL/datas/ref1.mp4" \
  --vlac.camera_key=head \
  --vlac.decision_mode=value \
  --vlac.sample_interval_s=1.0 \
  --vlac.startup_grace_s=15 \
  --vlac.stall_window_s=20 \
  --vlac.stall_confirm_s=5 \
  --vlac.value_high_threshold=95 \
  --vlac.value_high_confirm_s=3 \
  --vlac.alert_cooldown_s=10
```

示例使用 Linux 路径，请沿用本机已验证的 Python、仓库、模型和参考视频实际路径。
任务描述默认取 `dataset.single_task`；可用 `--vlac.task="任务描述"` 覆盖。
描述应包含实际成功要求，参考必须展示对应的成功结果。监测规则没有物体专用几何阈值。
原来的 `negative_score_threshold`、`consecutive_negative`、`window_*` 在 value 模式不参与判别，可移除。
旧 `goal_candidate_value`、`goal_adjustment_s` 已不生效，可移除；
`goal_success_value`、`goal_confirm_s` 仍可作为新高 value 参数的兼容别名，建议换为示例中的新名称。
两个项目已做 editable 安装时，无需再次 `pip install -e .`；更新文件后重启采集命令。
VLAC 仍在独立的 `vlac` Python 环境运行。

第三视角相机继续只配置在原 `robot.cameras` 中，保留策略需要的其他相机：

```yaml
head:
  type: orbbec
  serial_number: "CP9KB5300030"
  width: 640
  height: 480
  fps: 30
  color_mode: rgb
```

录制进程打开相机一次，监测器复用 `robot.get_observation()["head"]` 的已有 RGB 帧。
VLAC 子进程只接收图像和读取参考文件，不打开设备、不加载 Orbbec SDK。
不要再启动占用同一设备的独立预览程序。

## value 如何得到

每次使用 VLAC 原生 `get_score_prompt(task, trajectory_len, think=True)`，输入：

1. 成功参考视频均匀采样的 6 帧，包含首尾。
2. 本 episode 首帧。
3. 固定参考目标图像，作为第一张待比较图。
4. 当前实时图像，作为第二张待比较图。

从完整输出的 `second image progressing: X%` 提取当前 `value=X`，范围 `[0,100]`。
然后取最近 3 次有效 value 的中位数，作为 `smooth_value`。它是模型估计的任务完成度，
不是失败概率、精确物理测量或经标定的置信度。每次重新估计，可上升也可下降。

这里使用 think 输出中的当前图像完成度，**不等于示例脚本将相对 critic 累积后得到的 `value_list`**。
固定目标参照使在线判断不必一直累积相邻帧误差，也不需要未来图像。

不再调用 `get_in_context_done_prompt`，结果和日志中不再生成 `goal=pass/fail`，
也不将旧 worker 返回的 goal/anomaly 字段作为判据。启动预热仅检查图像可用、推理链路和 value 解析，
不要求参考图自身 value 达到 95，不检查参考图是否被模型判为完成。

value 的输入仍包含参考轨迹和固定目标图，**取消独立 goal 否决不等于消除全部参考图偏差**。
默认目标图为参考视频末帧，`goal_image` 可替换该 value 参照图，但不再触发独立终态检查。
参考视频如混入下一 episode 的画面，应先修剪，例如当前已处理的 `datas/ref1.mp4`。
参考是否成功、是否与任务匹配仍需人工确认。

## 时间判据

计时使用图像采样时间；推理较慢时只保留最新待处理帧，不补零、不插值。
每个持续确认还要求至少 `value_confirm_samples=3` 次有效观察。

### 长期无进展

- 开始有效观察后先给 `startup_grace_s=15` 秒宽限。
- 最近约 `stall_window_s=20` 秒至少有 10 次有效结果。
- 窗口最早和最近各 2 秒的平滑 value 中位数增量小于 5，且当前平滑 value 相对窗口起点也没有增加 5。
- 平滑 value 低于高值门限，且这种状态持续 `stall_confirm_s=5` 秒，才提示。

按 1 秒采样、结果齐全计算，持续不动约 24–25 秒后首次提示，实际还受模型延迟影响。
恢复明显进展会打断停滞确认，单次尖峰由中位数滤波抑制。观察窗从有效观察开始积累，
不是简单将 15、20、5 秒全部相加。慢任务可将窗口提高到 30–45 秒、确认期提高到 8–10 秒。

### 持续高 value 与恢复观察

- 当前 value 和平滑 value 均至少 `value_high_threshold=95`，持续 `value_high_confirm_s=3` 秒，
  并有至少 3 次有效观察后，标记 `likely_complete`（疑似完成）。
- 这时暂停停滞提示，持续更新 value，不自动结束 episode，不宣告结果正确。
- 高 value 保持期间清除历史停滞证据；回落后重新积累观察窗，给机械臂再次调整的时间。
- 单次高分不会锁定完成状态，单次低分也不会立即提示人工干预。
- value 在 80–94 等区间稳定不变时，与其他未达高值门限的状态一样，使用完整停滞窗，
  不再提前触发“目标核验失败”或“终态不匹配”。

状态包括 `startup_grace`、`running`、`confirming_stall`、`confirming_high_value`、
`likely_complete`、`unknown`。持续倒退也可能满足长期无进展规则，不提供即时碰撞判断。

提示在**运行 `lerobot-human-inloop-record` 的终端**出现：

```text
需要人工干预：长期无明显进展，已观察约 20 秒并持续确认 5 秒 ...
VLAC：value 持续较高，疑似完成；暂停停滞提示并继续观察，尚未核验最终结果正确性。
```

提示只写日志，人工仍使用现有接管键；不会切换控制权或自动结束 episode。
`alert_cooldown_s` 仅限制停滞提示重复打印，冷却期间继续推理。
人工接管、episode 切换、缺失帧、无效/过期结果及过长采样间隔都会清除证据。
无法解析 value 或明显空白图像会标记 unknown，重新积累观察时间。
unknown 不是成功，也不自动提示干预；普通遮挡未必能自动识别为 unknown。

## 参数

均使用 `--vlac.<字段>=...`。value 分数单位是 0–100 的百分点，时间单位为秒。

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `enable` | `false` | 开启监测 |
| `python_executable` / `vlac_root` / `model_path` | 本机路径 | VLAC Python、源码仓库、模型路径 |
| `model_type` / `device_map` | `internvl2` / `cuda:0` | 模型类型、推理设备 |
| `camera_key` | `head` | 复用的第三视角观测键 |
| `task` | `dataset.single_task` | 实际成功条件的自然语言描述 |
| `reference_video` / `reference_frames` | 已有参考 / `6` | 同任务成功参考、采样帧数；value 模式至少 2 帧 |
| `goal_image` | 视频末帧 | 可选 value 参照图片，不用于独立 goal 判定 |
| `decision_mode` | `value` | 新判据；`window`、`consecutive` 保留旧相对负分判据 |
| `sample_interval_s` | `1` | RGB 采样间隔；实际结果频率还受推理耗时影响 |
| `value_smoothing_samples` | `3` | 中位数滤波样本数，奇数且至少 3 |
| `value_min_progress` | `5` | 停滞窗内明显进展的最小 value 增量 |
| `value_trend_s` | `2` | 停滞窗首尾中位数各自覆盖的时长 |
| `value_confirm_samples` | `3` | 各持续确认所需最少有效观察次数 |
| `startup_grace_s` | `15` | 重置后任务提示的最短观察宽限 |
| `stall_window_s` / `stall_confirm_s` | `20` / `5` | 进展观察窗、停滞持续确认时长 |
| `stall_min_samples` | `10` | 停滞窗内最少有效样本数 |
| `value_high_threshold` | `95` | 疑似完成的高 value 门限，不代表正确性 |
| `value_high_confirm_s` | `3` | 高 value 持续确认时长 |
| `goal_success_value` / `goal_confirm_s` | 未设置 | 分别为上述两个参数的旧名别名；冲突值会报错 |
| `goal_candidate_value` / `goal_adjustment_s` | 未设置 | 仅保留旧 CLI 兼容，不生效 |
| `alert_cooldown_s` | `10` | 每类干预提示的重复间隔；不影响首次提示 |
| `max_result_age_s` | `5` | 结果允许年龄、连续证据允许的最大采样间隔 |
| `startup_timeout_s` / `inference_timeout_s` | `180` / `30` | 模型启动、单次 IPC 等待超时 |
| `log_scores` | `true` | 打印 value、平滑值、状态、结果年龄和模型耗时 |
| `visual_anomaly_enabled` / `anomaly_confirm_s` | `false` / `2` | 仅保留旧 CLI 兼容；本版不做独立异常推理或告警 |

建议先保留 1 秒采样、10 秒冷却，通过较长观察窗给调整留出时间。
增大采样间隔时也需匹配 `stall_min_samples`、窗口和 `max_result_age_s`；
例如每 3 秒一个结果，20 秒窗口无法收集 10 个结果，停滞条件将不成立。
若结果持续过期，应检查 GPU、推理耗时和 worker 日志，不能理解为任务正常。

旧模式参数仅供兼容：`negative_score_threshold=-5`、`consecutive_negative=2`、
`window_s=4`、`window_negative_count=2`、`window_score_threshold=-10`。
显式指定 `decision_mode=window` 时，最近窗口内负分次数和全部 score 总和须同时达到阈值。
`consecutive` 模式则要求连续负分。

## 准确度与验证

当前模块只监测进展与停滞，不验证放置准确性、最终任务成功或碰撞。
模型高估 value 时可能漏掉失败；低估 value 时可能把已经成功的静止状态判为停滞。
参考视角、场景应与在线图像相近；value 的泛化能力仍需实际录像验证。
增加等待时间只能减少偶发误报，无法纠正模型持续误判。

无硬件测试覆盖：短暂调整、恢复进展、长期停滞、高 value 保持及回落、旧 goal/anomaly 字段不干预判据、
无效/过期结果、接管重置、重复结果、冷却、子进程协议、旧 CLI 兼容及相机每步只读取一次。
worker 测试确认只有 value 推理，参考 value 不足 95 不会因终态检查阻止启动。运行：

```bash
conda run -n evo-rl python -m unittest discover -s tests/scripts -p 'test_vlac*.py' -v
```

VLAC 仓库内运行 adapter 测试或本地文件回放：

```bash
conda run -n vlac python -m unittest discover -s tests -p test_online_worker.py -v
conda run -n vlac python tools/vlac_online_worker.py \
  --video /absolute/path/rollout.mp4 \
  --reference-video /absolute/path/successful_reference.mp4 \
  --task "实际任务描述" --decision-mode value
```

回放工具输出 value，便于检查视觉评分，不连接设备；时间告警逻辑在 Evo-RL 进程中运行。

如需对 head 视频完整复现录制时的 VLAC 采样、停滞、疑似完成和可选 SAM2
触发逻辑，使用[VLAC complete intervention video replay](vlac_intervention_replay.md)。
此前版本真实模型检查中，成功参考末帧 value=99，而某段失败视频末帧也有 value=95，
说明高 value 无法排除失败。本版复用 value 推理输入、解析和模型配置，移除了额外 goal 推理，
但未重新进行真实机器人 rollout，也没有得到新判据的真实误报率或漏报率。

部署到新任务前，用正常含调整、长时间无进展、错误终态等真实录像检查 value 分布、
误报与漏报，并留出未参与调参的视频验证。单 GPU 仍与策略争用资源；
有独立 GPU 时可指定 `--vlac.device_map=cuda:1`。

## 严格多阶段模式

使用同一个命令行开关选择任务阶段模式，默认是单阶段：

- `--vlac.staged_completion_enabled=false`：单阶段，使用 `0f9edbd` 的 VLAC 停滞检测和
  SAM2 放置复核启动规则。只有 value 的原始值和平滑值达到 `value_high_threshold`，
  并满足 `value_high_confirm_s` 及 `value_confirm_samples`，进入 `likely_complete` 后才启动
  SAM2 正式复核；`stage2_completion_*` 不参与单阶段判断。高 value 仅表示疑似完成，
  不直接宣告任务成功。SAM2 距离阈值、持续确认、调整宽限和定位超时规则沿用原实现。
- `--vlac.staged_completion_enabled=true`：多阶段，沿用下面的严格阶段顺序和判据。

两种模式都保留现有的干预事件记录和 Qwen 失败原因、恢复 language 输出。
阶段开关不替代时间、分数、距离等阈值配置；需要复现旧版行为时应使用相同参数。

开启严格多阶段模式：

```bash
--vlac.staged_completion_enabled=true \
--vlac.stage1_reference_dir=/path/to/stage1/images \
--vlac.stage2_reference_dir=/path/to/stage2/images \
--vlac.stage1_timeout_s=60 \
--vlac.stage2_timeout_s=60 \
--vlac.stage2_completion_threshold=60 \
--vlac.stage2_completion_samples=2 \
--vlac.staged_success_confirm_s=1.0 \
--vlac.staged_stall_confirm_samples=3 \
--vlac.staged_regression_window_s=4 \
--vlac.staged_regression_delta=0.15 \
--vlac.staged_regression_confirm_samples=2 \
--vlac.staged_regression_confirm_s=2.0
```

多阶段规则：

- Stage 1 继续使用 VLAC 的 stage1 value 和阶段事件作为后端成功信号。
- 只有当 Stage 1 被确认并锁存后，Stage 2 才有效。
- Stage 2 需要连续 value 达到 `stage2_completion_threshold`、达到
  `stage2_completion_samples` 个有效样本，并跨越 `staged_success_confirm_s`。
- Stage 1 未完成时，即使 Stage 2 value 很高，`task_completed` 也保持 false。
- 每个阶段分别执行超时检查、长期无进展检查和进展回退检查。
- `stage_skipped` 仅用于干预告警，不会让后续阶段自动成功。
- 只有所有阶段按顺序完成，episode 才预测为成功。

## 后续完成情况模块（设计，未实现）

建议与进展监测独立，继续复用第三视角 RGB 短时序，不再打开相机：

1. 从任务描述生成可观察的成功条件：对象、目标对象/区域、相对关系、动作后状态。
   使用通用关系如“位于内部、支撑在上、接近中心、打开、释放、稳定”，不固定图像坐标。
2. 在疑似完成或长期稳定时，检查最近 2–5 秒图像。通过具备任务语义能力的视觉模型判断条件，
   必要时结合开放词汇检测、分割与跟踪来度量对象间关系；参考可提供多种成功布局的示例。
3. 输出“满足、明确不满足、证据不足”，附可见依据；遮挡、对象不可见或仅凭 RGB 难以判断深度时返回不确定。
   不把不确定直接当成任务失败，也不把高 value 当正确性证据。
4. 对明确不满足的结果留出调整时间并进行多时刻确认；完成核验异步执行，不阻塞 rollout。
   先记录结果，用人工标签验证后再允许它独立发出干预提示。
5. 用不同物体位置、光照、机械臂姿态下的成功与“接近成功但错误”录像校准。
   验证集按 episode/布局划分，避免相邻帧同时用于调参与验证；分别统计误报、漏报、延迟和不确定比例。

通用框架可以复用，任务条件和所需视觉能力仍随任务变化，不能承诺任意任务免标定。
VLAC 原生 done 接口此前在成功图像上也出现过误判，不应直接重新设为硬门槛；
应先评测，必要时采用适合任务语义核验的模型或经过标注数据适配的验证器。

## Qwen：干预触发后的单张 head 图像诊断

`lerobot-human-inloop-record` 收到 VLAC 或 SAM2 的干预事件后，立即复制当前循环中的一张 head RGB 图像，异步发送给独立 `qwenvl` 服务。普通控制帧不触发 Qwen，也不再缓存历史图像。单图测试脚本和 HTTP 服务共用 `scripts/recovery_vlm_single_image.py` 中的提示词、固定语言及结果校验。模型输入为当前任务和一张图像，按单图脚本默认的 `--trigger none`、空 `--context` 生成完全相同的提示词；检测器事件用于触发和日志关联，不另外改变这份提示词。

分类规则与单图测试一致：

- 水壶明确完全翻倒或横躺，并且由桌面/盘面支撑：`KETTLE_TIPPED_OVER`，优先扶正；夹爪夹持时的倾斜不属于此类。
- 水壶未被抬离桌面，仍受桌面支撑，且未放上盘子：`KETTLE_GRASP_FAILED`。
- 只要图像确认水壶至少有一部分在绿色盘子上但没有居中，就选择 `KETTLE_PLACEMENT_MISALIGNED`；SAM2 放置偏移是辅助证据，不是额外前提。
- 只有明确看到水壶直立且已居中放在绿色盘子上：`NO_CLEAR_FAILURE`。
- 只有完全看不清水壶姿态、盘面接触或桌面支撑关系：`UNCERTAIN_FAILURE`。

不再要求额外证明曾尝试抓取或已经松爪。模型只选恢复 ID，完整英文文本由固定映射填入。服务把图像最长边缩到最多 640 像素，与单图脚本默认设置一致。

更新后需要重新启动 Qwen 服务；已经运行的服务不会自动加载新代码。例如在单独终端用 CPU 启动：

```bash
cd "$HOME/project/Evo-RL"
conda run --no-capture-output -n qwenvl python scripts/recovery_vlm_qwen_service.py \
  --model-path "$HOME/.cache/huggingface/hub/models--unsloth--Qwen3-VL-4B-Instruct" \
  --device-map cpu \
  --host 127.0.0.1 \
  --port 8765
```

采集命令保留原有 VLAC/SAM2 配置，Qwen 部分使用：

```bash
  --recovery_vlm.enable=true \
  --recovery_vlm.service_url=http://127.0.0.1:8765/predict \
  --recovery_vlm.camera_keys='[head]' \
  --recovery_vlm.max_new_tokens=512 \
  --recovery_vlm.request_timeout_s=300.0 \
  --recovery_vlm.output_path=./outputs/kettle_recovery_vlm_single_image.jsonl
```

输出包含物体状态、位置关系、失败原因、自评置信度、证据、恢复 ID 和完整英文指令，打印在采集终端并保存到 `recovery_vlm.output_path`。干预时间和检测器原始日志仍以 `intervention_detected` 事件立即写入，随后 `prediction` 事件关联原触发事件。单图结果的 `frame_count=1`、`clip_duration_s=0`，`frame_elapsed_s` 为截图时的 episode 时间。

`sample_interval_s`、`history_duration_s`、`max_frames` 保留以兼容旧命令，但不再控制图像采样，传入旧值也始终只发送一张图。默认输出上限已改为 512；旧命令显式指定 `max_new_tokens=160` 时仍会覆盖默认值，应改为 512，以容纳物体描述和诊断 JSON。

继续沿用已有的异步等待策略：最多一个执行中请求和一个待处理快照。模型繁忙时，新干预会替换待处理快照为最新图像，并合并其触发事件；每条检测器告警仍分别写日志。单张图减少视觉输入量，但 CPU 推理仍需等待模型完成才能打印诊断。
