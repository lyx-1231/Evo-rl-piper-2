# VLAC 在线人工干预提示

在 `lerobot_human_inloop_record.py` 的原 rollout 命令中追加：

```bash
  --vlac.enable=true \
  --vlac.python_executable=/home/zhiyu/miniconda3/envs/vlac/bin/python \
  --vlac.vlac_root=/home/zhiyu/project/VLAC \
  --vlac.model_path=/home/zhiyu/project/VLAC/models/VLAC \
  --vlac.reference_video=/home/zhiyu/project/Evo-RL/datas/eval_t1/videos/chunk-000/observation.images.head/episode_000004.mp4 \
  --vlac.camera_key=head \
  --vlac.sample_interval_s=1.0 \
  --vlac.decision_mode=window \
  --vlac.negative_score_threshold=-5 \
  --vlac.window_s=4.0 \
  --vlac.window_negative_count=2 \
  --vlac.window_score_threshold=-10 \
  --vlac.alert_cooldown_s=3
```

这些路径和窗口判据已设为当前机器的默认值，通常只需追加 `--vlac.enable=true`。
上例为了更频繁地重复提醒，将冷却时间改为 3 秒；代码默认仍为 10 秒。
原命令必须配置 `--policy.path=...`、机器人、遥操作设备和 dataset。
任务描述默认使用 `--dataset.single_task`；参考轨迹的任务是
`Put the kettle on the green plate.`，可用 `--vlac.task="..."` 单独覆盖检测任务。
从 Evo-RL 环境运行原采集命令，程序会自动启动 `vlac` 环境的子进程。
无需在 Evo-RL 环境重新安装 VLAC 或升级它的 Transformers。
两个仓库均使用当前本地源码，无需再次执行 `pip install -e .`。

## 相机配置

在原 `--robot.cameras` 字典里配置一次这个 `head`；保留策略需要的其他相机：

```yaml
head:
  type: orbbec
  serial_number: "CP9KB5300030"
  width: 640
  height: 480
  fps: 30
  color_mode: rgb
```

若只使用这一台相机，对应 CLI 是：

```bash
--robot.cameras='{head: {type: orbbec, serial_number: "CP9KB5300030", width: 640, height: 480, fps: 30, color_mode: rgb}}'
```

相机仅由机器人采集进程打开，`record_loop` 将 `robot.get_observation()["head"]`
已有 RGB 帧交给检测器。VLAC 子进程只接收图像和读取本地参考视频，不加载 Orbbec SDK，
不创建相机实例。不要同时运行占用该序列号的独立预览/采集程序，也不要在另一个相机键下重复配置该设备。
现有 RGB-D 采集扩展也可复用其输出的 `head` RGB 图像。

## 在线判据与生命周期

模型加载和一次参考帧预热发生在机器人、相机连接之前。模型准备失败会报错结束启动，
错误详情写入终端显示的 `/tmp/vlac-worker-*.log`，避免误以为检测已开启。

开始 episode 后保存首帧，每隔 1 秒采样一次。一次请求包含 6 张参考轨迹帧，以及
当前 episode 首帧、上一采样帧、当前帧。只需要已经出现的图像，无需 rollout 的完整视频。
帧保持 RGB uint8，模型沿用 VLAC 的 448×448 图像预处理。
推理在独立进程执行；图像编码和进程通信在后台线程中执行。
主循环只在采样时复制图像、投递队列、消费结果。
待处理队列最多保留最新一组帧，推理慢时不会积压整段视频。

`score` 是模型输出的原始相对进展分数，不是失败概率，也没有除以帧数或计算累计 value。
默认 `decision_mode=window`：保留最近 4 秒采样时间范围内的有效分数，
至少 2 次 `score <= -5` 且窗口内所有分数之和 `<= -10` 时，
在**运行采集命令的终端**输出：

```text
需要人工干预：VLAC 最近 4 秒内 2 次负进展，窗口总分=-16.00，当前 score=-8.00。
```

例如 `-8, 0, -8` 在第三个结果触发；`-8, +20, -8` 的总分为 +4，暂不触发。
窗口总分是规则使用的统计量，并不是实际任务完成百分比、全局 value 或失败概率。
中间的零分不会清除窗口证据，正分参与相加，历史证据随时间移出窗口。
窗口严格使用采样时间 `(当前结果采样时间 - window_s, 当前结果采样时间]`，
不是固定收集四条结果，也不必等满四秒才开始判断。
推理慢时可能跳过部分采样帧，规则只统计实际返回的有效结果，不插值、不补零。
两次提醒的间隔由 `alert_cooldown_s` 控制，冷却期间仍然持续评分和更新窗口。

若需要恢复原规则，设置 `--vlac.decision_mode=consecutive --vlac.consecutive_negative=2`。
只有该模式才使用 `consecutive_negative`，零分或高于阈值的分数会清除连续计数。
这是连续两次有效结果，不是要求分数连续保持两秒。
人工按原来的接管键（默认 `i`）切换控制权。提示本身只写日志。
人工接管期间暂停监测；释放接管后重新建立图像对，保留 episode 首帧。
每个 episode/重录都会重置计数。环境复位期间不提交帧，旧 episode 和旧控制模式的结果会被忽略。

以下情况会清除窗口及连续负进展证据：无效分数、缺失图像、结果超过 `max_result_age_s`（默认 5 秒），
或有效结果之间的采样时间跨度超过该时长。运行中子进程退出/超时会在采集终端打印
“VLAC 检测不可用”，保留人工接管流程。结束采集或异常退出时关闭并回收子进程。
默认 `inference_timeout_s=30`、`startup_timeout_s=180`，均可用 `--vlac.<字段>=...` 覆盖。

## 调整与限制

默认值是可运行的起点，需要用本任务的正常和失败 rollout 调整阈值。
本次窗口规则解决 `score <= -5` 与 `score=0` 交替导致连续计数清零的漏报，
并未增加新的全局视觉评分能力。一次负分后长期全零、纯停滞仍不触发默认规则。
如果需要覆盖这种情况，应另外校准较长时间跨度的图像比较、参考任务进展和完成状态判断。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `decision_mode` | `window` | `window` 为滑动时间窗口；`consecutive` 为原连续负分模式 |
| `window_s` | `4.0` | 窗口长度，按采样时间计算，单位秒 |
| `window_negative_count` | `2` | 窗口内至少几次分数小于等于 `negative_score_threshold` |
| `window_score_threshold` | `-10.0` | 窗口内全部分数的和必须小于等于此值，才满足窗口提示条件 |
| `negative_score_threshold` | `-5.0` | 单次分数计入负进展次数的阈值 |
| `consecutive_negative` | `2` | 仅 `consecutive` 模式使用 |

推荐先保持 `sample_interval_s=1.0`，只验证窗口规则的效果。
改为 0.5 秒会增大请求频率，也会缩短图像比较间隔，可能产生更多零分，不能保证更灵敏。
`alert_cooldown_s=3` 可在异常持续时更频繁地提醒；它不影响首次触发。
`sample_interval_s` 越大，图像对覆盖的动作越长，分数分布也会改变，应一起校准。
默认窗口规则最早在拿到两次满足条件的评分后触发，仍受采样间隔和推理耗时影响。
当前规则检测持续倒退；停滞（连续 0 分）不触发，以免将已完成任务或短暂停顿判作失败。
它也不提供碰撞、关节越限或急停检测。
参考视频和实时 `head` 应使用相近视角、任务和物体布置。

单 GPU 下独立进程仍会与策略争用显存和算力，实际 rollout 延迟需要实测。
有第二块 GPU 可指定 `--vlac.device_map=cuda:1`。
每次有效判断默认打印 score、图像对时间跨度、结果年龄、窗口负分次数、窗口总分和模式，
可用 `--vlac.log_scores=false` 关闭评分日志。
不要把结果持续过期理解为轨迹正常；检查 worker 日志、GPU 和推理耗时。

## 不连接硬件的验证

```bash
cd /home/zhiyu/project/Evo-RL
/home/zhiyu/miniconda3/envs/evo-rl/bin/python -m unittest discover \
  -s tests/scripts -p test_vlac_intervention_detector.py -v

cd /home/zhiyu/project/VLAC
/home/zhiyu/miniconda3/envs/vlac/bin/python -m unittest discover \
  -s tests -p test_online_worker.py -v

/home/zhiyu/miniconda3/envs/vlac/bin/python tools/vlac_online_worker.py \
  --video /home/zhiyu/project/Evo-RL/datas/eval_t1/videos/chunk-000/observation.images.head/episode_000004.mp4 \
  --reference-video /home/zhiyu/project/Evo-RL/datas/eval_t1/videos/chunk-000/observation.images.head/episode_000004.mp4 \
  --task "Put the kettle on the green plate." \
  --max-pairs 3
```

此前在 RTX 5090 D、现有 `evo-rl`/`vlac` 环境验证过模型及传帧链路：参考视频前三个一秒图像对返回 `+6、+4、+15`，
纯模型推理约 0.15 秒；包含跨环境通信的结果年龄约 0.19–0.20 秒。
当时使用原连续模式，正向逐秒回放无提示，倒放回放中连续 `-30、-20` 触发提示。
本次窗口规则使用无硬件评分序列回归测试覆盖交替负分/零分、正分抵消、时间窗口、冷却、过期和模式切换。
这些验证不代表真实失败检测准确率；未为本次规则修改连接机器人或相机做 rollout。
