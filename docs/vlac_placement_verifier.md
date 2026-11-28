# Grounded SAM 2 在线中心距离复核

从 episode 开始，复用录制进程的第三视角 `head` RGB 图像，记录承托物体中心，
跟踪放置物体并估计底部中心。VLAC 发出 `likely_complete` 疑似完成事件后，
只用两个中心的像素距离判断放置是否符合允许偏移，不要求两个中心完全重合。

worker 在独立的 `grounded_sam2` 环境运行，不打开相机，不读取电流或机器人状态。
输出出现在原 rollout 终端，不改变策略动作、人工接管状态、episode 结束或数据集成功标签。

## 开启与参数

保留机器人、策略、数据集和 VLAC 参数，替换原命令中的 `vlac.placement` 参数：

```bash
  --vlac.placement.enable=true \
  --vlac.placement.python_executable="$HOME/miniconda3/envs/grounded_sam2/bin/python" \
  --vlac.placement.grounded_sam_root="$HOME/project/Grounded-SAM-2" \
  --vlac.placement.source_query=kettle \
  --vlac.placement.target_query="green plate" \
  --vlac.placement.relation=center_distance \
  --vlac.placement.center_distance_threshold_px=12 \
  --vlac.placement.prepare_interval_s=2 \
  --vlac.placement.sample_interval_s=1 \
  --vlac.placement.redetect_interval_s=2 \
  --vlac.placement.confirm_s=2 \
  --vlac.placement.confirm_samples=3 \
  --vlac.placement.adjustment_grace_s=3 \
  --vlac.placement.ring_max_seat_clearance_px=60 \
  --vlac.placement.ring_max_width_scale=2.0 \
  --vlac.placement.ring_max_area_scale=3.0 \
  --vlac.placement.ring_track_max_center_jump_scale=1.5 \
  --vlac.placement.ring_track_min_iou=0.10 \
  --vlac.placement.ring_track_max_aspect_change=1.75 \
  --vlac.placement.ring_reacquire_max_prev_distance_scale=6.0 \
  --vlac.placement.ring_reacquire_max_peg_distance_scale=4.0 \
  --vlac.placement.ring_min_blue_fraction=0.20 \
  --vlac.placement.localization_timeout_s=3 \
  --vlac.placement.alert_cooldown_s=5 \
  --vlac.placement.debug_dir=./outputs/placement_debug
```

要求 `vlac.enable=true`、`vlac.decision_mode=value`、`vlac.camera_key=head`。
示例使用 Linux 路径，请使用本机实际位置。源码为 editable 安装时重启录制命令即可。
Python 路径留空时寻找当前 conda 环境旁的 `grounded_sam2`。
仓库路径留空时寻找 VLAC 仓库旁的 `Grounded-SAM-2`。
默认 worker 为 `<vlac.vlac_root>/tools/grounded_placement_worker.py`。

| 参数 | 含义 |
|---|---|
| `source_query` | 要放置的物体名称，例如 `kettle` 或 `cup` |
| `target_query` | 承托物体名称，例如 `green plate` 或 `saucer` |
| `center_distance_threshold_px` | 允许的最大中心距离，单位为 head 原始图像像素，等于阈值也通过 |
| `prepare_interval_s` | VLAC 触发前准备与跟踪的采样间隔 |
| `sample_interval_s` | VLAC 触发后的复核采样间隔 |
| `redetect_interval_s` | 跟踪期间重新运行 Grounding DINO 定位的间隔，丢失时立即尝试重定位 |
| `confirm_samples` / `confirm_s` | 至少多少个有效新帧、覆盖多长时间，才确认通过或失败 |
| `adjustment_grace_s` | 从 VLAC 触发起，最早允许输出偏移失败提示的时间 |
| `ring_max_seat_clearance_px` | ring-on-peg 模式允许的最大座面下方余量 |
| `ring_max_width_scale` / `ring_max_area_scale` | 当前圆环掩膜相对 episode 初始尺寸允许的最大放大倍数 |
| `ring_track_max_center_jump_scale` | 相邻跟踪中心跳变上限，按初始圆环宽度缩放 |
| `ring_track_min_iou` | 相邻圆环掩膜允许的最小 IoU |
| `ring_track_max_aspect_change` | 相邻圆环掩膜宽高比允许的最大变化倍数 |
| `ring_reacquire_max_prev_distance_scale` | 丢失后新候选距上一有效圆环的最大距离，按圆环宽度缩放 |
| `ring_reacquire_max_peg_distance_scale` | 丢失后新候选距目标柱子的最大水平距离，按圆环宽度缩放 |
| `ring_min_blue_fraction` | 圆环掩膜中蓝色像素的最低占比 |
| `localization_timeout_s` | 持续得不到有效中心时，多久后提示人工检查 |
| `alert_cooldown_s` | 重复人工干预文字的最短间隔，不暂停检测 |
| `max_result_age_s` | 允许的最大结果延迟，默认 5 秒 |
| `debug_dir` | 图像与数值证据目录，空字符串关闭保存 |

对象名称必须与任务一致，代码不自动解析任务描述。
旧 `relation=centered_on/inside_on` 仍可解析，但实际使用同一个中心距离判据。
旧 `center_pass_threshold`、`center_fail_threshold`、`support_radius_scale`、
`movement_threshold`、`improvement_threshold`、`target_min_iou`、`max_fit_error`、
`min_base_arc`、`min_target_arc`、`uncertainty_px` 不参与当前判定，可从命令删除。

默认使用本地 `groundingdino_swint_ogc.pth` 和 `sam2.1_hiera_small.pt`。
本地 SAM 2 需要支持 `add_new_frame` 和 `infer_single_frame` 流式接口；当前已配置仓库具备这些接口。
Grounding DINO 的 BERT 文本编码器也需要可读取的缓存。
不需要向 Evo-RL 环境安装 Grounded SAM 依赖。

`ring_on_peg` 模式要求圆环掩膜中心接近柱心、中心进入柱子下部，并且
`-ring_seat_tolerance_px <= seat_clearance <= ring_max_seat_clearance_px`。
柱心使用静态柱子掩膜拟合出的倾斜轴线，并在圆环中心所在图像高度计算，
避免用整根柱子的固定 median x 比较时，把柱子底部已经套好的圆环误判为偏移。
ring-on-peg 任务默认要求圆环中心至少进入暴露柱高的 75%，且圆环底部不低于
座面参考线（`ring_seat_tolerance_px=0`）。成功还必须连续满足至少 4 个新帧、
覆盖 3 秒；圆环在夹爪中短暂悬停不能触发成功。
圆环框宽度或掩膜面积相对 episode 初始圆环突然放大超过配置倍数时，
该帧会退回 `reacquiring`，不能用于成功或失败确认。每帧还会结合中心跳变、
相邻掩膜 IoU 和宽高比变化检查跟踪是否仍是同一个圆环；三项中至少两项异常时，
丢弃当前轨迹并立即重新运行 Grounding DINO。正常跟踪期间仍按
`redetect_interval_s` 周期执行身份校验。DINO 候选还必须通过蓝色像素比例和位置门控；
柱子座面附近的合法蓝环候选优先于已经漂移到桌面其他蓝色物体上的旧轨迹。VLAC 触发前，SAM2
仍可依据通过尺寸校验的稳定 `seated=True` 独立确认 placement success，
但不会独立输出放置失败。

## 通俗原理

1. 开始 episode 时先找到碟子，分割完整碟面，用其椭圆轮廓记录中心。
   人工控制期间也会准备中心，但不触发放置判定。
2. 用 SAM 2 在收到的新图像上跟踪水壶，间隔运行 Grounding DINO 校正身份。
   检测偶尔缺失或出现重复框时，已有连续跟踪可以继续提供当前掩码。
3. 水壶中心取底部，不取壶盖、壶把或整个检测框的中心。
   从底沿拟合圆盘中心；底沿不适合拟合时，用已学习的底部尺寸与当前底沿估计中心。
   对近期三帧估计取中位数减小跳动。
4. 碟子被壶遮挡后，继续使用本 episode 已记录的中心。
   当前帧的完整碟面若仍可可靠识别，可以刷新位置；遮挡碎片和整张桌面不能替换锚点。
5. VLAC 疑似完成后，计算 `distance_px = sqrt((base_x-target_x)^2 + (base_y-target_y)^2)`。
   `distance_px <= center_distance_threshold_px` 为通过，否则为偏移失败。
   不再用底部面积、越界、边界重合率或严格居中要求否决结果。

这里只根据两个中心的距离判断；确认帧数和时间用于抑制单帧噪声。
默认连续 3 个有效采样、跨度至少 2 秒确认；失败还等待触发后 3 秒的调整宽限。
通过后继续检测，后续偏移也能提示，人工接管会暂停复核并清除确认记录。
同 episode 的人工接管和相机异常保留碟子中心，新 episode 重新记录，禁止跨 episode 复用。

没有得到当前水壶掩码时不会拿上一帧中心冒充当前定位。
会先自动重新检测；持续丢失达到 `localization_timeout_s` 后输出明确的人工检查提示，
不会反复打印“放置对象不可用；继续观察”。定位恢复后可以重新确认 success。
定位失败提示表示无法获得测量，不能当作实测偏移超过阈值。

## 阈值标定与限制

`12px` 是针对当前 640×480 第三视角样本的初始值。
允许偏移范围是以碟子中心为圆心、半径为阈值的区域，不要求严格居中。
提高阈值会允许更大的偏移，降低阈值会更严格。
改变相机位置、分辨率或物体尺寸后应检查 debug 中正确与偏移样本的距离，重新设定阈值。
阈值不是毫米，也不是对所有任务保证准确的固定值。

启动时碟子应完整可见，头部相机应保持固定，承托物体应尽量保持原位。
承托物体在遮挡时移动无法只靠保存的中心察觉。
单路 RGB 中两中心接近仍可能发生悬停、倾斜或遮挡，中心距离也不等同于底部完全在碟内。
这里的 success 只表示中心距离检查通过，不保证物理接触或倒水等长序列所有步骤正确。

## 终端输出与证据

```text
Placement：收到 VLAC 疑似完成事件，开始比较底部中心与承托中心的距离。
Placement state=verifying, distance_px=6.2, threshold_px=12.0, base=[...], target=[...], age=0.3s, infer=0.2s
Placement success：物体已放准，中心距离 6.2px ≤ 12.0px。
需要人工干预：放置偏移超过允许范围，中心距离 18.1px > 12.0px。
需要人工干预：连续 3.0 秒未获得有效中心定位，请人工检查当前放置。
```

| 状态 | 含义 |
|---|---|
| `preparing` | VLAC 触发前，只准备锚点与跟踪 |
| `verifying` | 已触发，正在积累连续的有效距离测量 |
| `success` | 多帧距离在阈值内 |
| `fail` | 多帧距离超过阈值且调整宽限已结束 |
| `reacquiring` | 当前中心暂时丢失，自动重定位 |
| `tracking_lost` | 持续定位失败，提示人工检查 |

`age` 为图像采集至结果处理的延迟；`infer` 为单帧推理时间。
重复、过期及跨 episode 结果不能积累确认，缺失中心会清除连续确认。
worker 崩溃会在原终端明确提示人工检查，并提供详细日志路径。

证据目录按运行创建子目录，每次采样保存 JPG、JSON 和 NPZ。
绿色十字是碟子中心，绿色小圆是允许距离范围，黄色点是底部中心，红线连接两者。
JSON 保存 `base_center`、`target_center`、`initial_target_center`、`distance_px`、
`distance_threshold_px`、`base_method`、`target_method`、`source_status`。
NPZ 的 `rgb` 为未标注原图，`source` / `target` 为当前分割；目标使用锚点时 target 可为空。
跟踪内存保留有限近期帧，待处理队列只保留最新采样，避免长 episode 无限累积。

## 离线回放

```bash
conda activate grounded_sam2
python "$HOME/project/VLAC/tools/grounded_placement_worker.py" \
  --video "$HOME/project/Evo-RL/datas/ref1.mp4" \
  --grounded-sam-root "$HOME/project/Grounded-SAM-2" \
  --source-query kettle --target-query "green plate" \
  --center-distance-threshold-px 12 \
  --interval-s 1 --trigger-s 10 \
  --debug-dir /tmp/placement-replay
```

`trigger-s` 模拟 VLAC 触发时刻，回放只输出逐帧判据，不模拟在线延迟。
必须从包含完整碟子的准备画面开始，不能用带标注 JPG 当输入。

当前回放使用此前保存的 eval_test001 原始 RGB 采样帧，原视频已不在原路径。
41–55 秒的正确放置阶段 15 个采样全部通过，距离约 3.2–8.6px。
12–39 秒的偏移阶段有 2 个单帧距离短暂低于 12px，但未连续满足时序确认。
这只验证当前样本，不能据此报告所有任务的识别准确率。
