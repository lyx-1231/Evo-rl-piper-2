# Qwen3-VL 杯子失败诊断与恢复 language 选择（双 Conda 环境）

架构分为两个互不混装依赖的进程：

- `qwenvl`：加载本地 Qwen3-VL-4B，并运行仅监听 `127.0.0.1:8765` 的 HTTP 推理服务。
- `evo-rl`：LeRobot 正常连接 head/wrist 相机；每隔指定时间从已经读取的 RGB 观测中取帧，通过 HTTP 发送给 Qwen 服务，异步接收诊断并写入 JSONL。

当前功能是只读评估：**不会控制机械臂、触发接管、修改 LeRobot task，也不把模型建议写入数据集标签。**服务仅返回诊断字段和预先给定的恢复 language 编号/文本。请先用低风险场景评估，勿让未经验证的输出驱动机器人动作。

## 1. 在 `qwenvl` 启动 Qwen 服务

模型目录既可为 HF cache 仓库根目录，也可为包含 `config.json` 的 snapshot。服务使用本地文件，不会联网下载。环境中需要可用的 PyTorch/CUDA、Transformers（当前环境可用 4.57.1）、Accelerate、Pillow 和 NumPy；HTTP 服务只用 Python 标准库，无需安装 FastAPI/Uvicorn。

在项目根目录的终端运行，保持该进程开启：

```bash
conda run --no-capture-output -n qwenvl python scripts/recovery_vlm_qwen_service.py \
  --model-path /home/zhiyu/.cache/huggingface/hub/models--unsloth--Qwen3-VL-4B-Instruct \
  --host 127.0.0.1 --port 8765 --device-map auto
```

等待终端出现 `Qwen service ready` 后再启动录制。`--host 127.0.0.1` 只允许本机访问；如果两个进程在不同机器上，需要将服务绑定到受信任网卡地址并设置防火墙，同时把客户端 `service_url` 指向该地址。服务没有认证机制，不要直接暴露到公网或不受信任的网络。

可用以下命令检查服务健康状态：

```bash
curl http://127.0.0.1:8765/health
```

## 2. 在 `evo-rl` 启动 LeRobot 录制

在第二个终端用 `evo-rl` 环境运行原本的 `lerobot-human-inloop-record` 命令，并将这些选项追加到原有机器人、teleop、数据集参数后。下面只列新增参数，不要删除原命令必需的机器人/数据集参数。确保 `robot.cameras` 中相机键正好对应 `head` 与 `wrist`，并设置为 RGB：

```bash
--recovery_vlm.enable=true \
--recovery_vlm.service_url=http://127.0.0.1:8765/predict \
--recovery_vlm.camera_keys='[head,wrist]' \
--recovery_vlm.sample_interval_s=2.0 \
--recovery_vlm.request_timeout_s=90.0 \
--recovery_vlm.max_new_tokens=160 \
--recovery_vlm.output_path=/tmp/cup_recovery_vlm.jsonl
```

原命令完整形式仍是 `conda run --no-capture-output -n evo-rl lerobot-human-inloop-record <原有参数> <以上新增参数>`；将尖括号中的说明替换成你当前正在使用的原有参数。

客户端只在录制 episode 内工作；reset 等待期间不发送帧。它将相邻采样时刻的 head/wrist 四张图像编码为 JPEG，通过单个后台线程调用服务。若服务暂不可用、推理报错或超时，会把错误写入日志，录制循环继续；队列最多保留一个待处理请求，慢推理时用较新的样本覆盖尚未发送的旧样本。`request_timeout_s` 应大于模型在本机上的最长推理时间。

可以通过 `--recovery_vlm.recovery_languages='["重新抓取杯子","扶正杯子再抓取","请人工检查"]'` 自定义候选项。模型只返回编号，客户端按同一候选表还原原文。若要获得可靠的指标，请记录正常抓取、空抓、滑落、倾倒和遮挡等样例，并人工核对 JSONL 的失败类型、置信度和恢复指令。

## 3. 输出

默认日志 `/tmp/cup_recovery_vlm.jsonl`，每行是一个事件。`prediction` 包含 `episode_index`、重录区分用的 `attempt_index`、`sample_index`、`failure_detected`、`failure_reason`、`recovery_language_index`、`recovery_language`、`confidence`、`evidence`、客户端与服务端推理耗时及原始模型回复。`inference_error` 表示服务请求或响应校验失败。模型诊断不是安全认证，也不自动触发任何动作。
