# Qwen3-VL 单图诊断测试

此脚本直接在 `qwenvl` 环境加载本地模型，输入一张图片，输出可见物体、画面位置、物体间关系、失败原因和固定英文恢复指令。它与 HTTP 服务共用 `scripts/recovery_vlm_single_image.py` 中的提示词、候选列表和校验函数，不启动服务、不连接相机或机器人，也不修改 rollout 配置或日志。

## 运行

在项目根目录执行，把 `--image` 替换成自己的 head 相机图片：

```bash
cd "$HOME/project/Evo-RL"

conda run --no-capture-output -n qwenvl python scripts/qwen_single_image_benchmark.py \
  --image /home/zhiyu/project/Evo-RL/head-image-test/7.png \
  --device-map cuda:0 \
  --max-image-side 640 \
  --max-new-tokens 512 \
  --output /home/zhiyu/project/Evo-RL/head-image-test/qwen_single_image_test.json
```

默认本地模型路径为 `$HOME/.cache/huggingface/hub/models--unsloth--Qwen3-VL-4B-Instruct`，也可用 `--model-path` 指定模型目录或 Hugging Face 缓存根目录。加载只读本地文件，不下载模型。

纯单图测试默认 `--trigger none`，不提供参考视频、历史图像或虚构告警。默认 CPU 推理；需要 GPU 测速时用 `--device-map cuda:0`，并确保有足够空闲显存。独立脚本会另加载一份模型，不复用已运行的 Qwen 服务。

可先添加 `--dry-run` 检查图片与提示词，此时不加载模型。`--repeat 3` 会在同一个模型实例中对同一张图重复测试三次；每次都包含独立的图像预处理和完整生成，第一次可能包含首次运行开销。

## 固定语言

| 失败原因 | 恢复 ID | 英文指令 |
| --- | --- | --- |
| `KETTLE_GRASP_FAILED` | `REGRASP_KETTLE_FROM_ABOVE` | Move the gripper above the kettle, align it with the kettle, and grasp the kettle again. |
| `KETTLE_TIPPED_OVER` | `UPRIGHT_KETTLE_THEN_REGRASP` | Upright the kettle first, then grasp the kettle again. |
| `KETTLE_PLACEMENT_MISALIGNED` | `REGRASP_KETTLE_AND_REPLACE_ON_PLATE` | Regrasp the kettle, align it with the green plate, and place it at the center of the green plate. |

`NO_CLEAR_FAILURE` 和 `UNCERTAIN_FAILURE` 对应空指令。模型只选 ID，由代码填入现有的完整英文文本，映射不合法时报告错误，不擅自修正。

## 有上下文的对照测试

如果需要比较“单图”和“单图 + 已知告警”的区别，可在同一条命令上添加：

```bash
--trigger vlac_stalled
```

其他可选值为 `sam2_placement_misaligned` 和 `sam2_tracking_lost`。也可通过 `--context "已知事实"` 补充真实的动作阶段信息。应分开保存报告，以免混淆测试条件；仅有停滞告警并不能证明发生过空抓。

## 如何读结果

终端打印原始模型回答、失败原因、证据、恢复 ID、完整英文指令和耗时。JSON 报告包含：

- `model_load_s`：依赖导入和模型加载耗时，只计一次。
- `runs[].preprocess_s`：图像/文本处理及搬运到模型设备耗时。
- `runs[].generation_s`：完整生成耗时，包含输入处理的模型前向计算和输出 token 解码；不是首 token 延迟。
- `runs[].total_s`：本轮预处理、生成、解码和结果校验耗时，不含模型加载。
- `runs[].input_tokens` / `output_tokens` / `output_tokens_per_s`：输入输出规模和生成阶段平均输出速度。
- `runs[].image_grid_thw`：processor 实际视觉网格；`input_image_size` 是传给 processor 前的尺寸，processor 仍可能调整尺寸。
- `runs[].raw_response`：模型原始文本，JSON 无效或被截断时也保留。
- `runs[].result`：校验通过的结构化结果；否则保存 `error` 并以非零状态退出。
- `runs[].hit_token_limit`：达到输出上限，需结合原文检查是否截断；可增加 `--max-new-tokens` 重试。

`--output` 会覆盖指定文件，请使用单独的测试报告路径。CPU 速度也受到实际 dtype、处理器、图片规模和输出长度影响，报告会记录这些测试条件。将 `--max-image-side` 降到 448 可作速度对照，但细节减少也可能改变诊断结果。

单图可用于测试可见姿态、接触与相对位置判断；它无法直接观测“之前抬起来又滑落”等过程，也无法保证像素级放置精度。按照当前固定规则，只要水壶有任何部位在绿色盘子上但没有居中，就选择 `KETTLE_PLACEMENT_MISALIGNED`，即使仍有一部分接触桌面；只有确认水壶没有任何部位在绿色盘子上，才选择 `KETTLE_GRASP_FAILED`。`NO_CLEAR_FAILURE` 只用于明确看到水壶直立且居中放在绿色盘子上的画面；`UNCERTAIN_FAILURE` 仅用于完全看不清关键关系。`confidence` 是模型自评，不是经过标注数据校准的准确率。若要估计诊断准确率，需要用多张有人工真值的独立图片比较。
