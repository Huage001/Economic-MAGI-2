# A5 推理指南

在仓库根目录运行 Bash，按 [权重说明](WEIGHTS.md) 准备路径并执行 `source env.sh`。首选 `generate.py` 驱动常驻服务，客户端会按 `/health` 中的 `world_size` 把后处理交给同一组进程。每个代码目录管理一个服务，默认日志在 `logs/magi2_api.log`，任务在 `output/api_videos/<job_id>/`。客户端和服务要能访问相同的任务目录与本地套接字。

## 分卡与模型

```bash
export MAGI2_DEVICES=0,1,2,3       # 也可设为 0、0,1 或 0,1,2,3,4,5,6,7
export MAGI2_API_PORT=8088
export MAGI2_QUANT=mxfp4           # 或 int8
export MAGI2_RESIDENT_SR=1          # 仅生成原片时可以设为 0
bash opt/serve_magi2.sh start
curl -fsS "http://127.0.0.1:$MAGI2_API_PORT/health"
```

`start` 在后台准备权重、检查模型并启动 torchrun。`logs` 查看进度，`status` 查看状态，`stop` 和 `restart` 会检查是否有排队或运行中的任务。更改卡数或量化模式需要重启。`generate.py --quant` 只校验当前模型。单次运行基础模型也可以用以下命令，先确保选中的卡空闲。

```bash
MAGI2_DEVICES=0,1 bash run.sh --quant int8 --prompt "A fox walks in the snow." \
  --resolution 448x256 --fps 12.5 --seconds 2 --seed 42
```

`run.sh --plan` 只读参数，`--check` 核对已有模型与运行依赖。正常运行支持 `--prompt-file`、`--image`、`--reference-groups` 和 `--samples`，详见 `bash run.sh --help`。服务与一次性推理共用 [A5 参数](../opt/a5_env.sh)。

| 卡数 | Qwen 流水并行 | 每卡每个 MoE 层负责的头数 | Rust 分块上限 | 常驻 LTX |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 16 | 20480 | TP1 |
| 2 | 2 | 8 | 24576 | TP2 |
| 4 | 4 | 4 | 24576 | TP4 |
| 8 | 8 | 2 | 39000 | TP8 |

MAGI 采用序列并行。全注意力默认本地 Q、合并的 KV All-Gather，保留 GQA 和多模态边界，可传 `attn_sp=ulysses` 对照。稀疏注意力按头做 Ulysses 交换。MoE 独立按头分区，每头 256 个专家。显存不足时按头从主机流式读入。超分按需暂时卸载 MAGI 专家，再按预算恢复。

## 请求参数

```bash
p="A red fox walks through fresh snow among pine trees."
python generate.py --prompt "$p" --resolution 512p --fps 12.5 --seconds 10 \
  --seed 42 --sparse --teacache --sr-backend ltx --sr-start 75%
python generate.py --prompt "$p" --resolution 448x256 --fps 25 --seconds 2 \
  --no-sparse --no-teacache --sr-backend ltx --ltx-noise 0.4 --ltx-steps 1
python generate.py --prompt "$p" --resolution 256p --fps 12.5 --seconds 10 \
  --sr-backend wan21 --sr-scale 4 --sr-start 100% --dry-run
```

| 参数 | 行为 |
| --- | --- |
| `--resolution` | `256p` 为 448×256，`512p` 与 `540p` 均为 896×512，`720p` 为 1280×720。自定义 `宽x高` 的两边须为 16 的倍数，超分每边至少 128 像素。 |
| `--fps`、`--seconds` | 12.5 或 25 fps，时长 0.5 至 20 秒。按 VAE 时间步取整。用 `--dry-run` 预览帧数和尺寸，不分配显存。长视频和大尺寸仍可能超出显存。 |
| `--sparse`、`--no-sparse` | 强制混合稀疏或全注意力。省略时，少于 14337 个视频 token 用全注意力，其他用前 4 步 Spark-H3（R=0）和后 12 步 BSA。两段默认均保留 10%。 |
| `--teacache`、`--no-teacache` | 默认开启，阈值 0.25，最多连续跳 1 次。只作用于基础阶段。 |
| `--sr-start` | 默认 100%。`75%`、`75` 或 `0.75` 对应 16 步中的 12 步，按向上取整计算。提前结束时使用最后一步 velocity 预测干净样本 x₀ 再交接，需开启超分。 |
| `--no-sr`、`--sr` | 默认只生成原片。`--sr` 等价于选择 `--sr-backend ltx`。 |
| `--sr-backend ltx` | 空间 ×2。12.5 fps 输入再做时间 ×2，25 fps 输入保持帧数。复用固定文本条件和常驻 INT8 LTX，视频块稀疏默认保留 20%。音频参与细化前向，不加噪，复用原音轨。 |
| `--ltx-noise`、`--ltx-steps` | 默认 0.909375 和 3，噪声范围 [0,1]。任一设为 0 时只执行上采样并解码。 |
| `--sr-backend wan21 --sr-scale 2` | Wan 2.1 FlashVSR 可选 ×2 或 ×4，保留原帧率、帧数和音轨。启动前设置 `FLASHVSR_ATTN=auto`、`bsa` 或 `dense`。默认自动选择 950 的 128×128 原生 BSA，严格模式不支持时会报错。 |

12.5 fps、10 秒原片为 125 帧，LTX 生成 249 帧。客户端 JSON 的 `output_path` 指向最终成片，`generation.output_path` 指向原片，`wall_s` 包含请求与后处理耗时。服务会在 `sr_backends` 中列出可用模型。Wan 复用常驻超分服务，需在 LTX 一套权重之外准备额外 5 个文件。

## HTTP 分阶段调用

`enable_sr` 让服务额外导出 `sample_000.wan.safetensors`。原片接口不会自动执行第二阶段。以下示例假设 4 卡服务，其他卡数把 `--workers` 改成实际 rank 数。

```bash
result=$(curl -fsS "http://127.0.0.1:${MAGI2_API_PORT:-8088}/v1/videos/generations" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A fox in autumn woods.","resolution":"512p","fps":12.5,"seconds":10,"seed":42,"enable_sr":true,"sr_start":0.75,"sparse_attention":true,"teacache":true}')
job=$(python -c 'import json,sys; print(json.load(sys.stdin)["job_dir"])' <<<"$result")
bash sr/run_sr.sh post --job "$job" --workers 4 --backend ltx --ltx-noise 0.6 --ltx-steps 2
# 使用同一份导出走 Wan，需先备齐 FlashVSR 权重
bash sr/run_sr.sh post --job "$job" --workers 4 --backend wan21 --scale 2
```

默认监听本机。服务没有内置鉴权，跨机器使用可通过 SSH 转发本地端口，后处理仍需在服务所在机器运行。
