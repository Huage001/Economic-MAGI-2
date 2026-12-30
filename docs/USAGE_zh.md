# Ascend950 推理指南

[English](USAGE.md) · **中文**

## 一次运行完整链路

在仓库根目录按[权重说明](WEIGHTS_zh.md)设置路径。`bash example.sh` 和不带任何参数的 `bash run.sh` 执行同一个示例。未指定设备时默认使用 4 张卡，950DT 使用 MXFP4。

默认生成 896×512、12.5 fps、10 秒的原片，再经 LTX 空间和时间各 ×2，输出 1792×1024、25 fps、249 帧的视频。LTX 默认细化两步，视频 sigma 为 `0.725 → 0.421875 → 0`。音频保持干净并参与联合前向，封装时使用原始音轨。

```bash
source env.sh
# 离线预览，不加载权重
bash example.sh --dry-run
# 首次运行先准备文本编码器和 VAE
python prepare_base.py --aux
# 运行默认任务，结束后释放本次启动的服务
bash example.sh
# 也可另选设备与超分后端
bash example.sh --devices 0,1 --sr-backend wan21 --sr-scale 2
```

示例在 1、2、4、8 张卡上默认使用常驻 LTX。Wan 默认分阶段执行。设置 `MAGI2_RESIDENT_SR=0` 可强制分阶段处理。量化权重优先复用本地目录。缺少默认四位模型时，启动器从 `hf://Huage001/Economic-MAGI-2/MXFP4` 下载本分支所需的文件。已有全部权重可用 `MAGI2_SR_SOURCE=local bash example.sh --source local` 离线运行。

直接运行 BF16、使用动态 INT8 或在本地量化四位模型时，先运行 `python prepare_base.py --all` 准备原始 BF16 和辅助模型。动态 INT8 使用 `--quant w8a8`，四位转换使用 `--source quantize`。详见[量化配方](QUANT_RECIPES_zh.md)和[超分资源](SR_ASSETS_zh.md)。

`bash run.sh` 带参数时沿用原片入口，例如 `bash run.sh --quant w8a8 --prompt "A fox in snow." --resolution 512p --fps 12.5 --seconds 10`。已有常驻服务时，使用 `generate.py` 提交请求。该客户端默认只生成原片，可加 `--sr` 开启 LTX，或加 `--export-latent` 仅额外导出 Wan latent，供[独立后处理](../sr/COLD.md)使用。

### 使用原始 BF16 权重

准备好完整权重后，在空闲设备上任选一条命令。`--quant bf16` 指定 MAGI 的推理精度。LTX 超分的 DiT 仍为 INT8。

```bash
# 运行完整示例，默认包含 LTX 超分
bash example.sh --quant bf16

# 只生成 MAGI 原片
bash run.sh --quant bf16 --prompt "A fox in snow." --resolution 512p --fps 12.5 --seconds 10
```

BF16 模式下，专家权重默认保存在主机内存中，按头流式传入设备。主机内存和传输带宽需求很高。如果显存不足以同时常驻 MAGI 与超分模型，可用 `MAGI2_RESIDENT_SR=0 bash example.sh --quant bf16` 分阶段运行。

## 使用常驻服务

用 `MAGI2_QUANT=bf16 bash opt/serve_magi2.sh start` 启动 BF16 服务。若已有其他精度的服务在运行，改用 `MAGI2_QUANT=bf16 bash opt/serve_magi2.sh restart`。等 `/health` 报告 `quant` 为 `bf16` 后，再运行 `python generate.py --quant bf16 --prompt "A fox in snow."`。客户端只核对服务精度，精度不符时不会提交生成请求。

执行 `source env.sh`。客户端会按 `/health` 中的 `world_size` 把后处理交给同一组进程。每个代码目录管理一个服务，默认日志在 `logs/magi2_api.log`，任务在 `output/api_videos/<job_id>/`。客户端和服务要能访问相同的任务目录与本地套接字。

### 分卡与模型

```bash
export MAGI2_DEVICES=0,1,2,3       # 也可设为 0、0,1 或 0,1,2,3,4,5,6,7
export MAGI2_API_PORT=8088
export MAGI2_QUANT=mxfp4           # 或 int8、bf16
export MAGI2_RESIDENT_SR=1          # 仅生成原片时可以设为 0
bash opt/serve_magi2.sh start
curl -fsS "http://127.0.0.1:$MAGI2_API_PORT/health"
```

`start` 先准备所选精度的权重，再启动后台服务。`logs` 查看进度，`status` 查看状态，`stop` 和 `restart` 会检查是否有排队或运行中的任务。更改卡数或推理精度需要重启。单次运行基础模型也可以用以下命令，先确保选中的卡空闲。

```bash
MAGI2_DEVICES=0,1 bash run.sh --quant int8 --prompt "A fox walks in the snow." \
  --resolution 448x256 --fps 12.5 --seconds 2 --seed 42
```

`run.sh --plan` 只读参数，`--check` 核对已有模型与运行依赖。正常运行支持 `--prompt-file`、`--image`、`--reference-groups` 和 `--samples`，详见 `bash run.sh --help`。服务与一次性推理共用 [Ascend950 参数](../opt/a5_env.sh)。

下表列出默认 MXFP4 配置。选择 BF16 时，Qwen 在 1、2 卡上默认使用 `stream`，在 4、8 卡上默认使用 `pp_bf16`。Rust 分块上限仅适用于 MXFP4。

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
| `--sr-start` | 默认 100%。`75%`、`75` 或 `0.75` 对应 16 步中的 12 步，按向上取整计算。提前结束时使用最后一步 velocity 预测干净样本 x₀ 再交接，需开启超分或导出 latent。 |
| `--no-sr`、`--sr` | 默认只生成原片。`--sr` 等价于选择 `--sr-backend ltx`。 |
| `--export-latent` | 只保存原片和 Wan latent，可与 `--sr-start` 配合。与 `--sr`、`--no-sr`、`--sr-backend` 互斥。 |
| `--sr-backend ltx` | 空间 ×2。12.5 fps 输入再做时间 ×2，25 fps 输入保持帧数。复用固定文本条件和常驻 INT8 LTX，视频块稀疏默认保留 20%。音频参与细化前向，不加噪，复用原音轨。 |
| `--ltx-noise`、`--ltx-steps` | 默认 0.725 和 2，噪声范围 [0,1]。单独将任一选项设为 0 时跳过 DiT，仅上采样和解码。零值不可与显式正值同时使用。 |
| `--sr-backend wan21 --sr-scale 2` | Wan 2.1 FlashVSR 可选 ×2 或 ×4，保留原帧率、帧数和音轨。启动前设置 `FLASHVSR_ATTN=auto`、`bsa` 或 `dense`。独立执行默认使用 bsa，要求 950 原生 128×128 BSA。常驻服务默认使用 auto。 |

LTX 视频初始值为 `(1 - sigma) * 上采样结果 + sigma * 高斯噪声`。未指定 `--ltx-noise` 时，初始强度等于所选时间表的第一个 sigma。

| `--ltx-steps` | 视频 sigma 时间表 |
| --- | --- |
| 1 | `0.421875 → 0` |
| 2（默认） | `0.725 → 0.421875 → 0` |
| 3（原版） | `0.909375 → 0.725 → 0.421875 → 0` |
| 4 至 2048 | 按原版三步曲线在步序上做线性插值 |

显式指定 `--ltx-noise` 会按比例缩放所选时间表。强度为 1 时初始视频完全由噪声替代。12.5 fps 输入需要时间 ×2 放大器。LTX 2.5 和 2.3 的时间 ×2 权重 SHA-256 相同，可复用任一文件，路径见[超分资源](SR_ASSETS_zh.md)。

12.5 fps、10 秒原片为 125 帧，LTX 生成 249 帧。客户端 JSON 的 `output_path` 指向最终成片，`generation.output_path` 指向原片，`wall_s` 包含请求与后处理耗时。服务会在 `sr_backends` 中列出可用模型。Wan 复用常驻超分服务时，需在 LTX 一套权重之外准备额外 5 个 FlashVSR 文件。独立运行 Wan 无需 LTX，详见[分阶段说明](../sr/COLD.md)。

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
