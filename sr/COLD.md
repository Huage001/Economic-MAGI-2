# Ascend 950DT 分阶段超分

独立运行 `post` 可用 1、2、4 或 8 张空闲卡。先完成 MAGI 生成并释放它占用的卡，或将导出的文件复制到另一台机器。冷启动每次按需加载模型，完成就退出，不运行额外的预热视频。常驻服务仍可按[原有流程](../docs/USAGE_zh.md)使用。

## 只生成原片和 latent

`bash example.sh --export-latent` 会自动生成原片和对应的导出文件。已有基础服务时，执行以下命令。只导出时无需启动常驻超分。使用返回的 `generation.job_dir` 找到输入文件。若要复用同一组 NPU，请先等队列清空并停止服务。

```bash
python generate.py --prompt "A fox in snow." --resolution 512p --fps 12.5 --seconds 10 --seed 42 --export-latent
bash opt/serve_magi2.sh stop
```

可加 `--sr-start 75%` 在第 12 步用速度估计干净样本。`--export-latent` 不能和 `--sr`、`--no-sr` 或 `--sr-backend` 同时使用。

## 输入和权重

一个任务只需 `sample_000.wan.safetensors`。它包含 Wan 2.2 latent、原始立体声、帧率、分辨率和种子等元数据。无需复制基础模型权重、原片或服务配置文件。两种超分可以按顺序读取同一份导出。

按[超分资源清单](../docs/SR_ASSETS_zh.md)准备文件，并参照[权重说明](../docs/WEIGHTS_zh.md)设置 `MAGI2_ASSETS`、`MAGI2_VENV`、`MAGI2_SR_CKPT_ROOT` 与依赖目录。可通过 `WAN22_VAE`、`WAN21_VAE`、`UNI_ROOT` 等覆盖默认位置。

- 两条路径都需要 Wan 2.2 和 Wan 2.1 的 VAE，以及 UniLatent 的共享骨干、已知插件、Wan 2.2 适配器及对应的 support profiles。
- Wan 独立后处理只需再准备 `WAN21_FLASH_WEIGHTS` 目录的 5 个 FlashVSR 文件。默认 `FLASHVSR_ATTN=bsa`，使用昇腾 950 的 `torch_npu.npu_block_sparse_attention`。
- LTX 还需要 UniLatent 的 LTX 适配器与 profiles、LTX 2.5 INT8 ConvRot、视频和音频 VAE、空间 ×2 放大器。12.5 fps 输入需要时间 ×2 放大器。LTX 2.5 和 2.3 的时间 ×2 权重 SHA-256 相同，可复用任一文件，路径见[超分资源](../docs/SR_ASSETS_zh.md)。推理复用仓库里的固定 SoL-H3 文本条件。

## 运行

在仓库根目录执行。示例从已有导出复制到临时任务目录，选用物理卡 0 和 1。按实际卡数修改 `ASCEND_RT_VISIBLE_DEVICES`，例如单卡用 `3`，四卡用 `0,1,2,3`，八卡用 `0,1,2,3,4,5,6,7`。

```bash
export SR_FORCE_COLD=1 ASCEND_RT_VISIBLE_DEVICES=0,1
IFS=, read -ra cards <<< "$ASCEND_RT_VISIBLE_DEVICES"
n=${#cards[@]}
mkdir -p output
job=$(mktemp -d "$PWD/output/sr-${n}card-XXXXXX")
cp /path/to/export/sample_000.wan.safetensors "$job/"

bash sr/run_sr.sh post --job "$job" --workers "$n" --backend ltx
bash sr/run_sr.sh post --job "$job" --workers "$n" --backend wan21 --scale 2
# 可选的 Wan ×4 采用连续两次 ×2，第一次只保留中间 latent
bash sr/run_sr.sh post --job "$job" --workers "$n" --backend wan21 --scale 4
```

`SR_FORCE_COLD=1` 可跳过常驻服务套接字。空闲检查会通过 `npu-smi info` 拒绝占用中的卡，并遵守 `MAGI2_LOCK_DIR` 及 `MAGI2_DEVICE_LOCK_DIRS` 中已有的设备锁。默认选取前 `--workers` 张可见卡，单卡也可以显式指定 `--npu`。每种输出只写一次。对比不同卡数或不同参数时，另建目录复制同一份输入。若 LTX 映射已成功而后续失败，可在没有成片的情况下直接运行 `bash sr/run_sr.sh refine --job "$job" --workers "$n"`。

## 输出与并行

下表列出输入为 10 秒、12.5 fps 时的预期尺寸。Wan 输出 125 帧，保留 12.5 fps。LTX 在相邻帧之间插帧，输出 249 帧、25 fps。两者都封装原始 10 秒音频。

| MAGI 输入 | Wan ×2 或 LTX ×2 | Wan ×4 |
| --- | --- | --- |
| 448×256 | 896×512 | 1792×1024 |
| 896×512 | 1792×1024 | 3584×2048 |
| 1280×720 | 2560×1440 | 5120×2880 |

- Wan 使用 Gloo 分发时间窗映射结果，再由每张卡独立处理空间分块。各卡使用同一噪声场，分块方案可能随卡数变化。成片和报告是 `sample_000.wan21.x2.mp4` 与 `result.wan21.x2.json`，×4 对应 `x4`。
- LTX 使用独立的映射和细化进程。多卡默认使用 HCCL TP 分摊 INT8 ConvRot 权重，单卡直接加载完整超分模型。默认保留 20% 的视频自注意力块，视频默认去噪 2 步，音频参与联合前向并保持干净。视频 sigma 时间表为 `0.725 → 0.421875 → 0`。可用 `--ltx-noise` 和 `--ltx-steps` 调整。仅设步数时，1 步从 0.421875 开始，3 步从 0.909375 开始，超过 3 步时按原曲线插值。成片和报告是 `sample_000.x2.mp4` 与 `result.json`。

实际显存与临时磁盘占用随分辨率和时长增加。Wan 可调小 `WAN21_TILE_AREA`（默认 3072），LTX 映射可调小 `UNI_MAX_WAN_TOKENS`（默认 7，最小 5，取奇数）。改动分块或映射窗口可能影响画面。比较冷启动总耗时时，使用外层 `time bash sr/run_sr.sh post ...`，包括进程启动、加载、映射、生成和封装。

## 950DT 的 LTX 并行设置

独立运行与常驻服务均默认使用 ND 格式的 INT8 权重（`LTX_INT8_NZ=0`）。多卡 TP 用 All-Reduce 合并输出和 Q/K 归一化所需的统计量（`LTX_TP_ROW=reduce`、`LTX_TP_NORM=reduce`），关闭异步预取（`LTX_TP_PREFETCH=0`）。在 950DT 双卡上实测，启用 exchange、异步预取和 NZ 的组合会在第一个去噪步骤长时间等待。建议沿用上述默认值。

## LTX 单卡与双卡显存

720p 输入经过补齐和时空上采样后，LTX 处理 33×46×80 个 latent token。单卡与双卡 TP 下，本地自注意力头数分别为 32 和 16。序列超过 65,536 token 时，默认启用下列节省显存的分块策略。相关变量设为 `0` 可关闭对应分块。

| 环境变量 | 默认分块 | 范围 |
| --- | ---: | --- |
| `LTX_BLOCK_HEAD_CHUNK` | 8 头 | 视频 BSA，保留每个头完整的时空网格和原路由预算 |
| `LTX_ATTN_QUERY_CHUNK` | 32768 个查询 | 普通注意力，所有查询仍可见完整 KV |
| `LTX_FFN_CHUNK` | 32768 行 | 单卡视频 FFN，两次线性投影和中间 GELU 一起分块。TP 已切分中间通道 |

独立运行的 LTX `result.json` 中，`max_peak_mib` 是细化阶段所有参与卡中最高的 PyTorch 显存分配峰值，单位为 MiB。该数值不包括单独运行的 UniLatent 映射进程、驱动或通信库预留的显存。
