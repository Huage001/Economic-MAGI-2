# MAGI-2 原始 BF16 推理与量化准备

[English](QUANT_RECIPES.md) · **中文**

三个分支共用 `prepare_quant.py`。从仓库根目录执行 `source env.sh`。启动器会优先复用本地成品，缺失时按下表准备。预量化模型包含 DiT 和音频统计。Qwen 和 VAE 另用 `python prepare_base.py --aux` 准备，约 55.34 GiB。超分依赖见[超分资源](SR_ASSETS_zh.md)。

| 分支 | `--quant` | 本地目录变量及默认位置 | 默认来源 |
|---|---|---|---|
| main、Ascend910B | `int4` | `MAGI2_RR_DIR`，`$MAGI2_CKPT_ROOT/int4-g64` | [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64)，约 265.01 GiB |
| Ascend950 | `mxfp4` | `MAGI2_MXFP4_DIR`，`$MAGI2_CKPT_ROOT/mxfp4` | [MXFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/MXFP4)，约 264.31 GiB |
| main | `nvfp4` | `MAGI2_NVFP4_DIR`，`$MAGI2_CKPT_ROOT/nvfp4` | [NVFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4)，约 277.81 GiB，已校准 |
| 三个分支 | `bf16` | `MAGI2_BF16_DIR`，`$MAGI2_CKPT_ROOT/base` | 直接加载原始 BF16 权重，保留 FP32 路由 |
| 三个分支 | `w8a8` 或 `int8` | `MAGI2_BF16_DIR`，`$MAGI2_CKPT_ROOT/base` | 加载原始 BF16 时动态量化 |

## 直接运行原始 BF16

三个分支都可以显式选择 `--quant bf16`，各分支的示例默认精度不变。先执行 `python prepare_base.py --all`，再用 `bash example.sh --quant bf16` 运行完整示例。若只生成原片，使用 `bash run.sh --quant bf16 --prompt "A fox in snow."`。`python prepare_quant.py --quant bf16` 不下载权重，也不执行校准、转换或打包。BF16 模式请省略 `--source`，或选择 `auto`、`local`。

MAGI 的稠密投影和 MoE 专家使用原始 BF16 权重，路由保留 FP32。Qwen 在 4、8 卡时默认用 `pp_bf16` 做流水并行，在 1、2 卡时默认用 `stream` 流式加载。超分后端沿用各自的精度，LTX 的 DiT 仍用 INT8。

基础模型约占 898.81 GiB，加上辅助文件共约 954.15 GiB 磁盘空间。默认将专家权重保存在主机内存中，按头流式传输到设备。请为主机内存和 I/O 带宽留足余量。量化模式的实测数据不适用于完整 BF16 推理。

## 下载与本地加载

下载已发布的四位成品时，按当前分支选择一条命令。下列地址都是内置默认值，`--url` 可以省略。只下载指定精度的权重，无需先下载 BF16。

从 `Huage001/Economic-MAGI-2` 新建下载任务时，如果所选版本的根目录包含 `config.json`，启动器会用它核对权重目录、清单文件名和格式。Hugging Face 根据对该文件的请求[统计模型下载量](https://huggingface.co/docs/hub/models-download-stats)。本地运行和断点续传复用已有权重或固定版本，不会再次请求该配置。

```bash
source env.sh
python prepare_base.py --aux

# main 或 Ascend910B
python prepare_quant.py --quant int4 --source download \
  --url hf://Huage001/Economic-MAGI-2/INT4-G64

# main（NVIDIA）
python prepare_quant.py --quant nvfp4 --source download \
  --url hf://Huage001/Economic-MAGI-2/NVFP4

# Ascend950
python prepare_quant.py --quant mxfp4 --source download \
  --url hf://Huage001/Economic-MAGI-2/MXFP4
```

`main` 分支已内置 `hf://Huage001/Economic-MAGI-2/NVFP4`。下载成品只需配套 `--aux` 辅助文件，无需采集校准数据。若要自行量化，请参阅[从 BF16 转换](#从-bf16-转换)。

已有本地成品时可直接指定对应目录。未指定 `MAGI2_RR_DIR` 时，保留对 `int4-g64`、相邻 G64 目录、`ckpt/int4` 和旧版 RedRoman 目录的搜索顺序。需要更换版本或配方时请指向新目录。准备好全部依赖后，以下命令可完整离线运行。

```bash
python prepare_base.py --aux --check
MAGI2_SR_SOURCE=local bash example.sh --source local
```

以上示例使用分支默认精度。在 `main` 上离线运行 NVFP4 时，先执行 `unset MAGI2_RR_ACT_BITS`，再把最后一行替换为 `MAGI2_SR_SOURCE=local bash example.sh --quant nvfp4 --source local`。

`--source` 优先于 `MAGI2_QUANT_SOURCE`，其次读取 `MAGI2_INT4_SOURCE`、`MAGI2_MXFP4_SOURCE` 或 `MAGI2_NVFP4_SOURCE`。下表适用于四位模型。目录已有成品时始终优先复用，推理前再检查分片。

| 模式 | 缺少成品时的行为 |
|---|---|
| `auto`（默认） | 续跑未完成的转换或下载。首次准备时，从对应的 G64、MXFP4 或 NVFP4 子目录下载 |
| `local` | 立即报缺失文件，不下载，不量化 |
| `download` | 从 Hub 下载已发布的 G64、MXFP4 或 NVFP4 成品 |
| `quantize` | 从本机 BF16 加载，按需采集激活峰值，转换并保存 |

NVFP4 与 MXFP4 采用相同的下载流程。若指定版本缺少文件，下载会中止。需要从 BF16 本地转换时，使用 `--source quantize`。

`MAGI2_INT4_URL`、`MAGI2_MXFP4_URL` 或 `MAGI2_NVFP4_URL` 可覆盖默认来源，支持 Hugging Face 仓库 ID、`hf://` 路径或 HTTPS 仓库目录链接。留空仍使用内置目录。可用 `--revision`、`MAGI2_INT4_REVISION`、`MAGI2_MXFP4_REVISION` 或 `MAGI2_NVFP4_REVISION` 指定修订。下载锁定首次解析的提交，默认并发 16 个文件，`MAGI2_DOWNLOAD_WORKERS` 可调整。中断后重跑原命令。

INT4-G64、NVFP4 和 MXFP4 的完整模型各有 1,196 个核心文件，包括 1,152 个专家分片、41 个稠密分片、音频统计及两份索引。下载器会检查分片头和索引。从 `Huage001/Economic-MAGI-2` 下载还需 `SHA256.json`，用于检查清单覆盖范围、两份索引和音频统计的哈希。首次下载时可设置 `MAGI2_VERIFY_HASHES=1` 全量校验，会额外读取整套权重。校验成功后才将暂存目录改名。

## 从 BF16 转换

先用 `python prepare_base.py --all` 准备完整的[原始 BF16 模型](https://huggingface.co/sand-ai/MAGI-2)和辅助模型，合计约 954.15 GiB，另需为转换结果预留空间。若已有相同文件，脚本按清单复用。校准时需要空闲设备，已有合适的激活统计可跳过采集。只准备权重时按分支任选一条转换命令。

```bash
source env.sh
export MAGI2_DEVICES=0,1,2,3
python prepare_base.py --all
# main 或 Ascend910B
python prepare_quant.py --quant int4 --source quantize
# main（NVIDIA）
python prepare_quant.py --quant nvfp4 --source quantize
# Ascend950
python prepare_quant.py --quant mxfp4 --source quantize
```

也可以由 `bash example.sh --source quantize` 在启动时转换当前分支的默认四位精度。在 main 分支使用 NVFP4 时，执行 `bash example.sh --quant nvfp4 --source quantize`。动态 INT8 使用 `bash example.sh --quant w8a8`，无需预先生成量化副本。

## 配方

- **动态 INT8** 采用 [vLLM Ascend 官方示例](https://github.com/vllm-project/vllm-ascend/blob/main/examples/quantization/llm-compressor/w8a8_int8_dynamic_moe.py) 的 [INT8 预设](https://github.com/vllm-project/compressed-tensors/blob/main/src/compressed_tensors/quantization/quant_scheme.py)。加载 BF16 时，每个进程按输出通道对本地专家和适用的稠密投影做对称量化，推理时激活按 token 动态量化。保留浮点路由和输出头，无需语料校准。MAGI 的专家参数是三维张量，仓库使用等价的分行打包和对应设备的动态算子，不依赖 vLLM 运行时。默认不写 INT8 副本，可选 `MAGI2_W8A8_CACHE`。独立工具 `python opt/quant/w8a8_int8_dynamic_moe.py --plan` 可估算跨卡数复用缓存的空间。Ascend950 旧缓存与新权重尺度不同，首次使用时会生成新键。
- **INT4 G64** 按 [RedRoman 的量化方法](https://github.com/RedRoman/MAGI-2-INT4) 采集 36 层 Gate/Up 和 Down 的逐专家、逐通道峰值。默认使用三条提示词、448×256、12.5 fps、10 秒、去噪步号 0/5/10/15。用 `RR_CALIBRATION` 指定 72 个张量的统计文件。先平滑，再按 64 元素分组拟合带符号 INT4 的最小均方误差尺度。平滑乘数为权重峰值与激活峰值之比的平方根，限制在 [1/32, 32]，未观测的通道取 1。Ascend910B 使用 W4A16。main 在 A100 上设置 `MAGI2_RR_ACT_BITS=4` 启用原生有符号 INT4 W4A4。
- **NVFP4** 用 `MAGI2_NVFP4_CALIB` 指定统计文件。默认复用 G64 的采集器，Gate/Up 在每个 MoE Head 内共享 256 个专家的通道峰值，平滑指数 0.25，Down 不平滑。随后进行 H32 旋转、E2M1 量化和每 16 元素 E4M3 尺度编码。A100 无原生 NVFP4 矩阵乘指令，`MAGI2_NVFP4_BACKEND=auto` 使用保留 W4A4 舍入的参考实现，解量化后做 BF16 矩阵乘，性能与原生 INT4 不同。
- **MXFP4** 用 `MAGI2_MXFP4_CALIB` 指定统计文件。默认采集同样三条提示词的 4 秒样本，仅需要 36 个 Gate/Up 峰值张量。Head 共享指数 0.25 的平滑乘数，Down 不平滑，执行 H32 旋转、32 元素分组和 950 原生动态 MX 量化。NVFP4 与 MXFP4 参数布局不同，成品不能互换。

执行 `python -B -m unittest test_prepare_quant` 可离线检查来源选择、版本锁定与断点恢复。测试不会启动真实权重下载。
