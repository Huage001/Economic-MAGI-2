# Economic-MAGI-2 · NVIDIA A100

[English](README.md) · **中文** · [main · NVIDIA A100](https://github.com/Huage001/Economic-MAGI-2/blob/main/README_ZH.md) · [Ascend910B](https://github.com/Huage001/Economic-MAGI-2/blob/Ascend910B/README_ZH.md) · [Ascend950](https://github.com/Huage001/Economic-MAGI-2/blob/Ascend950/README_ZH.md)

当前分支为 **main**。先用 MAGI-2 生成带立体声的原片，再把 latent 交给 LTX-2.5 或 Wan 2.1 FlashVSR 超分。三个分支共用请求参数，算子、量化格式和显存管理按硬件适配。

| 分支 | 设备 | 示例默认 MoE | 其他精度 | 默认卡数 |
| --- | --- | --- | --- | ---: |
| main | NVIDIA A100 | G64 INT4 W4A4 | BF16、动态 INT8、[NVFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4) 参考实现 | 8 |
| Ascend910B | 昇腾 910B | G64 INT4 W4A16 | BF16、动态 INT8 | 8 |
| Ascend950 | 昇腾 950DT | [MXFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/MXFP4) W4A4 | BF16、动态 INT8 | 4 |

**默认示例**　执行 `bash example.sh`，按 10 秒、12.5 fps、种子 42 生成 896×512 原片，再用 LTX 做空间和时间 ×2。125 帧插值后保留首尾帧，得到 1792×1024、25 fps、249 帧。视频流时长 9.96 秒，音轨 10 秒。

## 1. 配置环境

首次安装请克隆 `main` 分支。如果本地已有该分支，直接进入仓库根目录即可。

```bash
git clone --branch main --single-branch https://github.com/Huage001/Economic-MAGI-2.git Economic-MAGI-2
cd Economic-MAGI-2
```

使用 Linux、Python 3.12、CUDA Toolkit 12.8（含 nvcc）、C++ 编译器、Rust、Git 和 Ninja。编译两个官方稀疏注意力扩展需要访问 GitHub 和 CUTLASS 子模块。请在仓库根目录使用 Bash。准备 FFmpeg、ffprobe、curl、flock 和 setsid，确认分配的设备空闲。使用现有环境可设置 `MAGI2_VENV` 为绝对路径。请在 `source env.sh` 前按机器实际情况修改权重根目录。预编译库需要匹配运行时 ABI。

```bash
git branch --show-current
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-venv.txt
MAX_JOBS=4 BLOCK_SPARSE_ATTN_FORCE_BUILD=TRUE python -m pip install --no-build-isolation -r requirements-sparse.txt
bash rust/build_reader.sh
export MAGI2_ASSETS="$PWD"
export MAGI2_DEVICES=0,1,2,3,4,5,6,7
source env.sh
python -c 'import torch, torchaudio, av, triton, block_sparse_attn, h3_sparse_attention; print(torch.cuda.device_count())'
( source sr/ltx_env.sh && python -c 'import ltx_stage; print(ltx_stage._api().sigmas)' )
bash example.sh --dry-run
```

最后一条命令只预览分辨率、帧数和采样参数，不占卡。若已有独立的 LTX 依赖目录，启动前设置 `LTX_DEPS`。音频导入失败时先检查 `torchaudio` 和 torch 版本是否匹配。

## 2. 准备 MAGI 权重并选择推理精度

[基础权重清单](manifest.json) 固定了 [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) 和辅助模型的版本。下载前在当前环境设置 `HF_TOKEN`，或使用同一 `HF_HOME` 执行 `HF_HUB_OFFLINE=0 hf auth login`。令牌请勿写入仓库或链接。下载命令单独联网，推理时读取本地文件。

### 已有四位成品，或从 Hugging Face 下载成品

只需另备 32 份辅助文件，约 55.34 GiB。成品目录应包含清单、稠密权重、专家分片和音频统计。已有权重时将 `MAGI2_RR_DIR` 指向清单所在目录。

这 55.34 GiB 是磁盘文件总量。Qwen3.5-27B 文本编码器占 51.77 GiB（24 份），Wan 2.2 VAE 占 2.63 GiB（1 份），EAR 音频 VAE 占 0.55 GiB（1 份），TurboVAED 视频解码器占 0.40 GiB（6 份）。各项独立四舍五入。Wan 2.2 VAE 与超分共用，估算总容量时只计一次。

```bash
python prepare_base.py --aux --workers 8
```

**选择一套四位权重**。下载 [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64) 或已校准的 [NVFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4)。两者共用上面的辅助文件，均可跳过原始 BF16 下载与本地校准。

| 权重 | 下载命令 | 默认目录 |
|---|---|---|
| INT4-G64（A100 默认） | `python prepare_quant.py --quant int4 --source download` | `$MAGI2_CKPT_ROOT/int4-g64` |
| NVFP4（H32，16 元素分组） | `python prepare_quant.py --quant nvfp4 --source download` | `$MAGI2_CKPT_ROOT/nvfp4` |

NVFP4 权重约 **277.81 GiB**，加上辅助文件合计约 **333.15 GiB**，超分权重另计。A100 上 NVFP4 使用参考实现，原生加速面向 SM100 和 SM120。详见 [NVFP4 下载与验证](docs/NVFP4_zh.md)。

已有权重时，将 `MAGI2_RR_DIR` 或 `MAGI2_NVFP4_DIR` 指向对应清单所在目录，运行上表命令时把 `--source download` 换成 `--source local`。下载器会锁定版本并校验文件。中断后重跑原命令即可续传。可用 `MAGI2_INT4_URL` 或 `MAGI2_NVFP4_URL` 覆盖下载地址。

### 直接运行 BF16、使用动态 INT8 或在本地量化

这三种方式都需要完整的 79 份文件。MAGI 原始 BF16 权重约占 898.81 GiB，加上辅助模型共约 954.15 GiB 磁盘空间。四位转换还需留出成品空间。先准备第 3 节超分文件，再任选一条启动命令。

```bash
python prepare_base.py --all
bash example.sh --quant bf16
bash example.sh --quant int4 --source quantize
bash example.sh --quant nvfp4 --source quantize
bash example.sh --quant int8
```

- `--quant bf16` 直接加载 MAGI 原始权重，保留 FP32 路由，无需校准或打包。专家权重按需从主机逐头传入设备，对主机内存和传输带宽要求很高。只生成原片可用 `bash run.sh --quant bf16 --prompt "A fox in snow."`。超分沿用各自的精度，LTX 的 DiT 仍为 INT8。
- 四位模型默认使用 `--source auto`，优先使用已有成品，其次续跑未完成的转换或下载。首次准备时默认下载所选的 INT4-G64 或 NVFP4 子目录。可用 `MAGI2_NVFP4_URL` 和 `MAGI2_NVFP4_REVISION` 指定来源及版本。换配方请使用新目录。`--source local` 只读本地量化成品，另设 `MAGI2_SR_SOURCE=local` 可让超分也只做本地校验。
- `int8` 和 `w8a8` 使用 [vLLM 官方动态 INT8 策略](https://github.com/vllm-project/vllm-ascend/blob/main/examples/quantization/llm-compressor/w8a8_int8_dynamic_moe.py)。加载时对权重按输出通道对称量化，推理时对激活按 token 动态量化。路由和输出头保留浮点，无需校准语料或安装 vLLM。可通过 `MAGI2_W8A8_CACHE` 缓存打包结果。
- 四位转换参考 [RedRoman 量化脚本](https://github.com/RedRoman/MAGI-2-INT4)。首次自动采集激活峰值，也可通过 `RR_CALIBRATION`（G64）或 `MAGI2_NVFP4_CALIB` 指定统计文件。G64 对每个专家的通道进行平滑，按 64 元素分组拟合有符号 INT4 的最小均方误差尺度。A100 的 G64 W4A4 使用原生有符号 INT4 矩阵乘法。`MAGI2_RR_ACT_BITS=16` 可做 W4A16 对照。NVFP4 采用 E2M1 和每 16 元素一组的 E4M3 尺度。A100 没有原生 NVFP4 指令，`MAGI2_NVFP4_BACKEND=auto` 在 W4A4 舍入后解量化做 BF16 矩阵乘，适合数值对照。详见 [INT4](docs/INT4_zh.md) 和 [NVFP4](docs/NVFP4_zh.md)。

详见[基础权重](docs/WEIGHTS_zh.md)和[量化配方](docs/QUANT_RECIPES_zh.md)。`python prepare_base.py --aux --check` 可检查文件大小，追加 `--verify` 校验已有文件的哈希。

## 3. 准备超分权重

先用下载账号在 [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) 接受许可并取得权限。用同一账号执行 `hf auth login` 或设置只读 `HF_TOKEN`。脚本直接从 Lightricks 下载 DiT、视频和音频 VAE、空间和时间放大器。

```bash
python sr/assets.py --backend ltx --list
python sr/assets.py --backend ltx --workers 8
python sr/assets.py --backend ltx --check --verify
```

| 选择 | 文件数 | 内容 |
| --- | ---: | --- |
| `ltx` | 20 | UniLatent 12 份、Wan VAE 2 份、22B INT8 ConvRot DiT、视频和音频 VAE、空间和时间放大器、仓库自带的 SoL-H3 固定条件 |
| `wan21` | 16 | UniLatent 9 份、Wan VAE 2 份、FlashVSR DiT、TCDecoder、固定提示词、投影器和解码头 |
| `all` | 25 | 两条路径共用 11 份。常驻服务需要同时支持两种超分时选此项 |

[超分清单](sr/upsamplers.json) 已固定四份 [UniLatent 转换权重](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_LTX25) 和配套的 [Wan 投影器与解码头](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_Wan21)。[支持配置](sr/manifest.json) 来自 RedRoman。[LTX 官方权重](sr/ltx_manifest.json)和[其他组件](sr/assets.json)直接从上游获取。LTX 需要先接受官方许可并登录，独立运行 Wan 无需 LTX 授权。

```bash
python sr/assets.py --backend wan21
bash example.sh --sr-backend wan21 --sr-scale 2
```

默认无需手填链接。若要覆盖个别来源，将下例保存为 `sources.json`，通过 `--config sources.json` 或 `MAGI2_SR_CONFIG` 指定。已有旧格式文件仍可成对复用。详见[超分权重说明](docs/SR_ASSETS_zh.md)。

```json
{
  "projector.safetensors": "/data/wan/projector.safetensors",
  "decoder_head.safetensors": "hf://Huage001/Economic-MAGI-2/Upsampler_Wan21/decoder_head.safetensors"
}
```

## 4. 启动一次完整推理

按已准备的权重选择一种精度。`bash example.sh` 默认使用 G64 INT4，缺少权重时会自动下载。仅下载了 NVFP4 时，请直接运行下面两行。

```bash
unset MAGI2_RR_ACT_BITS
bash example.sh --quant nvfp4 --source local
```

下面是独立的 G64 INT4 示例，任选一行执行。使用 NVFP4 时，在 `bash example.sh` 后加上 `--quant nvfp4 --source local`。

```bash
bash example.sh
bash example.sh --devices 0,1,2,3,4,5,6,7 --prompt "A fox walking through snow, soft footsteps." --seed 42
bash example.sh --resolution 448x256 --fps 25 --seconds 10 --sr-backend wan21 --sr-scale 4
bash example.sh --resolution 512p --sr-start 75% --sparse --teacache --ltx-steps 2
bash example.sh --resolution 720p --no-sparse --no-teacache --no-sr --dry-run
```

`example.sh` 在本机启动临时服务，等指定数量的进程就绪后提交一次请求，结束时关闭本次服务。已有服务在运行时请换一个代码目录或使用第 5 节的客户端。最后两行打印成片和 `example.json` 路径，默认在 `output/api_videos/<job_id>/`。`cold_wall_s` 包括准备、加载和停服时间。启动日志在 `logs/magi2_api.log`。`bash run.sh` 不带参数运行同一示例，带参数时保留原片推理入口。

| 参数 | 默认值与可选行为 |
| --- | --- |
| `--prompt` | 自定义画面和声音描述。省略时使用[默认提示词](opt/configs/default_prompt.txt)。 |
| `--devices` | 未指定时采用 `0,1,2,3,4,5,6,7` 或已有环境配置。可选 1、2、4、8 张不同的卡。可运行的尺寸取决于精度、主机内存和显存余量。 |
| `--resolution` | `512p` 和 `540p` 都是 896×512。`256p` 为 448×256，`720p` 为 1280×720。支持 `宽x高`，两边均须是 16 的倍数，超分时短边至少 128。 |
| `--fps`、`--seconds` | 12.5 或 25 fps，0.5 到 20 秒。用 `--dry-run` 查看取整后的帧数。 |
| `--sparse`、`--no-sparse` | 默认自动选择。强制 MAGI 使用混合稀疏注意力或全注意力，不改变超分注意力。 |
| `--teacache`、`--no-teacache` | 默认启用。做完整计算对照时关闭。 |
| `--sr-backend`、`--sr-scale` | 想让画面细节更丰富，选 LTX-SR（`ltx`，×2，输出 25 fps）。更看重与低分辨率原片的一致性，选 WAN-SR（`wan21`，×2 或 ×4），保留原始帧率和音轨。 |
| `--sr-start` | 默认完成全部 16 步。设为 75% 时在第 12 步用最后的 velocity 估计 `x0`，再交给超分。 |
| `--ltx-steps`、`--ltx-noise` | 默认两步，`0.725 → 0.421875 → 0`。一步从 0.421875 开始，三步从 0.909375 开始。可指定 0 到 1 的强度。只传 `--ltx-steps 0` 可跳过去噪。 |
| `--no-sr`、`--export-latent` | 前者只生成原片，后者还导出 `sample_000.wan.safetensors` 供单独超分。 |

## 5. 常驻服务和加速项

```bash
export MAGI2_DEVICES=0,1,2,3,4,5,6,7 MAGI2_QUANT=int4 MAGI2_RESIDENT_SR=1
MAGI2_RR_ACT_BITS=4 MAGI2_RR_RESERVE_GIB=15.5 bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh status
# 等 /health 返回对应的 quant、world_size 和 sr_backends 后再请求
python generate.py --prompt "A fox in autumn woods, leaves rustling." --resolution 512p --fps 12.5 --seconds 10 --sr
bash opt/serve_magi2.sh stop
```

- 直接调用 `generate.py` 默认只出原片，加 `--sr` 启用 LTX。要用 BF16 启动服务，请运行 `MAGI2_QUANT=bf16 bash opt/serve_magi2.sh start`。切换已运行服务的精度需将 `start` 改为 `restart`。客户端的 `--quant bf16` 只核对服务精度。服务端口默认 8088，可通过 `MAGI2_API_PORT` 修改。
- 全注意力保留本地 Q，合并 KV 后只做一次 All-Gather。`MAGI2_ATTN_SP=ulysses` 可切回两次 All-to-All。稀疏注意力走 Ulysses，前 4 步 Spark-H3、后 12 步块稀疏，后端为 [Spark-H3](https://github.com/zechengtang/Spark-H3) + [Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention)。`MAGI2_SPARK_KEEP` 和 `MAGI2_BLOCK_KEEP` 默认均为 0.10。服务默认 `MAGI2_TEACACHE_THRESHOLD=0.25`，`MAGI2_TEACACHE_MAX_SKIP=1`。
- MAGI 做序列并行和 MoE 专家分片。常驻 LTX 做张量并行，视频自注意力保留 20% 的块。文本直接读取固定条件。音频参与每一步前向，始终不加噪、不更新。25 fps 原片跳过时间放大器。
- 示例默认在八卡常驻 LTX，少卡则先释放原片模型再超分。设置 `MAGI2_RESIDENT_SR=0` 可显式分阶段运行。Wan 默认分阶段执行，只需准备对应的 16 份文件。详见[分阶段超分](sr/COLD.md)和[高级参数](docs/USAGE_zh.md)。
- 在仓库根目录用 `python -B -m unittest test_example test_generate test_prepare_base test_prepare_quant sr.test_assets` 做离线检查。

## 来源与修改

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

基于 [SandAI MAGI-2](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe)。本项目修改了采样、注意力、并行、量化、导出和服务，集成了硬件算子和超分组件。请查阅 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[第三方说明](opt/THIRD_PARTY_LICENSES.md) 及 [UniLatent](sr/vendor/uni/LICENSE)、[LTX](sr/vendor/ltx/LICENSE)、[FlashVSR](sr/vendor/flash/LICENSE-FlashVSR) 各自许可。
