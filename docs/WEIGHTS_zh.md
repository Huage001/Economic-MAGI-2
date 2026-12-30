# 权重、固定文本缓存与离线依赖

[English](WEIGHTS.md) · **中文**

## 从 Hugging Face 准备 MAGI 权重

先在仓库根目录设置 `MAGI2_ASSETS`。按需求从下面两条命令中选择一条。已在本地准备完成的文件会直接复用。

```bash
export MAGI2_ASSETS=/data/MAGI-2
source env.sh

# 已有或计划下载四位成品，只补充 Qwen、EAR VAE、Turbo VAE 和 Wan 2.2 VAE
python prepare_base.py --aux

# 直接运行 BF16、启用动态 INT8、采集校准数据或自行转换四位模型
python prepare_base.py --all
```

| 范围 | 内容 | 预计容量 |
| --- | --- | ---: |
| `--aux` | [原始清单](../manifest.json) 中的 32 份辅助文件。四位成品目录需自带 `audio_latent_stats.safetensors`。 | 55.34 GiB |
| `--all` | 上述辅助文件及 47 份原始 BF16 文件（约 898.81 GiB，含 41 个 DiT 分片）。 | 954.15 GiB |

- 下载依赖 `huggingface_hub`。如需鉴权，在环境中提供只读 `HF_TOKEN` 或使用对应 `HF_HOME` 下的登录状态。下载命令单独启用联网，推理仍离线。
- 默认写入 `$MAGI2_ASSETS/ckpt`。可在加载 `env.sh` 前设置 `MAGI2_CKPT_ROOT`。下载器尊重 `MAGI2_BF16_DIR` 和 `WAN22_VAE`，若本地检查工具只识别默认布局，请将标准路径软链接到对应的现有目录或文件。
- `python prepare_base.py --aux --list` 可离线查看版本与目标路径。改用 `--check` 离线核对文件大小，追加 `--verify` 还会读取每个已有文件，核对 LFS SHA-256 或 Git blob 标识。
- 新下载文件发布前自动校验内容，已有文件异常时报告错误并保留原件。中断后在原目录重复执行即可复用 Hub 暂存数据。默认最多同时下载 8 个文件，支持 `--workers` 和 `MAGI2_DOWNLOAD_WORKERS`。
- 四位权重由 [prepare_quant.py](../prepare_quant.py) 独立管理，默认从 [Huage001/Economic-MAGI-2](https://huggingface.co/Huage001/Economic-MAGI-2) 下载对应的 [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64)。超分另用 `python sr/assets.py --backend ltx`、`wan21` 或 `all`，详见 [Wan 和 LTX 超分权重](SR_ASSETS_zh.md)。

本项目按本地文件加载模型。先按各模型的许可取得指定版本，再将文件复制或链接到推理环境。**`fetch.py --check` 只核对原始权重清单中的路径和字节数，不会下载、补齐文件或验证内容哈希。** `env.sh` 会开启 Hugging Face 离线模式。

| 要运行的功能 | 要准备的内容 |
| --- | --- |
| RedRoman INT4 G64 | [准备 INT4 目录和检查分片](INT4_zh.md)，第 2 节只需辅助模型。可配合第 4 至 6 节超分。 |
| 仅生成 MAGI 原片 | 第 1、2 节。可按第 3 节改用 INT4 或 NVFP4。启动服务时设置 `MAGI2_RESIDENT_SR=0`。 |
| 常驻 LTX 超分 | 第 1、2、4、5 节。MAGI 可用默认 W8A8、原始 BF16 或上面的 INT4 权重。 |
| 常驻 Wan 2.1 / FlashVSR 超分 | 在 LTX 常驻环境上增加第 6 节的 5 个文件。两种后端共用 UniLatent，服务启动会先预载 LTX。使用[独立 Wan 后处理](../sr/COLD.md)可跳过 LTX 依赖。 |

## 1. 设置路径与依赖

在仓库根目录打开 Bash。以下示例将权重放在仓库内，使用已装好依赖的 `.venv`。若权重在独立磁盘，将第一行改为实际绝对路径，指向同时容纳 `ckpt/` 和 `sr/ckpt/` 的父目录。所有路径覆盖都应在 `source env.sh` 之前设置。

```bash
export MAGI2_ASSETS="$PWD"
export MAGI2_VENV="$PWD/.venv"
export MAGI2_SR_DEPS="$PWD/sr/deps"
export LTX_DEPS="$MAGI2_SR_DEPS"
source env.sh
```

- `MAGI2_HOME` 由脚本定位到代码根目录。`MAGI2_CKPT_ROOT` 默认是 `$MAGI2_ASSETS/ckpt`，可单独指定到包含 `base/` 的目录。代码目录下的 `tmp/`、`logs/`、`output/` 要可写。
- 按当前分支的 [中文安装说明](../README_ZH.md#1-配置环境)（[English](../README.md#1-install)） 准备与硬件匹配的 PyTorch、torchvision、torchaudio。昇腾环境还需要匹配的 `torch_npu` 和 CANN，可通过 `MAGI2_CANN` 指定工具包根目录。NVIDIA 环境使用 CUDA 版 PyTorch。确认 `ffmpeg`、`ffprobe` 在 `PATH` 中。
- `MAGI2_VENV/bin/python` 需能导入本分支所需 Python 包。Qwen 加载器要求 `transformers==5.17.0`。可对照 [requirements-venv.txt](../requirements-venv.txt) 核对依赖，硬件运行时需另行准备。
- 超分依赖可装进同一虚拟环境，也可将与当前 Python 和平台匹配的已安装包放在 `MAGI2_SR_DEPS`、`LTX_DEPS` 指向的目录。目录下应能直接导入包，例如 `av`、`colour`、`scipy`。保留仓库内 `sr/vendor/uni/`、`sr/vendor/ltx/` 和 `sr/vendor/flash/` 的源码结构。运行脚本会设置导入路径，单独调试 LTX 时再执行 `source sr/ltx_env.sh`。

## 2. MAGI 原始 BF16 权重与默认 W8A8

[manifest.json](../manifest.json) 共 79 个文件，约 954.15 GiB。每一行给出 Hugging Face 的 `repo`、固定版本 `revision` 和该版本内的 `path`。本地存放规则为 `$MAGI2_CKPT_ROOT/<folder>/<path>`，保留原始文件名、子目录和清单中的隐藏文件、许可文件、说明文件。

| `folder` | 模型仓库 | 文件数 | 主要文件 |
| --- | --- | ---: | --- |
| `base` | `sand-ai/MAGI-2` | 47 | `model.safetensors.index.json`、`model-00001-of-00041.safetensors` 至第 41 片、`audio_latent_stats.safetensors` |
| `text_encoder` | `Qwen/Qwen3.5-27B` | 24 | `model.safetensors.index.json`、`model.safetensors-00001-of-00011.safetensors` 至第 11 片，以及配置、分词器、聊天模板和图像、视频预处理文件 |
| `ear_vae` | `earlab/EAR_VAE` | 1 | `pretrained_weight/ear_vae_44k.pyt` |
| `vae` | `Wan-AI/Wan2.2-TI2V-5B` | 1 | `Wan2.2_VAE.pth` |
| `turbo_vae` | `sand-ai/MAGI-2-TurboVAED` | 6 | `config.json`、`model.safetensors` 等 |

可离线列出每个文件的来源及目标位置。复制完成后，先运行快速核对，再运行包含分片头、Qwen 处理器和音视频封装的预检。

```bash
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["MAGI2_CKPT_ROOT"])
for r in json.loads(Path("manifest.json").read_text()):
    print(r["repo"], r["revision"], r["path"], "->", root / r["folder"] / r["path"])
PY
python fetch.py --check
python opt/preflight.py --complete
```

如需验证内容，按清单中非空的 `sha256` 核对文件。`git_blob` 为 Git 对象标识。仅有 Git LFS 指针的文件无法通过大小检查。

**原始 BF16 推理**与 W8A8 读取同一套文件。默认将完整的 41 个 DiT 分片、索引和音频统计放在 `$MAGI2_CKPT_ROOT/base`。用 `python prepare_base.py --all` 下载基础权重和辅助模型。已有完整文件时可直接复用，`--aux` 单独使用只会准备辅助模型。`python prepare_quant.py --quant bf16` 不会另行下载或打包权重。

以下命令先离线核对大小，再启动只生成原片的 BF16 服务。约 954.15 GiB 是磁盘占用。推理还需要大量主机内存和 I/O 带宽，以便存放专家权重并按头传输到设备。

```bash
python prepare_base.py --all --check
MAGI2_QUANT=bf16 MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
```

服务默认启用 `MAGI2_W8A8=1` 和 `MAGI2_W8A8_DENSE=1`，启动时按 [vLLM 配方](W8A8_zh.md) 从原始 BF16 量化到主机内存，默认不写磁盘缓存。一套完整分片缓存约额外占用 **435 GiB**。可用 `MAGI2_W8A8_CACHE` 指定可写的高速磁盘目录。原始权重须保留，切换分片方式或更换源文件可能生成新的缓存。

只准备了原片权重时，用下列方式启动。八卡脚本默认启用常驻超分，客户端的 `--no-sr` 只影响单次请求。

```bash
MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
```

## 3. INT4 或 NVFP4 专家

[RedRoman G64](INT4_zh.md) 和 [NVFP4](NVFP4_zh.md) 分别使用 `MAGI2_RR_DIR` 和 `MAGI2_NVFP4_DIR`。已有成品时只需另备 Qwen 和音视频 VAE。A100 可用 `MAGI2_RR_ACT_BITS=4` 启用 G64 原生 INT4 W4A4，设为 16 可对照 W4A16。NVFP4 的原生加速依赖兼容硬件。

使用 `python prepare_quant.py --quant int4 --source download` 下载 G64。

[NVFP4 目录](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4) 已建立，暂未发布权重。现阶段先用 `python prepare_base.py --all` 准备完整 BF16 和辅助模型，再用 `python prepare_quant.py --quant nvfp4 --source quantize` 本地转换。成品发布后，只需准备 `--aux` 并执行 `python prepare_quant.py --quant nvfp4 --source download`。

`--source auto` 优先复用已有成品，其次续跑未完成的转换或下载。首次准备 NVFP4 时，默认从内置子目录下载。可用 `MAGI2_NVFP4_URL` 和 `MAGI2_NVFP4_REVISION` 指定其他来源及版本。

### 旧版 W4A8 ConvRot 的兼容说明

加载器支持 `mesmertech/MAGI-2-W4A8-ConvRot` 对应的压缩格式。另建一套 `MAGI2_CKPT_ROOT`，将压缩版 `model.safetensors.index.json` 和索引引用的全部分片放到其中的 `base/`。保留原始 `base/audio_latent_stats.safetensors`，其余四个模型目录可链接到第 2 节中准备好的目录。避免把两套索引和分片混放。

[加载器](../opt/inference/infra/checkpoint.py) 通过索引的 `.comfy_quant` 键识别格式。每个量化投影的 `.weight`、`.weight_s_rel`、`.weight_s_channel`、`.weight_codebook` 和 `.comfy_quant` 需在同一分片。元数据要求 `format=asym_w4a8_int8`、`convrot=true`、`convrot_groupsize=256`。其他 INT4 格式不能直接替换，修改 W8A8 开关也不会生成这套权重。

W4A8 ConvRot 使用独立的专家池。显存足够时，常驻超分可配合原始 BF16、默认 W8A8、RedRoman INT4 和 NVFP4 使用。使用 ConvRot 时，请用 `MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start` 调试原片。`fetch.py --check`、`opt/preflight.py --complete`、`sr/run_sr.sh check` 以及 `opt/run_fast.sh` 的正常推理流程都会检查原始清单，无法用它们验证只含 W4A8 分片的目录。

## 4. UniLatent 和两个 Wan VAE

使用 `python sr/assets.py --backend ltx` 从 [Upsampler_LTX25](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_LTX25) 下载以下四个 safetensors，从 [RedRoman/UniLatent](../sr/manifest.json) 下载八份 support profiles。已有旧目录中的 .pt 文件可以复用。

```text
UniLatent/
  adapter_fm_wan22_ema.safetensors
  adapter_fm_ltx23_ema.safetensors
  fm_backbone_ema.safetensors
  fm_known_plugins_ema.safetensors
  support_profiles/support_wan22_T{33,49,65}.npz
  support_profiles/support_wan21_T{33,49,65}.npz
  support_profiles/support_ltx23_T{33,65}.npz
```

即使下游使用 LTX-2.5，也保留 `ltx23` 文件名。两条常驻超分路径都需准备两个 VAE。

| 映射器变量 | 默认位置 | 来源 |
| --- | --- | --- |
| `WAN22_VAE` | `$MAGI2_CKPT_ROOT/vae/Wan2.2_VAE.pth` | 复用第 2 节的文件 |
| `WAN21_VAE` | `$MAGI2_ASSETS/sr/ckpt/vae/Wan2.1_VAE.pth` | 另行取得 Wan 2.1 的 VAE，如 `Wan-AI/Wan2.1-T2V-1.3B` 中的同名文件。两份清单均不含此文件 |

这两个变量指定映射器使用的文件。MAGI 基础阶段的 VAE 仍按 [magi2.json](../opt/configs/magi2.json) 读取。

## 5. LTX-2.5 与固定文本缓存

按 [sr/ltx_manifest.json](../sr/ltx_manifest.json) 获取 `Lightricks/LTX-2.5` 的对应文件。下表路径相对于 `LTX_ROOT`，默认是 `$MAGI2_ASSETS/sr/ckpt/LTX-2.5`。各变量也可直接指定单个文件。

| 变量 | 清单内路径 |
| --- | --- |
| `LTX_TRANSFORMER` | `diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` |
| `LTX_VIDEO_VAE` | `vae/ltx-2.5-video-vae-conv-bf16.safetensors` |
| `LTX_AUDIO_VAE` | `vae/ltx-2.5-audio-vae-bf16.safetensors` |
| `LTX_UPSCALER` | `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` |
| `LTX_TEXT_ENCODER` | `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors`，仅生成固定文本缓存时需要 |

TP 加载器会检查 Transformer 路径是否包含 `int8-convrot`。即使指定了 `LTX_TRANSFORMER`，也建议保留上表中的原始文件名。

**另行准备时间 ×2 放大器。** 该文件未列入 LTX 清单。可设置 `LTX_TEMPORAL_UPSCALER` 指向文件，或放到 `$LTX_ROOT/latent_upscale_models/`。[models.py](../sr/models.py) 依次查找以下两个文件，任选其一即可。

1. `ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors`
2. `ltx-2.3-temporal-upscaler-x2-1.0.safetensors`

12.5 fps 输入需要时间放大，25 fps 输入只做空间放大。常驻超分启动时始终检查时间放大器，保持 `LTX_TEMPORAL_X2=1`。

### 复用或生成固定文本缓存

默认路径在代码目录下，为 `$MAGI2_HOME/sr/context_cache/bf81da719e4f3a043d3a3a3a.safetensors`。可用 `LTX_FIXED_CONTEXT` 指定完整文件路径。有效文件可直接复用，推理时无需加载 Gemma。它只用于 LTX 超分，MAGI 仍使用 Qwen 处理用户提示词。

[fixed_sr.py](../sr/fixed_sr.py) 校验 BF16 的 `video_encoding`（`[1,1024,4096]`）和 `audio_encoding`（`[1,1024,2048]`），并检查 `prompt_sha256`、`transformer_sha256`、`text_encoder_sha256` 及 `connector=ltx25-w8a8-convrot-v1`。缺失时，备齐上表中的 Gemma 和 Transformer，选一张空闲卡执行一次对应分支的命令。

```bash
# 昇腾
bash sr/run_sr.sh prepare-fixed --npu 0

# NVIDIA
bash sr/run_sr.sh prepare-fixed --gpu 0
```

已有文件会被校验并复用。如果元数据不匹配，可将 `LTX_FIXED_CONTEXT` 改到新的可写文件路径后重新生成，随后启动服务时沿用该变量。

### 超分预检

在原始 MAGI 清单布局下执行以下命令。首条命令检查 MAGI、UniLatent、VAE、LTX 和固定文本缓存。时间放大器需要单独核对，FlashVSR 见下一节。

```bash
bash sr/run_sr.sh check
(
  source sr/ltx_env.sh
  python - <<'PY'
from pathlib import Path
from models import locate_temporal_upscaler
from fixed_sr import validate
print(validate())
p = locate_temporal_upscaler()
if not p or not Path(p).is_file():
    raise SystemExit("Missing LTX temporal x2 upscaler")
print(p)
PY
)
```

## 6. 可选的 Wan 2.1 / FlashVSR

运行 `python sr/assets.py --backend wan21` 自动从 [Upsampler_Wan21](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_Wan21) 下载配套投影器和解码头，并获取其余上游组件。默认目录 `$MAGI2_ASSETS/sr/ckpt/FlashVSR/weights/`，也可设置 `WAN21_FLASH_WEIGHTS`。

```text
weights/
  TCDecoder.ckpt
  decoder_head.safetensors
  diffusion_pytorch_model_streaming_dmd.safetensors
  posi_prompt.pth
  projector.safetensors
```

验证所有 Wan 路径的文件。

```bash
python sr/assets.py --backend wan21 --check --verify
```

缺少这套文件时仍可使用 LTX。服务启动后，通过 `GET /health` 的 `sr_backends` 确认后端是否可用。生成和超分命令见 [使用说明](USAGE_zh.md)。
