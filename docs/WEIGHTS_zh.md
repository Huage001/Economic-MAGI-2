# Ascend950 权重与首次启动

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
- 四位权重由 [prepare_quant.py](../prepare_quant.py) 独立管理，默认从 [Huage001/Economic-MAGI-2](https://huggingface.co/Huage001/Economic-MAGI-2) 下载对应的 [MXFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/MXFP4)。超分另用 `python sr/assets.py --backend ltx`、`wan21` 或 `all`，详见 [Wan 和 LTX 超分权重](SR_ASSETS_zh.md)。

## 1. 目录

先按各模型的许可取得文件。`MAGI2_ASSETS` 默认是仓库目录，可把权重放在独立磁盘。请在 `source env.sh` **前**设置所有路径，目录和文件可用软链接。下面各项都能单独覆盖。

```bash
export MAGI2_ASSETS=/path/to/assets
export MAGI2_CKPT_ROOT="$MAGI2_ASSETS/ckpt"
export MAGI2_BF16_DIR="$MAGI2_CKPT_ROOT/base"
export MAGI2_MXFP4_DIR="$MAGI2_CKPT_ROOT/mxfp4"
export MAGI2_MXFP4_CALIB="$MAGI2_CKPT_ROOT/calib_amax.safetensors"
export MAGI2_SR_CKPT_ROOT="$MAGI2_ASSETS/sr/ckpt"
source env.sh
```

如需独立的超分依赖目录，设置 `MAGI2_SR_DEPS`，默认为 `$MAGI2_ASSETS/sr/deps`，应直接包含可导入的包，例如 `av`、`colour` 和 `scipy`。保留仓库内 `sr/vendor/` 目录结构。运行脚本会设置导入路径。

## 2. 基础模型

[原始清单](../manifest.json) 含仓库、版本、文件名、字节数和可用的哈希。启动检查核对必要文件的大小，以及 MXFP4 索引、层数、分片范围和是否存在。需要内容校验时再按可信来源核对 SHA-256。`--check` 不下载文件。

| 目录 | 模型与用途 |
| --- | --- |
| `base/` | [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) 原始 BF16 的索引、41 个分片、配置和 `audio_latent_stats.safetensors`。直接运行 BF16、启动时量化为 INT8 或首次转换 MXFP4 时需要。 |
| `text_encoder/` | [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) 权重、分词器、模板和预处理器。 |
| `ear_vae/` | [EAR VAE](https://huggingface.co/earlab/EAR_VAE) 的 `pretrained_weight/ear_vae_44k.pyt`。 |
| `turbo_vae/` | [MAGI-2-TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) 的配置和模型。 |
| `vae/` | [Wan 2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) 的 `Wan2.2_VAE.pth`，常驻超分和选择 Wan 解码器时需要。 |

**原始 BF16 推理**与 W8A8 读取同一套文件。默认将完整的 41 个 DiT 分片、索引和音频统计放在 `$MAGI2_CKPT_ROOT/base`。用 `python prepare_base.py --all` 下载基础权重和辅助模型。已有完整文件时可直接复用，`--aux` 单独使用只会准备辅助模型。`python prepare_quant.py --quant bf16` 不会另行下载或打包权重。

以下命令先离线核对大小，再启动只生成原片的 BF16 服务。约 954.15 GiB 是磁盘占用。推理还需要大量主机内存和 I/O 带宽，以便存放专家权重并按头传输到设备。

```bash
python prepare_base.py --all --check
MAGI2_QUANT=bf16 MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
```

**INT8** 使用 `MAGI2_QUANT=int8` 或 `w8a8`。启动时按当前卡数切分 BF16 专家并量化，每个 rank 只处理本地头。无需准备外部 INT8 权重或校准数据。原始模型和辅助文件约 954 GiB，主机需能容纳约 435 GiB 的 INT8 专家以及额外工作区。默认在内存中准备。若希望后续启动复用，可指定 `MAGI2_W8A8_CACHE=/path/to/cache`，单套缓存额外占用约 435 GiB，输入文件属性或分卡变化会产生新缓存条目。

```bash
bash run.sh --quant int8 --check
MAGI2_QUANT=int8 MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
```

## 3. MXFP4 的三种来源

成品模型应在 `MAGI2_MXFP4_DIR` 根目录直接包含 `mxfp4_manifest.json`、`model.safetensors.index.json`、`dense-*.safetensors`、`experts-*.safetensors` 及音频统计。清单格式为 `magi2-mxfp4-h32-g32-v1`。成品内有音频统计时可以完全省略 BF16 目录。若缺少统计，另在 `MAGI2_BF16_DIR` 放入 `audio_latent_stats.safetensors`。

| `MAGI2_MXFP4_SOURCE` | 行为 |
| --- | --- |
| `auto`（默认） | 优先复用成品或续跑未完成的转换。新任务直接下载 MXFP4。 |
| `local` | 只校验和加载本地成品。 |
| `download` | 在成品缺失时，从配置的 Hugging Face 仓库下载。 |
| `quantize` | 在成品缺失时，按 [量化脚本说明](../opt/quant/README.md) 先准备校准数据，再将 BF16 转换成 MXFP4。 |

```bash
# 已有成品
bash run.sh --quant mxfp4 --check
MAGI2_MXFP4_SOURCE=local bash opt/serve_magi2.sh start

# 或者在新目录从 BF16 首次转换并启动
MAGI2_MXFP4_SOURCE=quantize MAGI2_MXFP4_SMOOTH=head025 \
  MAGI2_MXFP4_DIR="$MAGI2_CKPT_ROOT/mxfp4-head025" bash opt/serve_magi2.sh start
```

默认使用 `hf://Huage001/Economic-MAGI-2/MXFP4`，可用 `MAGI2_MXFP4_URL` 指向其他模型目录。`MAGI2_MXFP4_REVISION` 默认 `main`，可指定提交版本，`MAGI2_DOWNLOAD_WORKERS` 默认 16。下载进程单独启用网络，使用 Hub 自带断点续传，先写入目标旁的暂存目录，校验清单后再发布。推理进程保持离线。

```bash
# 使用内置 MXFP4 路径，可调整下载并发数
MAGI2_MXFP4_SOURCE=download MAGI2_DOWNLOAD_WORKERS=16 bash opt/serve_magi2.sh start
```

已有成品在所有模式下优先复用。换配方或版本时指定新的空目录。同一配方、源文件和校准文件可续跑未完成的转换。遇到已有清单但分片残缺时，检查会指出缺失文件，避免静默覆盖。若仅希望免校准转换，显式设置 `MAGI2_MXFP4_SMOOTH=none`。未经平滑的权重与 950 原有成品不同，详见[核验记录](VALIDATION_zh.md)。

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
| `WAN21_VAE` | `$MAGI2_SR_CKPT_ROOT/vae/Wan2.1_VAE.pth` | 另行取得 Wan 2.1 的 VAE，如 `Wan-AI/Wan2.1-T2V-1.3B` 中的同名文件。两份清单均不含此文件 |

这两个变量指定映射器使用的文件。MAGI 基础阶段的 VAE 仍按 [magi2.json](../opt/configs/magi2.json) 读取。

## 5. LTX-2.5 与固定文本缓存

按 [sr/ltx_manifest.json](../sr/ltx_manifest.json) 获取 `Lightricks/LTX-2.5` 的对应文件。下表路径相对于 `LTX_ROOT`，默认是 `$MAGI2_SR_CKPT_ROOT/LTX-2.5`。各变量也可直接指定单个文件。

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

[fixed_sr.py](../sr/fixed_sr.py) 校验 BF16 的 `video_encoding`（`[1,1024,4096]`）和 `audio_encoding`（`[1,1024,2048]`），并检查 `prompt_sha256`、`transformer_sha256`、`text_encoder_sha256` 及 `connector=ltx25-w8a8-convrot-v1`。如需重新生成文本缓存，准备上述 Gemma 和 Transformer，在一张空闲 NPU 上执行 `bash sr/run_sr.sh prepare-fixed --npu 0`。已有有效缓存时可跳过 Gemma。

```bash
# 按启动的量化模式核对基础和超分文件
MAGI2_QUANT=mxfp4 bash sr/run_sr.sh check
```

## 6. 可选的 Wan 2.1 FlashVSR

运行 `python sr/assets.py --backend wan21` 自动从 [Upsampler_Wan21](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_Wan21) 下载配套投影器和解码头，并获取其余上游组件。默认目录 `$MAGI2_ASSETS/sr/ckpt/FlashVSR/weights/`，也可设置 `WAN21_FLASH_WEIGHTS`。

| 文件 | 来源和作用 |
| --- | --- |
| [diffusion_pytorch_model_streaming_dmd.safetensors](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/blob/main/diffusion_pytorch_model_streaming_dmd.safetensors) | 官方 FlashVSR-v1.1 的 30 层单步 DiT |
| [TCDecoder.ckpt](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/blob/main/TCDecoder.ckpt) | 官方 Tiny 条件解码器，沿用高分辨率 latent 对应的首层卷积及后续解码层 |
| [posi_prompt.pth](https://github.com/OpenImagingLab/FlashVSR/blob/main/examples/WanVSR/prompt_tensor/posi_prompt.pth) | 官方预计算文本条件，初始化交叉注意力 KV 缓存 |
| `projector.safetensors` | 配套的 Wan latent 投影器，生成 DiT 条件和解码用的 256 通道特征 |
| `decoder_head.safetensors` | 配套的解码条件网络，第二阶段第 1,950 步，2,084,480 个参数 |

[官方 Tiny 示例](https://github.com/OpenImagingLab/FlashVSR/blob/main/examples/WanVSR/infer_flashvsr_v1.1_tiny.py) 用 `LQ_proj_in.ckpt` 接收 RGB 视频。本链路用 UniLatent 把 MAGI 的 Wan 2.2 latent 映射到 Wan 2.1，直接交给上述投影器。最后两个文件必须配套，已纳入自动下载。加载时会检查解码头记录的投影器及 TCDecoder 哈希。

在[分块推理](../sr/flash_grid.py)中，[解码头](../sr/vendor/flash/wan_sr/adapter.py)拼接 256 通道特征和原始 16 通道 Wan latent，输出 512 通道条件。TCDecoder 首层保留处理高分辨率 latent 的 16 个输入通道及偏置，用这份条件替代原本由 768 个 RGB 条件通道计算的贡献，在第一次 ReLU 前相加。这里无需读取原片或按 RGB 参考校色。×4 在 latent 空间串联两次 ×2，最后只解码一次。

默认目录可按下面的命令校验。

```bash
python sr/assets.py --backend wan21 --check --verify
```

常驻模式下 Wan 与 LTX 共用服务，需要以上第 4、5 节文件。`GET /health` 的 `sr_backends` 应含 `wan21`。独立后处理时按[超分清单](SR_ASSETS_zh.md)单独准备 Wan 权重即可。只有基础模型时，设置 `MAGI2_RESIDENT_SR=0`。
