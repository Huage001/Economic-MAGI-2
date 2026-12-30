# Wan 和 LTX 超分权重

[English](SR_ASSETS.md) · **中文**

三个硬件分支共用 `sr/assets.py`。在仓库根目录执行，先配置推理环境使用的路径。默认保留原有 Wan 空间分块实现。

```bash
export MAGI2_ASSETS=/data/MAGI-2
source env.sh

# 列出本阶段会读取的文件和路径，不联网
python sr/assets.py --backend ltx --list

# 复用本地文件，按需下载缺件
python sr/assets.py --backend ltx --workers 8

# 只做本地校验。加 --verify 会读取所有文件并检查 SHA-256
python sr/assets.py --backend ltx --check --verify
```

下载依赖 `huggingface_hub`。仅准备命令的子进程启用联网。访问 [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) 前需先在 Hugging Face 接受模型许可并取得权限。在运行命令的环境导入只读 `HF_TOKEN`，或在同一个 `HF_HOME` 下通过 `hf auth login` 登录。不要把令牌写入 JSON、链接或仓库。

## 文件数量

按独立推理、12.5 fps 输入和已随仓库提供的 LTX 固定条件统计。数量包含支持配置，不含 MAGI 基础模型的其他权重。

| 参数 | 文件总数 | 组成 |
| --- | ---: | --- |
| `--backend ltx` | 20 | UniLatent 12 份、两份 Wan VAE、LTX-2.5 五份权重、固定条件一份，合计约 26.71 GiB。 |
| `--backend wan21` | 16 | UniLatent 9 份、两份 Wan VAE、FlashVSR 五份权重。 |
| `--backend all` | 25 | 两条路径共享 11 份，公共文件在同一目录只准备一次。 |

常驻服务如果预载 LTX 并需要两种超分，选择 `all`。独立 Wan ×2 和 ×4 使用同一套权重。原片为 25 fps 时 LTX 跳过时间放大，预备清单仍包含时间放大器，以支持默认的 12.5 fps 和常驻流程。

### 两条路径共用

| 内容 | 位置及来源 |
| --- | --- |
| Wan 2.2 VAE | `$MAGI2_CKPT_ROOT/vae/Wan2.2_VAE.pth`。复用 [MAGI 清单](../manifest.json) 的 [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/main/Wan2.2_VAE.pth)。 |
| Wan 2.1 VAE | `$MAGI2_ASSETS/sr/ckpt/vae/Wan2.1_VAE.pth`。来自 [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/blob/main/Wan2.1_VAE.pth)。 |
| UniLatent | [Upsampler_LTX25](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_LTX25) 提供 `fm_backbone_ema.safetensors`、`fm_known_plugins_ema.safetensors` 和 `adapter_fm_wan22_ema.safetensors`。LTX 另需 `adapter_fm_ltx23_ema.safetensors`。来自 [RedRoman/UniLatent](https://huggingface.co/RedRoman/UniLatent) 的支持配置共 8 份，Wan 使用其中 6 份。具体版本及哈希见[转换清单](../sr/upsamplers.json)和[原始清单](../sr/manifest.json)。 |

`WAN22_VAE`、`WAN21_VAE` 指向单个文件，`UNI_ROOT` 指向存放 safetensors 和 `support_profiles` 的目录。兼容原有 `adapters/` 与 `substrate/` 下的 .pt 文件。

### LTX-2.5

默认目录为 `$MAGI2_ASSETS/sr/ckpt/LTX-2.5`，可用 `LTX_ROOT` 覆盖。文件和版本见 [LTX 清单](../sr/ltx_manifest.json) 和 [补充清单](../sr/assets.json)。

| 文件来源 | 自定义路径 |
| --- | --- |
| [22B distilled INT8 ConvRot DiT](https://huggingface.co/Lightricks/LTX-2.5/blob/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors) | `LTX_TRANSFORMER`，文件名保留 `int8-convrot` |
| [视频 VAE](https://huggingface.co/Lightricks/LTX-2.5/blob/main/vae/ltx-2.5-video-vae-conv-bf16.safetensors) | `LTX_VIDEO_VAE` |
| [音频 VAE](https://huggingface.co/Lightricks/LTX-2.5/blob/main/vae/ltx-2.5-audio-vae-bf16.safetensors) | `LTX_AUDIO_VAE` |
| [空间 ×2](https://huggingface.co/Lightricks/LTX-2.5/blob/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors) | `LTX_UPSCALER` |
| [时间 ×2](https://huggingface.co/Lightricks/LTX-2.5/blob/main/latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors) | `LTX_TEMPORAL_UPSCALER` |

默认复用 [仓库内的 SoL-H3 固定条件](../sr/context_cache/bf81da719e4f3a043d3a3a3a.safetensors)，无需下载 Gemma。已有 `latent_upscale_models/ltx-2.3-temporal-upscaler-x2-1.0.safetensors` 也可直接复用，它和 2.5 的时间 ×2 文件哈希相同。仅在需要重建固定条件时运行 `python sr/assets.py --backend ltx --gemma` 准备额外的 Gemma 权重，再按[权重说明](WEIGHTS_zh.md)执行 `prepare-fixed`。

### Wan 2.1 / FlashVSR

默认目录为 `$MAGI2_ASSETS/sr/ckpt/FlashVSR/weights`，可用 `WAN21_FLASH_WEIGHTS` 指向现有目录。

| 文件 | 来源 |
| --- | --- |
| `diffusion_pytorch_model_streaming_dmd.safetensors` | [FlashVSR v1.1 DiT](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/blob/main/diffusion_pytorch_model_streaming_dmd.safetensors) |
| `TCDecoder.ckpt` | [FlashVSR v1.1 TCDecoder](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/blob/main/TCDecoder.ckpt) |
| `posi_prompt.pth` | [FlashVSR 固定条件镜像](https://huggingface.co/deAPI-ai/flashvsr-v1-1/tree/main)，SHA-256 与[原校验清单](../sr/vendor/flash/weights.sha256)一致。 |
| `projector.safetensors` | [Wan 投影器，第 21000 步](https://huggingface.co/Huage001/Economic-MAGI-2/blob/main/Upsampler_Wan21/projector.safetensors) |
| `decoder_head.safetensors` | [Wan 解码头，第 1950 步](https://huggingface.co/Huage001/Economic-MAGI-2/blob/main/Upsampler_Wan21/decoder_head.safetensors) |

## 接入本地文件或私有仓库

默认下载来自[转换清单](../sr/upsamplers.json)，不需要额外配置。两个文件必须配套使用，原版 `projector_21000.pt` 和 `decoder_head_1950.safetensors` 也支持成对复用。若需要覆盖文件来源，可在仓库外创建 `sources.json`。

```json
{
  "projector.safetensors": "/data/trained/projector.safetensors",
  "decoder_head.safetensors": "hf://Huage001/Economic-MAGI-2/Upsampler_Wan21/decoder_head.safetensors"
}
```

```bash
export MAGI2_SR_CONFIG=/data/sr-sources.json
python sr/assets.py --backend wan21 --config "$MAGI2_SR_CONFIG"
python sr/assets.py --backend all --check --verify
```

- `--config` 优先于 `MAGI2_SR_CONFIG`。可覆盖任意文件的来源，目标目录由推理环境变量决定。写入前先检查目标，已有文件优先。
- 本地支持绝对路径、`~/`、相对配置文件的 `./` 和 `../`。目录自动补同名文件。校验成功后在目标创建软链接，保留原始文件。
- Hugging Face 支持 `ORG/REPO`、`hf://ORG/REPO@revision/dir/file`、`https://huggingface.co/ORG/REPO/resolve/revision/dir/file` 或 `blob` 页面。裸仓库使用根目录同名文件。未指定版本时使用 `main`。提供可信仓库并优先使用固定提交。
- 已有文件默认检查文件大小。两份旧格式自训文件始终核对 SHA-256。新下载和新链接都在发布前校验 SHA-256。已有文件不符合要求时需另选目录或修复文件。中断后可在原目录重跑，Hub 使用相邻的 `.sr-download` 目录暂存。默认并发为 8，可设置 `--workers` 或 `MAGI2_DOWNLOAD_WORKERS`。
- `--check` 只读取实际推理目录。如果尚有缺件，命令列出缺失文件并返回非零退出码。可用 `python -m unittest sr.test_assets` 离线检查解析、校验和安装逻辑。

## 转换本地旧权重

已有原始文件时，可用下列命令生成与公开仓库相同的两个目录。投影器只保留推理张量和配置，解码头绑定转换后的投影器哈希。脚本会逐张量检查类型、形状和原始字节，并打印六个文件各自的 SHA-256。

```bash
python sr/convert_sr.py --uni-root "$UNI_ROOT" --flash-root "$MAGI2_ASSETS/sr/ckpt/FlashVSR/weights" --output ./converted
```
