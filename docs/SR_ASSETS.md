# Wan and LTX super-resolution weights

**English** · [中文](SR_ASSETS_zh.md)

All three hardware branches use `sr/assets.py`. Run the commands below from the repository root, using the same paths you use for inference. Wan keeps its original spatial tiling implementation by default.

```bash
export MAGI2_ASSETS=/data/MAGI-2
source env.sh

# List the required files and their paths offline
python sr/assets.py --backend ltx --list

# Reuse local files and download missing assets
python sr/assets.py --backend ltx --workers 8

# Check local files. Add --verify to read each file and verify its SHA-256 digest.
python sr/assets.py --backend ltx --check --verify
```

Downloads require `huggingface_hub`. Only the asset preparation subprocess goes online. Before downloading [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5), accept the model license on Hugging Face and obtain access. Export a read-only `HF_TOKEN` in the shell running these commands, or run `hf auth login` with the same `HF_HOME`. Keep tokens out of JSON files, URLs and the repository.

## File counts

These counts assume standalone inference with 12.5 fps input and the fixed LTX conditioning bundled with the repository. They include support profiles and exclude other MAGI base model weights.

| Option | Files | Contents |
| --- | ---: | --- |
| `--backend ltx` | 20 | 12 UniLatent files, two Wan VAEs, five LTX-2.5 weight files and one fixed conditioning file. About 26.71 GiB in total. |
| `--backend wan21` | 16 | Nine UniLatent files, two Wan VAEs and five FlashVSR weight files. |
| `--backend all` | 25 | The backends share 11 files. Each shared file is installed once per destination directory. |

Use `all` for a persistent service that preloads LTX and serves both backends. Standalone Wan ×2 and ×4 use the same weights. LTX skips temporal upscaling for 25 fps input. The preparation list still includes the temporal upscaler for the default 12.5 fps input and the persistent service.

### Shared assets

| Asset | Location and source |
| --- | --- |
| Wan 2.2 VAE | `$MAGI2_CKPT_ROOT/vae/Wan2.2_VAE.pth`. Reuses [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/main/Wan2.2_VAE.pth) from the [MAGI manifest](../manifest.json). |
| Wan 2.1 VAE | `$MAGI2_ASSETS/sr/ckpt/vae/Wan2.1_VAE.pth` from [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/blob/main/Wan2.1_VAE.pth). |
| UniLatent | [Upsampler_LTX25](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_LTX25) provides `fm_backbone_ema.safetensors`, `fm_known_plugins_ema.safetensors` and `adapter_fm_wan22_ema.safetensors`. LTX also requires `adapter_fm_ltx23_ema.safetensors`. [RedRoman/UniLatent](https://huggingface.co/RedRoman/UniLatent) provides eight support profiles. Wan uses six of them. See the [conversion manifest](../sr/upsamplers.json) and [original manifest](../sr/manifest.json) for revisions and hashes. |

Set `WAN22_VAE` and `WAN21_VAE` to individual files. Set `UNI_ROOT` to the directory containing the safetensors files and `support_profiles`. The original `.pt` files under `adapters/` and `substrate/` are also supported.

### LTX-2.5

The default directory is `$MAGI2_ASSETS/sr/ckpt/LTX-2.5`. Override it with `LTX_ROOT`. See the [LTX manifest](../sr/ltx_manifest.json) and [additional assets](../sr/assets.json) for files and revisions.

| File source | Path override |
| --- | --- |
| [22B distilled INT8 ConvRot DiT](https://huggingface.co/Lightricks/LTX-2.5/blob/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors) | `LTX_TRANSFORMER`. Keep `int8-convrot` in the filename. |
| [Video VAE](https://huggingface.co/Lightricks/LTX-2.5/blob/main/vae/ltx-2.5-video-vae-conv-bf16.safetensors) | `LTX_VIDEO_VAE` |
| [Audio VAE](https://huggingface.co/Lightricks/LTX-2.5/blob/main/vae/ltx-2.5-audio-vae-bf16.safetensors) | `LTX_AUDIO_VAE` |
| [Spatial ×2](https://huggingface.co/Lightricks/LTX-2.5/blob/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors) | `LTX_UPSCALER` |
| [Temporal ×2](https://huggingface.co/Lightricks/LTX-2.5/blob/main/latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors) | `LTX_TEMPORAL_UPSCALER` |

By default, the pipeline reuses the [bundled SoL-H3 conditioning](../sr/context_cache/bf81da719e4f3a043d3a3a3a.safetensors), so you can skip the Gemma download. You can reuse an existing `latent_upscale_models/ltx-2.3-temporal-upscaler-x2-1.0.safetensors` file because its hash matches the 2.5 temporal ×2 upscaler. To rebuild the fixed conditioning, run `python sr/assets.py --backend ltx --gemma` to prepare the extra Gemma weights, then run `prepare-fixed` as described in the [weights guide](WEIGHTS.md).

### Wan 2.1 / FlashVSR

The default directory is `$MAGI2_ASSETS/sr/ckpt/FlashVSR/weights`. Set `WAN21_FLASH_WEIGHTS` to reuse an existing directory.

| File | Source |
| --- | --- |
| `diffusion_pytorch_model_streaming_dmd.safetensors` | [FlashVSR v1.1 DiT](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/blob/main/diffusion_pytorch_model_streaming_dmd.safetensors) |
| `TCDecoder.ckpt` | [FlashVSR v1.1 TCDecoder](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/blob/main/TCDecoder.ckpt) |
| `posi_prompt.pth` | [FlashVSR fixed conditioning mirror](https://huggingface.co/deAPI-ai/flashvsr-v1-1/tree/main). Its SHA-256 digest matches the [original checksum list](../sr/vendor/flash/weights.sha256). |
| `projector.safetensors` | [Wan projector, step 21000](https://huggingface.co/Huage001/Economic-MAGI-2/blob/main/Upsampler_Wan21/projector.safetensors) |
| `decoder_head.safetensors` | [Wan decoder head, step 1950](https://huggingface.co/Huage001/Economic-MAGI-2/blob/main/Upsampler_Wan21/decoder_head.safetensors) |

## Use local files or a private repository

The [conversion manifest](../sr/upsamplers.json) supplies the default download locations. Use the projector and decoder head as a matched pair. You can also reuse the original pair, `projector_21000.pt` and `decoder_head_1950.safetensors`. To override the sources, create a JSON file such as `sources.json` outside the repository.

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

- `--config` takes precedence over `MAGI2_SR_CONFIG`. You can override any source. Inference environment variables determine the destination paths. The installer checks each destination first and reuses existing files.
- Local sources accept absolute paths, `~/` and paths starting with `./` or `../` relative to the configuration file. For a directory, the installer appends the expected filename. After verification, it creates a symlink at the destination and leaves the original file in place.
- Hugging Face sources accept `ORG/REPO`, `hf://ORG/REPO@revision/dir/file`, `https://huggingface.co/ORG/REPO/resolve/revision/dir/file` or a `blob` page. A bare repository ID selects the matching filename in the repository root. The default revision is `main`. Use trusted repositories and pin a commit when possible.
- By default, the installer checks the size of existing files. It always checks SHA-256 for the two original custom weights and verifies every new download or symlink before installation. If an existing file fails verification, repair it or choose a different directory. To resume an interrupted download, rerun the command in the same directory. The Hub stages files in the adjacent `.sr-download` directory. The default concurrency is 8 workers. Override it with `--workers` or `MAGI2_DOWNLOAD_WORKERS`.
- `--check` reads only the inference directories. It lists missing files and exits with a nonzero status if any are missing. Run `python -m unittest sr.test_assets` to test source resolution, verification and installation offline.

## Convert legacy weights locally

If you have the original files, use the command below to reproduce the two directories in the public repository. The converted projector retains only the inference tensors and configuration. The decoder head records the hash of the converted projector. The script checks the dtype, shape and raw bytes of each tensor and prints a SHA-256 digest for each of the six files.

```bash
python sr/convert_sr.py --uni-root "$UNI_ROOT" --flash-root "$MAGI2_ASSETS/sr/ckpt/FlashVSR/weights" --output ./converted
```
