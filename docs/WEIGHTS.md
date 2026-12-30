# Ascend950 weights and first launch

**English** · [中文](WEIGHTS_zh.md)

## Download MAGI weights from Hugging Face

Set `MAGI2_ASSETS` from the repository root, then choose one of the two commands below. The downloader reuses files you already have.

```bash
export MAGI2_ASSETS=/data/MAGI-2
source env.sh

# If you have or plan to download a four-bit checkpoint, get only Qwen, EAR VAE, Turbo VAE, and Wan 2.2 VAE.
python prepare_base.py --aux

# Run BF16 directly, use dynamic INT8, collect calibration data, or convert to four bits locally.
python prepare_base.py --all
```

| Option | Files | Estimated size |
| --- | --- | ---: |
| `--aux` | The 32 auxiliary files in the [original manifest](../manifest.json). The four-bit checkpoint directory must include `audio_latent_stats.safetensors`. | 55.34 GiB |
| `--all` | The auxiliary files above plus 47 original BF16 files (about 898.81 GiB, including 41 DiT shards). | 954.15 GiB |

- Downloads require `huggingface_hub`. If authentication is required, set `HF_TOKEN` to a read-only token or use the login saved under the appropriate `HF_HOME`. Only the download command enables network access. Inference stays offline.
- The default destination is `$MAGI2_ASSETS/ckpt`. To change it, set `MAGI2_CKPT_ROOT` before sourcing `env.sh`. The downloader also honors `MAGI2_BF16_DIR` and `WAN22_VAE`. If a local check expects the default layout, create a symlink at the standard path pointing to the existing directory or file.
- Run `python prepare_base.py --aux --list` offline to see revisions and destination paths. Switch to `--check` to check file sizes offline. Add `--verify` to read each existing file and verify its LFS SHA-256 digest or Git blob ID.
- The downloader verifies new files before moving them into place. If an existing file fails validation, it reports the error and leaves the file intact. After an interruption, rerun the command in the same directory to reuse the Hub’s staged data. The default limit is 8 concurrent downloads. Adjust it with `--workers` or `MAGI2_DOWNLOAD_WORKERS`.
- [prepare_quant.py](../prepare_quant.py) manages four-bit weights separately. By default, it downloads the [MXFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/MXFP4) checkpoint from [Huage001/Economic-MAGI-2](https://huggingface.co/Huage001/Economic-MAGI-2). For super-resolution (SR), run `python sr/assets.py --backend ltx` or choose `wan21` or `all` as the backend. See [Wan and LTX super-resolution weights](SR_ASSETS.md).

## 1. Directories

Obtain each model’s files under its license. `MAGI2_ASSETS` defaults to the repository root, but you can keep weights on a separate disk. Set all paths **before** running `source env.sh`. You can symlink files and directories and override each setting below independently.

```bash
export MAGI2_ASSETS=/path/to/assets
export MAGI2_CKPT_ROOT="$MAGI2_ASSETS/ckpt"
export MAGI2_BF16_DIR="$MAGI2_CKPT_ROOT/base"
export MAGI2_MXFP4_DIR="$MAGI2_CKPT_ROOT/mxfp4"
export MAGI2_MXFP4_CALIB="$MAGI2_CKPT_ROOT/calib_amax.safetensors"
export MAGI2_SR_CKPT_ROOT="$MAGI2_ASSETS/sr/ckpt"
source env.sh
```

To use a separate directory for SR dependencies, set `MAGI2_SR_DEPS`. It defaults to `$MAGI2_ASSETS/sr/deps` and should directly contain importable packages such as `av`, `colour`, and `scipy`. Preserve the repository’s `sr/vendor/` directory structure. The launch scripts set the import paths.

## 2. Base model

The [original manifest](../manifest.json) lists repositories, revisions, filenames, byte counts, and available hashes. At startup, the service checks the sizes of required files, validates the MXFP4 index, layer count, and shard ranges, and confirms that the shards exist. To verify file contents, compare SHA-256 digests against a trusted source. `--check` does not download any files.

| Directory | Model and purpose |
| --- | --- |
| `base/` | The original [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) BF16 index, 41 shards, configuration, and `audio_latent_stats.safetensors`. Required for BF16 inference, INT8 quantization at startup, and the first conversion to MXFP4. |
| `text_encoder/` | [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) weights, tokenizer, templates, and preprocessors. |
| `ear_vae/` | `pretrained_weight/ear_vae_44k.pyt` from [EAR VAE](https://huggingface.co/earlab/EAR_VAE). |
| `turbo_vae/` | Configuration and model files for [MAGI-2-TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED). |
| `vae/` | `Wan2.2_VAE.pth` from [Wan 2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B). Required for resident SR or when using the Wan decoder. |

**Original BF16 inference** reads the same files as W8A8. By default, all 41 DiT shards, the index, and the audio statistics belong in `$MAGI2_CKPT_ROOT/base`. Run `python prepare_base.py --all` to download the base and auxiliary models. You can reuse a complete local copy. The `--aux` option alone fetches only the auxiliary models. The command `python prepare_quant.py --quant bf16` skips downloading and packing weights.

The commands below check file sizes offline and start a BF16 service for base video only. The 954.15 GiB estimate covers disk space. Inference also requires substantial host RAM and I/O bandwidth to store and stream nonresident experts one head at a time.

```bash
python prepare_base.py --all --check
MAGI2_QUANT=bf16 MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
```

For **INT8**, set `MAGI2_QUANT=int8` or use `w8a8`. At startup, the service partitions the BF16 experts across the active NPUs and quantizes them. Each rank handles only its local heads. No external INT8 checkpoint or calibration data is required. The original model and auxiliary files take about 954 GiB. The host needs about 435 GiB of memory for the INT8 experts plus additional workspace. By default, the service prepares the weights in memory. To reuse them on subsequent launches, set `MAGI2_W8A8_CACHE=/path/to/cache`. Each complete cache takes about 435 GiB of extra disk space. Changes to input file attributes or device partitioning create new cache entries.

```bash
bash run.sh --quant int8 --check
MAGI2_QUANT=int8 MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
```

## 3. Three ways to obtain MXFP4 weights

A complete checkpoint must contain `mxfp4_manifest.json`, `model.safetensors.index.json`, `dense-*.safetensors`, `experts-*.safetensors`, and the audio statistics directly under `MAGI2_MXFP4_DIR`. The manifest format is `magi2-mxfp4-h32-g32-v1`. If the checkpoint includes audio statistics, you can omit the BF16 directory entirely. Otherwise, place `audio_latent_stats.safetensors` in `MAGI2_BF16_DIR`.

| `MAGI2_MXFP4_SOURCE` | Behavior |
| --- | --- |
| `auto` (default) | Reuse a complete checkpoint or resume an unfinished conversion. For a fresh setup, download MXFP4 directly. |
| `local` | Validate and load only a local checkpoint. |
| `download` | If the checkpoint is missing, download it from the configured Hugging Face repository. |
| `quantize` | If the checkpoint is missing, follow the [quantization guide](../opt/quant/README.md) to prepare calibration data, then convert BF16 to MXFP4. |

```bash
# Use an existing checkpoint.
bash run.sh --quant mxfp4 --check
MAGI2_MXFP4_SOURCE=local bash opt/serve_magi2.sh start

# Or start the service with a first-time BF16 conversion in a new directory.
MAGI2_MXFP4_SOURCE=quantize MAGI2_MXFP4_SMOOTH=head025 \
  MAGI2_MXFP4_DIR="$MAGI2_CKPT_ROOT/mxfp4-head025" bash opt/serve_magi2.sh start
```

The default source is `hf://Huage001/Economic-MAGI-2/MXFP4`. Set `MAGI2_MXFP4_URL` to point to another model directory. `MAGI2_MXFP4_REVISION` defaults to `main` and can pin a specific commit. `MAGI2_DOWNLOAD_WORKERS` defaults to 16. Only the downloader enables network access. It uses the Hub’s built-in download resumption, writes to a staging directory alongside the destination, and verifies the manifest before moving the files into place. The inference process stays offline.

```bash
# Use the default MXFP4 path and adjust download concurrency as needed.
MAGI2_MXFP4_SOURCE=download MAGI2_DOWNLOAD_WORKERS=16 bash opt/serve_magi2.sh start
```

All modes reuse a complete checkpoint first. Use a new empty directory when changing the quantization recipe or revision. You can resume an interrupted conversion with the same recipe, source files, and calibration file. If a manifest exists but some shards are missing, validation reports the missing files and leaves the existing files intact. To convert without calibration, explicitly set `MAGI2_MXFP4_SMOOTH=none`. The resulting unsmoothed weights differ from the original 950 checkpoint. See the [validation results](VALIDATION.md).

## 4. UniLatent and the two Wan VAEs

Run `python sr/assets.py --backend ltx` to download the four safetensors files below from [Upsampler_LTX25](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_LTX25) and eight support profiles from [RedRoman/UniLatent](../sr/manifest.json). You can reuse existing .pt files from an older installation.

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

Keep the `ltx23` filenames even when the downstream model is LTX-2.5. Prepare both VAEs for either resident SR backend.

| Mapper variable | Default location | Source |
| --- | --- | --- |
| `WAN22_VAE` | `$MAGI2_CKPT_ROOT/vae/Wan2.2_VAE.pth` | Reuse the file from section 2. |
| `WAN21_VAE` | `$MAGI2_SR_CKPT_ROOT/vae/Wan2.1_VAE.pth` | Obtain the Wan 2.1 VAE separately, for example by downloading the file of the same name from `Wan-AI/Wan2.1-T2V-1.3B`. Neither manifest includes this file. |

These two variables select the files the mapper uses. The MAGI base stage still loads its VAE according to [magi2.json](../opt/configs/magi2.json).

## 5. LTX-2.5 and the fixed prompt cache

Get the files from `Lightricks/LTX-2.5` listed in [sr/ltx_manifest.json](../sr/ltx_manifest.json). Paths in the table are relative to `LTX_ROOT`, which defaults to `$MAGI2_SR_CKPT_ROOT/LTX-2.5`. You can also set each variable to the path of an individual file.

| Variable | Path in the manifest |
| --- | --- |
| `LTX_TRANSFORMER` | `diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` |
| `LTX_VIDEO_VAE` | `vae/ltx-2.5-video-vae-conv-bf16.safetensors` |
| `LTX_AUDIO_VAE` | `vae/ltx-2.5-audio-vae-bf16.safetensors` |
| `LTX_UPSCALER` | `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` |
| `LTX_TEXT_ENCODER` | `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors`, required only to generate the fixed prompt cache |

The tensor-parallel (TP) loader checks that the transformer path contains `int8-convrot`. Keep the original filename shown above even if you set `LTX_TRANSFORMER`.

**Get the 2× temporal upscaler separately.** The LTX manifest omits this file. Point `LTX_TEMPORAL_UPSCALER` to the file or place it in `$LTX_ROOT/latent_upscale_models/`. [models.py](../sr/models.py) looks for the following files in order. You only need one.

1. `ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors`
2. `ltx-2.3-temporal-upscaler-x2-1.0.safetensors`

Input at 12.5 fps requires temporal upscaling. Input at 25 fps requires only spatial upscaling. Resident SR always checks for the temporal upscaler at startup, so keep `LTX_TEMPORAL_X2=1`.

### Reuse or generate the fixed prompt cache

The default cache file is `$MAGI2_HOME/sr/context_cache/bf81da719e4f3a043d3a3a3a.safetensors` under the repository root. Set `LTX_FIXED_CONTEXT` to override the full file path. A valid cache lets you run inference without loading Gemma. Only LTX SR uses this cache. MAGI still uses Qwen to process user prompts.

[fixed_sr.py](../sr/fixed_sr.py) validates the BF16 tensors `video_encoding` (`[1,1024,4096]`) and `audio_encoding` (`[1,1024,2048]`). It also checks `prompt_sha256`, `transformer_sha256`, `text_encoder_sha256`, and `connector=ltx25-w8a8-convrot-v1`. To regenerate the cache, get the Gemma and transformer files listed above and run `bash sr/run_sr.sh prepare-fixed --npu 0` on an idle NPU. You can skip Gemma if you already have a valid cache.

```bash
# Check the base model and SR files for the quantization mode you will use at startup.
MAGI2_QUANT=mxfp4 bash sr/run_sr.sh check
```

## 6. Optional Wan 2.1 FlashVSR

Run `python sr/assets.py --backend wan21` to download the matching projector and decoder head from [Upsampler_Wan21](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_Wan21) and fetch the remaining components from their upstream sources. The default directory is `$MAGI2_ASSETS/sr/ckpt/FlashVSR/weights/`. Set `WAN21_FLASH_WEIGHTS` to override it.

| File | Source and purpose |
| --- | --- |
| [diffusion_pytorch_model_streaming_dmd.safetensors](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/blob/main/diffusion_pytorch_model_streaming_dmd.safetensors) | Official FlashVSR-v1.1 single-step DiT with 30 layers |
| [TCDecoder.ckpt](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/blob/main/TCDecoder.ckpt) | Official Tiny conditional decoder. The pipeline reuses the first-layer convolution for the high-resolution latent and all subsequent decoding layers. |
| [posi_prompt.pth](https://github.com/OpenImagingLab/FlashVSR/blob/main/examples/WanVSR/prompt_tensor/posi_prompt.pth) | Official precomputed text conditioning used to initialize the cross-attention KV cache |
| `projector.safetensors` | Matching Wan latent projector that produces the DiT conditioning and 256-channel features for decoding |
| `decoder_head.safetensors` | Matching decoder conditioning network from step 1,950 of the second training stage, with 2,084,480 parameters |

The [official Tiny example](https://github.com/OpenImagingLab/FlashVSR/blob/main/examples/WanVSR/infer_flashvsr_v1.1_tiny.py) uses `LQ_proj_in.ckpt` to accept RGB video. This pipeline uses UniLatent to map MAGI’s Wan 2.2 latents into Wan 2.1 latent space and feeds them directly to the projector above. The last two files in the table must be a matched pair. Both download automatically. At load time, the loader checks the projector and TCDecoder hashes against those recorded in the decoder head.

During [tiled inference](../sr/flash_grid.py), the [decoder head](../sr/vendor/flash/wan_sr/adapter.py) concatenates the 256-channel features with the original 16-channel Wan latent and produces a 512-channel conditioning tensor. The first TCDecoder layer retains its 16 input channels for the high-resolution latent and its bias. Before the first ReLU, it adds the new conditioning tensor in place of the contribution previously computed from 768 RGB conditioning channels. This requires neither reading the base video nor matching colors against an RGB reference. For 4× upscaling, the pipeline runs two successive 2× passes in latent space and decodes only once at the end.

Run the following command to verify the default directory.

```bash
python sr/assets.py --backend wan21 --check --verify
```

In resident mode, Wan and LTX share a service and require the files in sections 4 and 5. The `sr_backends` field in the response to `GET /health` should include `wan21`. For standalone post-processing, prepare only the Wan weights listed in the [SR manifest](SR_ASSETS.md). If you have only the base model, set `MAGI2_RESIDENT_SR=0`.
