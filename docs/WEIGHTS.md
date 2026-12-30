# Weights, fixed prompt cache, and offline dependencies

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
- [prepare_quant.py](../prepare_quant.py) manages four-bit weights separately. By default, it downloads the [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64) checkpoint from [Huage001/Economic-MAGI-2](https://huggingface.co/Huage001/Economic-MAGI-2). For super-resolution (SR), run `python sr/assets.py --backend ltx` or choose `wan21` or `all` as the backend. See [Wan and LTX super-resolution weights](SR_ASSETS.md).

MAGI loads models from local files. Obtain the specified revision of each model under its license, then copy or symlink the files into the inference environment. **`fetch.py --check` checks only the paths and byte counts in the original weights manifest. It does not download or restore missing files or verify content hashes.** `env.sh` enables Hugging Face offline mode.

| Use case | What to prepare |
| --- | --- |
| RedRoman INT4 G64 | [Prepare the INT4 directory and check the shards](INT4.md). Only the auxiliary models from section 2 are required. For optional SR, see sections 4–6. |
| MAGI base video only | Follow sections 1 and 2. To switch to INT4 or NVFP4, see section 3. Set `MAGI2_RESIDENT_SR=0` when starting the service. |
| Resident LTX SR | Follow sections 1, 2, 4, and 5. Choose the default W8A8 DiT, the original BF16 weights, or the INT4 weights described above. |
| Resident Wan 2.1 / FlashVSR | Add the 5 files from section 6 to the resident LTX setup. Both backends share UniLatent, and the service loads LTX first at startup. Use [standalone Wan post-processing](../sr/COLD.md) to skip the LTX dependencies. |

## 1. Set paths and install dependencies

Open Bash in the repository root. This example stores the weights in the repository and assumes the dependencies are already installed in `.venv`. If you keep the weights on a separate disk, change the first line to the absolute path of the parent directory containing both `ckpt/` and `sr/ckpt/`. Set all path overrides before running `source env.sh`.

```bash
export MAGI2_ASSETS="$PWD"
export MAGI2_VENV="$PWD/.venv"
export MAGI2_SR_DEPS="$PWD/sr/deps"
export LTX_DEPS="$MAGI2_SR_DEPS"
source env.sh
```

- The script sets `MAGI2_HOME` to the repository root. `MAGI2_CKPT_ROOT` defaults to `$MAGI2_ASSETS/ckpt`. You can point it to any directory containing `base/`. The `tmp/`, `logs/`, and `output/` directories under the repository root must be writable.
- Follow the [installation instructions](../README.md#1-install) ([Chinese](../README_ZH.md#1-配置环境)) for this branch to install versions of PyTorch, torchvision, and torchaudio that match your hardware. Ascend also requires compatible versions of `torch_npu` and CANN. Use `MAGI2_CANN` to specify the toolkit root. On NVIDIA, use the CUDA build of PyTorch. Make sure `ffmpeg` and `ffprobe` are on your `PATH`.
- `MAGI2_VENV/bin/python` must be able to import the Python packages this branch requires. The Qwen loader requires `transformers==5.17.0`. Check your dependencies against [requirements-venv.txt](../requirements-venv.txt) and install the hardware runtime separately.
- Install the SR dependencies in the same virtual environment or put packages built for your Python version and platform in the directories specified by `MAGI2_SR_DEPS` and `LTX_DEPS`. Packages such as `av`, `colour`, and `scipy` must be directly importable from those directories. Preserve the source layout under `sr/vendor/uni/`, `sr/vendor/ltx/`, and `sr/vendor/flash/`. The launch scripts set the import paths. Run `source sr/ltx_env.sh` only when debugging LTX separately.

## 2. Original MAGI BF16 weights and default W8A8 quantization

[manifest.json](../manifest.json) lists 79 files totaling about 954.15 GiB. Each entry specifies a Hugging Face `repo`, a pinned `revision`, and the `path` within that revision. Store each file under `$MAGI2_CKPT_ROOT/<folder>/<path>`. Preserve the original filenames and subdirectories, including all hidden files, licenses, and documentation listed in the manifest.

| `folder` | Model repository | Files | Key files |
| --- | --- | ---: | --- |
| `base` | `sand-ai/MAGI-2` | 47 | `model.safetensors.index.json`, all 41 shards starting with `model-00001-of-00041.safetensors`, and `audio_latent_stats.safetensors` |
| `text_encoder` | `Qwen/Qwen3.5-27B` | 24 | `model.safetensors.index.json`, all 11 shards starting with `model.safetensors-00001-of-00011.safetensors`, plus the configuration, tokenizer, chat template, and image and video preprocessing files |
| `ear_vae` | `earlab/EAR_VAE` | 1 | `pretrained_weight/ear_vae_44k.pyt` |
| `vae` | `Wan-AI/Wan2.2-TI2V-5B` | 1 | `Wan2.2_VAE.pth` |
| `turbo_vae` | `sand-ai/MAGI-2-TurboVAED` | 6 | `config.json`, `model.safetensors`, and related files |

The Python snippet below lists each file’s source and destination offline. After copying the files, run the quick check, then the preflight check, which covers shard headers, the Qwen processor, and audio/video muxing.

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

To verify file contents, compare each file with its `sha256` value wherever the manifest provides one. `git_blob` is the Git object ID. Files containing only a Git LFS pointer fail the size check.

**Original BF16 inference** reads the same files as W8A8. By default, all 41 DiT shards, the index, and the audio statistics belong in `$MAGI2_CKPT_ROOT/base`. Run `python prepare_base.py --all` to download the base and auxiliary models. You can reuse a complete local copy. The `--aux` option alone fetches only the auxiliary models. The command `python prepare_quant.py --quant bf16` skips downloading and packing weights.

The commands below check file sizes offline and start a BF16 service for base video only. The 954.15 GiB estimate covers disk space. Inference also requires substantial host RAM and I/O bandwidth to store and stream nonresident experts one head at a time.

```bash
python prepare_base.py --all --check
MAGI2_QUANT=bf16 MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
```

The service enables `MAGI2_W8A8=1` and `MAGI2_W8A8_DENSE=1` by default. At startup, it quantizes the original BF16 weights into host memory using the [vLLM recipe](W8A8.md). Disk caching is off by default. A full set of cached shards takes about **435 GiB** of extra space. To enable caching, point `MAGI2_W8A8_CACHE` to a writable directory on a fast disk. Keep the original weights. Changing the sharding scheme or replacing the source files may create a new cache.

If you have only the weights for base video generation, start the service as shown below. The eight-device script enables resident SR by default. The client’s `--no-sr` flag applies only to the current request.

```bash
MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
```

## 3. INT4 or NVFP4 experts

[RedRoman G64](INT4.md) and [NVFP4](NVFP4.md) use `MAGI2_RR_DIR` and `MAGI2_NVFP4_DIR`, respectively. If you already have a prequantized checkpoint, you only need to add Qwen and the audio and video VAEs. On A100, set `MAGI2_RR_ACT_BITS=4` to enable native INT4 W4A4 for G64, or set it to 16 to compare against W4A16. Native NVFP4 acceleration requires compatible hardware.

Download G64 with `python prepare_quant.py --quant int4 --source download`.

The [NVFP4 directory](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4) exists, but the weights have yet to be published. For now, run `python prepare_base.py --all` to get the full BF16 model and the auxiliary models, then run `python prepare_quant.py --quant nvfp4 --source quantize` to convert the weights locally. Once the weights are published, you will only need to prepare the auxiliary files with `--aux` and run `python prepare_quant.py --quant nvfp4 --source download`.

`--source auto` first looks for a complete checkpoint to reuse, then tries to resume an unfinished conversion or download. On a fresh NVFP4 setup, it defaults to downloading from the predefined repository subdirectory. Set `MAGI2_NVFP4_URL` and `MAGI2_NVFP4_REVISION` to use a different source and revision.

### Compatibility with legacy W4A8 ConvRot weights

The loader supports the compressed format used by `mesmertech/MAGI-2-W4A8-ConvRot`. Set up a separate `MAGI2_CKPT_ROOT` and place the compressed model’s `model.safetensors.index.json` and all shards it references in `base/`. Keep the original `base/audio_latent_stats.safetensors`. You can symlink the other four model directories to those prepared in section 2. Keep the two sets of indexes and shards separate.

The [loader](../opt/inference/infra/checkpoint.py) detects the format from the `.comfy_quant` keys in the index. For each quantized projection, `.weight`, `.weight_s_rel`, `.weight_s_channel`, `.weight_codebook`, and `.comfy_quant` must all reside in the same shard. The required metadata values are `format=asym_w4a8_int8`, `convrot=true`, and `convrot_groupsize=256`. Other INT4 formats are incompatible with this layout. Changing the W8A8 settings will not generate these weights.

W4A8 ConvRot uses a separate expert pool. With enough memory, resident SR can run alongside BF16, the default W8A8, RedRoman INT4, or NVFP4. To debug base generation with ConvRot, run `MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start`. The commands `fetch.py --check`, `opt/preflight.py --complete`, and `sr/run_sr.sh check`, along with the normal inference path in `opt/run_fast.sh`, all check the original manifest. They cannot validate a directory containing only W4A8 shards.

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
| `WAN21_VAE` | `$MAGI2_ASSETS/sr/ckpt/vae/Wan2.1_VAE.pth` | Obtain the Wan 2.1 VAE separately, for example by downloading the file of the same name from `Wan-AI/Wan2.1-T2V-1.3B`. Neither manifest includes this file. |

These two variables select the files the mapper uses. The MAGI base stage still loads its VAE according to [magi2.json](../opt/configs/magi2.json).

## 5. LTX-2.5 and the fixed prompt cache

Get the files from `Lightricks/LTX-2.5` listed in [sr/ltx_manifest.json](../sr/ltx_manifest.json). Paths in the table are relative to `LTX_ROOT`, which defaults to `$MAGI2_ASSETS/sr/ckpt/LTX-2.5`. You can also set each variable to the path of an individual file.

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

[fixed_sr.py](../sr/fixed_sr.py) validates the BF16 tensors `video_encoding` (`[1,1024,4096]`) and `audio_encoding` (`[1,1024,2048]`). It also checks `prompt_sha256`, `transformer_sha256`, `text_encoder_sha256`, and `connector=ltx25-w8a8-convrot-v1`. If the cache is missing, get the Gemma and transformer files listed above and run the command for your branch once on an idle device.

```bash
# Ascend
bash sr/run_sr.sh prepare-fixed --npu 0

# NVIDIA
bash sr/run_sr.sh prepare-fixed --gpu 0
```

The script validates and reuses an existing cache. If the metadata does not match, point `LTX_FIXED_CONTEXT` to a new writable file path and regenerate the cache. Keep that setting when starting the service.

### Super-resolution preflight checks

Run these commands with the directory layout from the original MAGI manifest. The first command checks MAGI, UniLatent, the VAEs, LTX, and the fixed prompt cache. The second checks the temporal upscaler separately. See the next section for FlashVSR.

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

## 6. Optional Wan 2.1 / FlashVSR

Run `python sr/assets.py --backend wan21` to download the matching projector and decoder head from [Upsampler_Wan21](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_Wan21) and fetch the remaining components from their upstream sources. The default directory is `$MAGI2_ASSETS/sr/ckpt/FlashVSR/weights/`. Set `WAN21_FLASH_WEIGHTS` to override it.

```text
weights/
  TCDecoder.ckpt
  decoder_head.safetensors
  diffusion_pytorch_model_streaming_dmd.safetensors
  posi_prompt.pth
  projector.safetensors
```

Verify all files used by the Wan backend.

```bash
python sr/assets.py --backend wan21 --check --verify
```

LTX still works without these files. Once the service starts, check `sr_backends` in the response to `GET /health` to confirm which backends are available. See the [usage guide](USAGE.md) for generation and SR commands.
