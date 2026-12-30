# NVFP4 downloads, inference and local quantization

**English** · [中文](NVFP4_zh.md)

Run these commands from the root of the NVIDIA branch (`main`). The [calibrated NVFP4 checkpoint on Hugging Face](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4) is ready to use. You can skip the original BF16 model download and local calibration.

With `--quant nvfp4`, routed experts in all 36 MAGI MoE layers use W4A4. Other eligible large DiT matrices use dynamic W8A8 by default. Qwen, VAE, LTX and Wan keep their own precision settings.

`bash example.sh` and `bash run.sh` without arguments default to G64 INT4 W4A4. Use `bash example.sh --quant nvfp4` to switch to NVFP4. By default, it generates a 10-second 512p base video at 12.5 fps, then runs two steps of LTX super-resolution. With arguments, `bash run.sh --quant nvfp4 --prompt ...` generates only the base video.

**On A100**

SM80 lacks native NVFP4 instructions. `MAGI2_NVFP4_BACKEND=auto` falls back to a reference implementation that preserves W4A4 rounding and performs BF16 matrix multiplication after dequantization. Use the reference implementation mainly for small-scale checks. For native four-bit matrix multiplication on A100, choose [G64 INT4 W4A4](INT4.md).

## First run

Follow the [installation instructions](../README.md#1-install) to set up the dependencies. The native NVFP4 implementation targets SM100 and SM120. Offline compilation used Triton 3.6.0. For Blackwell, we recommend a separate environment. Select the [PyTorch packages for CUDA 12.8](https://pytorch.org/get-started/previous-versions/) **before** installing the remaining dependencies and compiling the sparse operators.

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch, triton; print(torch.__version__, triton.__version__)'
```

Set the paths and GPU IDs first. Default paths are relative to `MAGI2_CKPT_ROOT`, which defaults to `$MAGI2_ASSETS/ckpt` if unset. Use absolute paths where possible.

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_DEVICES=0,1,2,3,4,5,6,7
source env.sh
unset MAGI2_RR_ACT_BITS
bash run.sh --quant nvfp4 --plan
```

`MAGI2_NVFP4_DIR` defaults to `$MAGI2_CKPT_ROOT/nvfp4`. The launcher reuses a complete checkpoint in this directory. Use a new directory when reconverting or switching recipes. Choose `--source quantize` for local conversion, `--source local` to read only an existing checkpoint or `--source download` to download the weights. `MAGI2_QUANT_SOURCE` takes precedence over `MAGI2_NVFP4_SOURCE`.

The G64 INT4 setting `MAGI2_RR_ACT_BITS=4` conflicts with NVFP4. The `unset` command above clears it if you exported it earlier. NVFP4 experts still use W4A4.

### Download the calibrated checkpoint

The default `--source auto` reuses a complete local checkpoint, then tries to resume any interrupted conversion or download. A fresh installation downloads from `hf://Huage001/Economic-MAGI-2/NVFP4`. The checkpoint takes about 277.81 GiB on disk, or 333.15 GiB with the Qwen and VAE dependencies. Allow extra space for SR.

```bash
python prepare_base.py --aux
python prepare_quant.py --quant nvfp4 --source download
bash run.sh --quant nvfp4 --check
```

To resume a download, repeat the download command with the same settings. Override the Hugging Face directory with `MAGI2_NVFP4_URL` or `--url`. Select a revision with `MAGI2_NVFP4_REVISION` or `--revision`. To reproduce the [initial release](https://huggingface.co/Huage001/Economic-MAGI-2/tree/ca19dc6a3f1cef053d5dfeb4d4d7cd7139eabee9/NVFP4), append `--revision ca19dc6a3f1cef053d5dfeb4d4d7cd7139eabee9` to the `prepare_quant.py` command. Use a fresh `MAGI2_NVFP4_DIR` when changing sources or revisions.

The downloader checks that `SHA256.json` covers the 1,196 core files, including 1,152 expert shards, 41 dense shards, audio statistics and two indexes. It hashes both indexes and the audio statistics and checks the shard headers. To hash every file, prefix the initial `python prepare_quant.py` download command with `MAGI2_VERIFY_HASHES=1`. This reads the entire checkpoint again. The launcher reuses existing complete installations.

After preparing the [SR assets](SR_ASSETS.md), run `bash example.sh --quant nvfp4 --source local` for the default LTX example. Add `--no-sr` for base generation only.

### Reuse a local checkpoint

A downloaded checkpoint in `MAGI2_NVFP4_DIR` includes the following files. Local conversions can omit `SHA256.json`. `bash run.sh --quant nvfp4 --check` also verifies the model layout and auxiliary files for Qwen, EAR, Turbo VAE and other components.

```text
nvfp4_manifest.json
model.safetensors.index.json
SHA256.json
audio_latent_stats.safetensors
dense-*.safetensors
experts-*.safetensors
LICENSE
NOTICE
```

```bash
export MAGI2_NVFP4_DIR="$MAGI2_CKPT_ROOT/nvfp4"
export MAGI2_QUANT_SOURCE=local
bash run.sh --quant nvfp4 --check
MAGI2_NVFP4_BACKEND=auto MAGI2_ATTN=full bash run.sh --quant nvfp4 \
  --prompt "A fox in snow." --resolution 256p --fps 12.5 --seconds 10 --seed 42
```

## Resident service and super-resolution

The service reuses a local NVFP4 checkpoint or downloads it on first use. Preparation runs in the foreground. Once it finishes, inference starts in the background. For a base video test, use `MAGI2_RESIDENT_SR=0`. Integrated super-resolution supports 1, 2, 4 or 8 GPUs with sufficient memory and the [super-resolution weights](WEIGHTS.md). The joint forward pass uses the existing fixed text conditioning and clean audio.

```bash
export MAGI2_QUANT=nvfp4 MAGI2_QUANT_SOURCE=auto MAGI2_DEVICES=0,1,2,3,4,5,6,7
export MAGI2_RESIDENT_SR=1 MAGI2_NVFP4_BACKEND=auto
bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh status
# Wait for /health to report quant=nvfp4 and check sr_backends.
python generate.py --quant nvfp4 --prompt "A fox in snow." --resolution 256p \
  --fps 12.5 --seconds 10 --sparse --teacache --sr-start 75% \
  --sr-backend ltx --ltx-steps 2
python generate.py --quant nvfp4 --prompt "A fox in snow." --resolution 256p \
  --fps 25 --seconds 10 --no-sparse --no-teacache --sr-backend wan21 --sr-scale 4
```

The client's `--quant` option checks the precision loaded by the service. To switch precision, restart the service. Two-step LTX uses the video sigma schedule `0.725 → 0.421875 → 0` by default. See the [generation guide](USAGE.md) for other options.

## Optional local conversion from BF16

```bash
export MAGI2_BF16_DIR="$MAGI2_CKPT_ROOT/base"
python prepare_base.py --all
export MAGI2_NVFP4_DIR="$MAGI2_CKPT_ROOT/nvfp4-local"
export MAGI2_QUANT_SOURCE=quantize
export MAGI2_NVFP4_CALIB="$MAGI2_CKPT_ROOT/magi2_redroman_calib_amax.safetensors"
export MAGI2_W8A8_CACHE=""
bash run.sh --quant nvfp4 --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42
```

- You need the `base/` directory with the [original BF16 weights](https://huggingface.co/sand-ai/MAGI-2) and the [auxiliary weights for inference](WEIGHTS.md). If you already have an amax file in the same format from Ascend 950, point `MAGI2_NVFP4_CALIB` to that file and keep it outside the output checkpoint directory. Reusing it skips the entire W8A8 calibration pass.
- Initial calibration supports 1, 2, 4 or 8 GPUs and requires idle devices, Qwen and the original BF16 weights. With TeaCache disabled, calibration runs 16 steps of joint audio and video denoising at 448×256, 12.5 fps and 10 seconds using three prompts and seeds 42, 202 and 303. It records the actual routed inputs at zero-based steps 0, 5, 10 and 15, excluding padding. It skips VAE decoding.
- Calibration produces 72 FP32 tensors. In each layer, the Gate/Up tensor has shape `[4096,512]` and the Down tensor has shape `[4096,2048]`. Together they occupy about 1.41 GiB. The example above disables the W8A8 disk cache. Setting `MAGI2_W8A8_CACHE` to a writable local directory requires about 435 GiB of additional space.
- The converted checkpoint requires about 278 GiB of additional space, including roughly 243 GiB for experts and 34.8 GiB for other DiT weights. Leave room for temporary writes. With an existing calibration file, you can distribute shard conversion across 1, 2, 4 or 8 GPUs. Each GPU processes 8 experts at a time by default. Lower `MAGI2_NVFP4_CHUNK_EXPERTS` if GPU memory is tight.
- Conversion distributes source files across processes and writes each expert head atomically. After an interruption, rerun the same command. The converter checks the source file metadata, recipe, calibration file digest and content digests of completed shards, then reuses valid shards. It writes `nvfp4_manifest.json` last. Normal startup checks the structure and metadata without rereading every weight to compute digests.

To prepare only the weights, run `python prepare_quant.py --quant nvfp4 --source quantize`. To collect calibration data separately or debug conversion, use the following commands directly.

```bash
bash opt/quant/calibrate.sh --source "$MAGI2_BF16_DIR" --output "$MAGI2_NVFP4_CALIB" --steps 0,5,10,15
CUDA_VISIBLE_DEVICES="$MAGI2_DEVICES" python -m torch.distributed.run --standalone --nproc_per_node=8 \
  --module quant.quantize_magi2_4bit --device cuda --source "$MAGI2_BF16_DIR" \
  --dest "$MAGI2_NVFP4_DIR" --calib "$MAGI2_NVFP4_CALIB" --smooth-gu head025 --smooth-dn none
```

When using `torch.distributed.run` directly, set the process count to the number of GPUs. Use `--prompts` to supply a custom JSON array for calibration. Each entry requires `prompt` and an integer `seed`. The `name` field is optional.

## Quantization recipe and validation

The [calibration script](../opt/quant/collect_calib_amax.py) and [conversion script](../opt/quant/quantize_magi2_4bit.py) use the smoothing and H32 rotation settings recorded for MXFP4 runs on Ascend 950. With the default `MAGI2_NVFP4_SMOOTH_GU=head025`, the 256 experts in each head share a smoothing factor per input channel, with an exponent of 0.25. Down defaults to `MAGI2_NVFP4_SMOOTH_DN=none`. Both settings accept `none`, `head025`, `head050`, `expert025` or `expert050`. Setting both to `none` skips calibration. The converter divides the weights by the smoothing factor, and the runtime multiplies the input by the same factor. Both sides apply a normalized H32 transform along the K axis.

This branch uses the `magi2-nvfp4-h32-g16-v1` format. Each block of 16 values shares an E4M3FN scale. Each byte packs two E2M1 values, with the first in the low nibble. Additional FP32 scales apply per expert for weights and per row for activations. Each projection in each head is stored separately, for a total of 1152 expert shards.

The loader cannot read Ascend MXFP4 or RedRoman S4 directly. The native implementation uses [Triton dot_scaled](https://triton-lang.org/main/python-api/generated/triton.language.dot_scaled.html). When Gate/Up smoothing factors are shared within a head, it can pack activations before top-k expansion.

| MAGI2_NVFP4_BACKEND | Behavior |
| --- | --- |
| `auto` | The default tries the native operator first. If the device or compiler lacks support, it warns and falls back to the slower reference implementation. |
| `native` | Use for hardware validation and benchmarking. Requires SM100 or SM120 and raises an error if the native implementation is unavailable. |
| `reference` | Applies the same W4A4 rounding rules, then decodes and evaluates one active expert at a time. Recommended only for small-scale comparisons. |

[CUDA expert prefetching](INT4.md#expert-residency-and-prefetching) supports 1, 2, 4 or 8 GPUs on a single node. With eight GPUs, each GPU holds 72 heads. Experts occupy about 30.375 GiB per GPU. With W8A8 enabled for dense layers, the other weights add about 17.938 GiB, bringing the static DiT footprint to about **48.31 GiB per GPU**. This excludes activations, communication, text encoding, VAE, prefetching and super-resolution. The default chunk size is 4096 tokens.

```bash
source env.sh
python -B -m unittest -v quant.test_nvfp4 quant.test_prepare quant.test_calibration
python -B -m unittest -v cuda_rr.test_nvfp4_native
```

**Scope of earlier validation**

CPU tests covered conversion, loading, routing and recovery on a small model. A spot check used real BF16 weights and a calibration file for head 0 of layer 2. All 512 smoothing factors matched the values from the Ascend 950 script exactly. After rotation, relative L2 errors for decoded Gate/Up and Down weights were about 9.51% and 9.53%, respectively.

All 44 operator configurations for SM100 and SM120 compiled offline to PTX and cubin. Hardware tests are skipped when the corresponding device is unavailable. The release checks also covered the indexes, file inventory, remote digests and a sample of shard headers. A complete download and end-to-end CUDA speed and quality tests remain unverified.
