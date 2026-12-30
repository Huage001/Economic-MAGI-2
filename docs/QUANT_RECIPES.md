# Original BF16 inference and MAGI-2 quantization

**English** · [中文](QUANT_RECIPES_zh.md)

All three branches use `prepare_quant.py`. Run `source env.sh` from the repository root. The launcher checks for a local checkpoint first, then uses the source below. A prequantized checkpoint includes the DiT and audio statistics. Run `python prepare_base.py --aux` to prepare Qwen and the VAEs separately (about 55.34 GiB). See [super-resolution assets](SR_ASSETS.md) for the remaining dependencies.

| Branch | `--quant` | Directory variable and default | Default source |
|---|---|---|---|
| main, Ascend910B | `int4` | `MAGI2_RR_DIR`, `$MAGI2_CKPT_ROOT/int4-g64` | [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64), about 265.01 GiB |
| Ascend950 | `mxfp4` | `MAGI2_MXFP4_DIR`, `$MAGI2_CKPT_ROOT/mxfp4` | [MXFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/MXFP4), about 264.31 GiB |
| main | `nvfp4` | `MAGI2_NVFP4_DIR`, `$MAGI2_CKPT_ROOT/nvfp4` | [NVFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4), about 277.81 GiB, calibrated |
| All three | `bf16` | `MAGI2_BF16_DIR`, `$MAGI2_CKPT_ROOT/base` | Load the original BF16 weights directly and retain FP32 routing. |
| All three | `w8a8` or `int8` | `MAGI2_BF16_DIR`, `$MAGI2_CKPT_ROOT/base` | Quantize the original BF16 weights at load time. |

## Run the original BF16 model

All three branches accept `--quant bf16`. Each example keeps its existing default precision. Run `python prepare_base.py --all`, then use `bash example.sh --quant bf16` for the full pipeline or `bash run.sh --quant bf16 --prompt "A fox in snow."` for the base video alone. The command `python prepare_quant.py --quant bf16` skips downloads, calibration, conversion, and packing. For BF16, omit `--source` or use `auto` or `local`.

MAGI uses the original BF16 weights for dense projections and MoE experts and keeps routing in FP32. Qwen defaults to pipeline parallelism (`pp_bf16`) on 4 or 8 devices and streaming (`stream`) on 1 or 2. Each SR backend keeps its own precision. The LTX DiT still uses INT8.

The base model takes about 898.81 GiB on disk, or 954.15 GiB with the auxiliary files. By default, expert weights stay in host memory and stream to the devices one head at a time. Allow substantial host RAM and I/O bandwidth. Benchmarks for quantized modes do not establish performance for full BF16 inference.

## Downloading or reusing a local checkpoint

For a released four-bit checkpoint, run the setup commands and choose the download command for your branch. The URLs shown are built in, so you can omit `--url`. The downloader fetches weights only for the selected precision. You can skip the BF16 download.

On a new download from `Huage001/Economic-MAGI-2`, the launcher checks the folder, manifest and format against the root `config.json` at the same revision, when present. Hugging Face uses requests for that file to [count model downloads](https://huggingface.co/docs/hub/models-download-stats). Local runs and resumed transfers reuse the checkpoint or pinned revision without requesting the catalog again.

```bash
source env.sh
python prepare_base.py --aux

# main or Ascend910B
python prepare_quant.py --quant int4 --source download \
  --url hf://Huage001/Economic-MAGI-2/INT4-G64

# main (NVIDIA)
python prepare_quant.py --quant nvfp4 --source download \
  --url hf://Huage001/Economic-MAGI-2/NVFP4

# Ascend950
python prepare_quant.py --quant mxfp4 --source download \
  --url hf://Huage001/Economic-MAGI-2/MXFP4
```

The `main` branch includes `hf://Huage001/Economic-MAGI-2/NVFP4` as the default NVFP4 source. The prequantized checkpoint only needs the `--aux` dependencies. You can skip calibration. For local quantization, see [Converting from BF16](#converting-from-bf16).

For a local checkpoint, set the matching directory variable. If `MAGI2_RR_DIR` is unset, the launcher checks `int4-g64`, adjacent G64 directories, `ckpt/int4` and legacy RedRoman directories in that order. Select a fresh directory when changing versions or recipes. Once all dependencies are in place, these commands work offline.

```bash
python prepare_base.py --aux --check
MAGI2_SR_SOURCE=local bash example.sh --source local
```

This example uses the default precision for your branch. For offline NVFP4 inference on `main`, run `unset MAGI2_RR_ACT_BITS` and replace the last line with `MAGI2_SR_SOURCE=local bash example.sh --quant nvfp4 --source local`.

The launcher reads `--source` first, then `MAGI2_QUANT_SOURCE`, then the precision-specific setting (`MAGI2_INT4_SOURCE`, `MAGI2_MXFP4_SOURCE` or `MAGI2_NVFP4_SOURCE`). The modes below apply to four-bit checkpoints. The launcher always reuses a complete checkpoint at the destination and checks the shards before inference.

| Mode | Behavior when the checkpoint is missing |
|---|---|
| `auto` (default) | Resume an interrupted conversion or download. On first use, download the corresponding G64, MXFP4 or NVFP4 folder. |
| `local` | Report missing files immediately. Skip downloads and quantization. |
| `download` | Fetch the published G64, MXFP4 or NVFP4 checkpoint from the Hub. |
| `quantize` | Load local BF16 weights, collect activation maxima if needed, convert and save the result. |

NVFP4 and MXFP4 follow the same download procedure. The downloader stops if the selected revision is incomplete. Use `--source quantize` for local BF16 conversion.

Override a source with `MAGI2_INT4_URL`, `MAGI2_MXFP4_URL` or `MAGI2_NVFP4_URL`. Each accepts a Hugging Face repository ID, an `hf://` path or an HTTPS directory link. An empty value selects the built-in folder. Choose a revision with `--revision`, `MAGI2_INT4_REVISION`, `MAGI2_MXFP4_REVISION` or `MAGI2_NVFP4_REVISION`. The downloader pins the first resolved commit and transfers up to 16 files concurrently by default. Adjust `MAGI2_DOWNLOAD_WORKERS` to change concurrency. Rerun the same command after an interruption.

Each complete INT4-G64, NVFP4 or MXFP4 checkpoint has 1,196 core files, including 1,152 expert shards, 41 dense shards, audio statistics and two indexes. The downloader checks shard headers and indexes. Downloads from `Huage001/Economic-MAGI-2` also require `SHA256.json`. The downloader checks coverage and hashes both indexes and the audio statistics. Set `MAGI2_VERIFY_HASHES=1` on the initial download to verify every hash. This reads the full checkpoint again. The launcher renames the staging directory only after verification succeeds.

## Converting from BF16

Run `python prepare_base.py --all` to prepare the full [original BF16 checkpoint](https://huggingface.co/sand-ai/MAGI-2) and auxiliary models (about 954.15 GiB). Reserve additional space for the converted output. The script reuses existing files that match the manifest. Calibration requires idle devices. You can skip collection if you already have suitable activation statistics. To prepare weights without running inference, choose one conversion command for your branch.

```bash
source env.sh
export MAGI2_DEVICES=0,1,2,3
python prepare_base.py --all
# main or Ascend910B
python prepare_quant.py --quant int4 --source quantize
# main (NVIDIA)
python prepare_quant.py --quant nvfp4 --source quantize
# Ascend950
python prepare_quant.py --quant mxfp4 --source quantize
```

To convert the default four-bit format for your branch at startup, run `bash example.sh --source quantize`. For NVFP4 on `main`, run `bash example.sh --quant nvfp4 --source quantize`. For dynamic INT8, run `bash example.sh --quant w8a8`. The loader quantizes directly from BF16.

## Quantization recipes

- **Dynamic INT8** uses the [INT8 preset](https://github.com/vllm-project/compressed-tensors/blob/main/src/compressed_tensors/quantization/quant_scheme.py) from the [official vLLM Ascend example](https://github.com/vllm-project/vllm-ascend/blob/main/examples/quantization/llm-compressor/w8a8_int8_dynamic_moe.py). At BF16 load time each rank symmetrically quantizes its local experts and eligible dense projections per output channel. During inference the kernels dynamically quantize activations per token. Routing and the output head remain in floating point. No calibration corpus is required. MAGI stores expert parameters in three-dimensional tensors. This repository implements equivalent row-wise packing and device-specific dynamic operators without a vLLM runtime dependency. By default it skips writing an INT8 copy. Set `MAGI2_W8A8_CACHE` to enable caching. Run `python opt/quant/w8a8_int8_dynamic_moe.py --plan` to estimate the storage for a cache shared across device counts. Older Ascend950 caches use different weight scales, so the first run creates a new key.
- **INT4 G64** follows the [RedRoman recipe](https://github.com/RedRoman/MAGI-2-INT4). It collects per-expert, per-channel peaks for the Gate/Up and Down projections in 36 layers. Defaults are three prompts, 448×256, 12.5 fps, 10 seconds and denoising steps 0/5/10/15. Set `RR_CALIBRATION` to the file containing 72 statistics tensors. After smoothing, the converter fits signed INT4 scales by minimizing mean squared error in groups of 64 elements. The smoothing multiplier is `sqrt(weight_peak / activation_peak)`, clamped to [1/32, 32]. Unobserved channels use 1. Ascend910B runs W4A16. On A100 with `main`, set `MAGI2_RR_ACT_BITS=4` for native signed INT4 W4A4.
- **NVFP4** reads statistics from `MAGI2_NVFP4_CALIB`. By default it reuses the G64 collector. The 256 experts in each MoE head share Gate/Up channel peaks. The smoothing exponent is 0.25 and Down stays unsmoothed. The converter applies an H32 rotation, E2M1 quantization and E4M3 scales per 16 elements. A100 lacks native NVFP4 matrix instructions. On A100, `MAGI2_NVFP4_BACKEND=auto` runs the reference path, which preserves W4A4 rounding, dequantizes and multiplies in BF16. Its performance differs from native INT4.
- **MXFP4** reads statistics from `MAGI2_MXFP4_CALIB`. By default it collects 4-second samples for the same three prompts and needs only 36 Gate/Up peak tensors. Experts in each head share a smoothing multiplier with exponent 0.25. Down stays unsmoothed. This path uses an H32 rotation, groups of 32 elements and native dynamic MX quantization on the 950. NVFP4 and MXFP4 use incompatible parameter layouts.

Run `python -B -m unittest test_prepare_quant` to check source selection, revision pinning and interrupted downloads offline. The tests do not download real weights.
