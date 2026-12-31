<h1 align="center">Economic-MAGI-2</h1>

<p align="center">
  <img src="https://github.com/user-attachments/assets/a8d6ae59-c5e5-49d2-9f51-65884e594dbe" width="52" align="absmiddle" alt="SJTU">&nbsp;&nbsp;<strong>Shanghai Jiao Tong University</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/Huage001/Economic-MAGI-2"><img src="https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?logo=huggingface&logoColor=FFD21E" alt="Hugging Face Model"></a>
  <a href="https://huggingface.co/Huage001/Economic-MAGI-2"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FHuage001%2FEconomic-MAGI-2%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=Downloads&logo=huggingface&logoColor=FFD21E&color=2563EB" alt="Hugging Face Downloads"></a>
  <a href="https://www.modelscope.cn/models/WillWu111/Economic-MAGI-2"><img src="https://img.shields.io/badge/ModelScope-Model-624AFF" alt="ModelScope Model"></a>
  <a href="https://www.modelscope.cn/models/WillWu111/Economic-MAGI-2"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fwww.modelscope.cn%2Fapi%2Fv1%2Fmodels%2FWillWu111%2FEconomic-MAGI-2&query=%24.Data.Downloads&label=Downloads&color=2563EB" alt="ModelScope Downloads"></a>
</p>

https://github.com/user-attachments/assets/52832802-ff80-4dfb-80fc-14f0a1f742ce

*Each panel shows 720p video at 25 fps.*

**English** · [中文](README_ZH.md) · [main · NVIDIA A100](https://github.com/Huage001/Economic-MAGI-2/tree/main) · [Ascend910B](https://github.com/Huage001/Economic-MAGI-2/tree/Ascend910B) · [Ascend950](https://github.com/Huage001/Economic-MAGI-2/tree/Ascend950)

This is the **main** branch. Generate a video with stereo sound in MAGI-2, then refine its latent with LTX-2.5 or Wan 2.1 FlashVSR. The three branches share the same request options. Kernels, quantized formats and memory management depend on the hardware.

| Branch | Device | Default experts | Other modes | Example ranks |
| --- | --- | --- | --- | ---: |
| main | NVIDIA A100 | G64 INT4 W4A4 | BF16, dynamic INT8, [NVFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4) reference | 8 |
| Ascend910B | Ascend 910B | G64 INT4 W4A16 | BF16, dynamic INT8 | 8 |
| Ascend950 | Ascend 950DT | [MXFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/MXFP4) W4A4 | BF16, dynamic INT8 | 4 |

**Default example** · `bash example.sh` generates 896×512 at 12.5 fps for a 10 s request, then runs LTX ×2 at 25 fps. The 125 input frames produce 249 frames at 1792×1024. Interpolation preserves the endpoints, so the video stream spans 9.96 s and the audio spans 10 s. The default seed is 42.

## 1. Install

Clone the `main` branch for a new installation. If you already have this branch, start in its root directory.

```bash
git clone --branch main --single-branch https://github.com/Huage001/Economic-MAGI-2.git Economic-MAGI-2
cd Economic-MAGI-2
```

Use Linux, Python 3.12, CUDA Toolkit 12.8 with nvcc, a C++ compiler, Rust, Git and Ninja. Building both upstream sparse extensions requires access to GitHub and CUTLASS submodules. Use Bash from the repository root. Install FFmpeg, ffprobe, curl, flock and setsid. Reserve the selected devices before running. If using an external environment, set `MAGI2_VENV` to its absolute path. Adjust the asset root **before** sourcing `env.sh`. Keep prebuilt binaries matched to the runtime ABI.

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

The last command prints geometry and the sampling plan without allocating devices. For an existing compatible LTX dependency directory, set `LTX_DEPS` before launching. Check `torchaudio` against the installed torch version if audio imports fail.

## 2. Prepare MAGI and choose the inference precision

The [base manifest](manifest.json) pins [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) and auxiliary models. Set `HF_TOKEN` in your shell or sign in under the same `HF_HOME` using `HF_HUB_OFFLINE=0 hf auth login`. Keep credentials out of files and URLs. Download commands enable network access for their own process. Inference reads local files.

**Prequantized models** need 32 auxiliary files (about 55.34 GiB). A finished checkpoint includes its manifest, dense weights, experts and audio statistics.

The 55.34 GiB is disk space. Qwen3.5-27B takes 51.77 GiB (24 files), the Wan 2.2 VAE takes 2.63 GiB (1 file), the EAR audio VAE takes 0.55 GiB (1 file) and the TurboVAED video decoder takes 0.40 GiB (6 files). Sizes are rounded independently. Count the shared Wan 2.2 VAE once when budgeting for SR.

```bash
python prepare_base.py --aux --workers 8
```

**Choose one four-bit checkpoint.** Both [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64) and [calibrated NVFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4) use the auxiliary files above. You can skip the original BF16 download and local calibration.

| Checkpoint | Download command | Default directory |
|---|---|---|
| INT4-G64 (default on A100) | `python prepare_quant.py --quant int4 --source download` | `$MAGI2_CKPT_ROOT/int4-g64` |
| NVFP4 (H32, groups of 16) | `python prepare_quant.py --quant nvfp4 --source download` | `$MAGI2_CKPT_ROOT/nvfp4` |

NVFP4 takes about **277.81 GiB** on disk, or **333.15 GiB** with the auxiliary files. Allow extra space for SR. A100 uses the [NVFP4](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4) reference implementation. Native acceleration targets SM100 and SM120. See [NVFP4 download and verification](docs/NVFP4.md).

For an existing checkpoint, point `MAGI2_RR_DIR` or `MAGI2_NVFP4_DIR` at its manifest directory and replace `--source download` with `--source local` in the corresponding command. The downloader pins the revision and verifies the files. Repeat the same command to resume an interrupted download. Override the location with `MAGI2_INT4_URL` or `MAGI2_NVFP4_URL`.

**BF16 inference, dynamic INT8, and local conversion** all require the full set of 79 files. The original MAGI BF16 weights take about 898.81 GiB on disk, or 954.15 GiB with the auxiliary models. Allow extra space for any converted files. Run one of the following launch commands after preparing SR in section 3.

```bash
python prepare_base.py --all
bash example.sh --quant bf16
bash example.sh --quant int4 --source quantize
bash example.sh --quant nvfp4 --source quantize
bash example.sh --quant int8
```

- `--quant bf16` loads the original MAGI weights directly, skips calibration and packing, and keeps routing in FP32. Streaming experts from the host one head at a time requires substantial host RAM and transfer bandwidth. For base video only, run `bash run.sh --quant bf16 --prompt "A fox in snow."`. Each SR backend keeps its own precision, including INT8 for the LTX DiT.
- Four-bit models default to `--source auto`. The launcher reuses a complete checkpoint or resumes an interrupted conversion or download. For a fresh setup, the launcher downloads the selected INT4-G64 or NVFP4 folder. Use `--source quantize` to start a new local conversion. Override the source with `MAGI2_NVFP4_URL` or select a revision with `MAGI2_NVFP4_REVISION`. Use a fresh destination for a different recipe. `--source local` disables conversion and downloads for the quantized model. `MAGI2_SR_SOURCE=local` also makes SR preparation check-only.
- `int8` and `w8a8` use the [vLLM dynamic INT8 recipe](https://github.com/vllm-project/vllm-ascend/blob/main/examples/quantization/llm-compressor/w8a8_int8_dynamic_moe.py). Weights are quantized symmetrically per output channel at load time. Activations are dynamically quantized per token. Routers and output heads stay floating point. No calibration set or vLLM runtime is required. `MAGI2_W8A8_CACHE` optionally stores packed weights.
- Four-bit conversion follows [RedRoman](https://github.com/RedRoman/MAGI-2-INT4). The launcher collects activation maxima on first use or reads `RR_CALIBRATION` (G64) or `MAGI2_NVFP4_CALIB`. G64 smooths each expert channel and fits signed INT4 scales by minimizing the error within each group of 64. G64 W4A4 uses native signed INT4 matrix multiplication on A100. Use `MAGI2_RR_ACT_BITS=16` for the W4A16 control. NVFP4 uses E2M1 values and E4M3 scales per 16 elements. A100 lacks native NVFP4 instructions. `MAGI2_NVFP4_BACKEND=auto` preserves W4A4 rounding and uses a dequantized BF16 matmul for numerical checks. See [INT4](docs/INT4.md) and [NVFP4](docs/NVFP4.md).

See [base files](docs/WEIGHTS.md) and [quantization recipes](docs/QUANT_RECIPES.md). Use `python prepare_base.py --aux --check` for a size check. Add `--verify` to hash all existing files.

## 3. Prepare super-resolution

Accept the [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) terms with the account used for downloads. Use `hf auth login` or a read-only `HF_TOKEN` for that account. The downloader fetches the DiT, both VAEs and both upscalers directly from Lightricks.

```bash
python sr/assets.py --backend ltx --list
python sr/assets.py --backend ltx --workers 8
python sr/assets.py --backend ltx --check --verify
```

| Mode | Files | Contents |
| --- | ---: | --- |
| `ltx` | 20 | 12 UniLatent assets, 2 Wan VAEs, 22B INT8 ConvRot DiT, video and audio VAEs, spatial and temporal upscalers, bundled SoL-H3 context |
| `wan21` | 16 | 9 UniLatent assets, 2 Wan VAEs, FlashVSR DiT, TCDecoder, fixed prompt, projector and decoder head |
| `all` | 25 | Both routes share 11 files. Choose this for a joint resident service. |

The [pinned SR manifest](sr/upsamplers.json) downloads four losslessly converted [UniLatent weights](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_LTX25) and the paired [Wan projector and head](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/Upsampler_Wan21). [Support profiles](sr/manifest.json) come from RedRoman. [Official LTX weights](sr/ltx_manifest.json) and [other components](sr/assets.json) download directly from their upstream repositories. LTX requires access approval and authentication. A standalone Wan installation does not need LTX access.

```bash
python sr/assets.py --backend wan21
bash example.sh --sr-backend wan21 --sr-scale 2
```

To override individual sources, save a JSON file (for example `sources.json`) and pass `--config sources.json` or set `MAGI2_SR_CONFIG`. The default requires no override. Existing legacy pairs still load. See [SR files](docs/SR_ASSETS.md).

```json
{
  "projector.safetensors": "/data/wan/projector.safetensors",
  "decoder_head.safetensors": "hf://Huage001/Economic-MAGI-2/Upsampler_Wan21/decoder_head.safetensors"
}
```

## 4. Run one request

Choose the precision you prepared. `bash example.sh` defaults to G64 INT4 and downloads it if missing. If you downloaded NVFP4, run these two lines instead.

```bash
unset MAGI2_RR_ACT_BITS
bash example.sh --quant nvfp4 --source local
```

Each command below is a separate G64 INT4 example. To use NVFP4, add `--quant nvfp4 --source local` after `bash example.sh`.

```bash
bash example.sh
bash example.sh --devices 0,1,2,3,4,5,6,7 --prompt "A fox walking through snow, soft footsteps." --seed 42
bash example.sh --resolution 448x256 --fps 25 --seconds 10 --sr-backend wan21 --sr-scale 4
bash example.sh --resolution 512p --sr-start 75% --sparse --teacache --ltx-steps 2
bash example.sh --resolution 720p --no-sparse --no-teacache --no-sr --dry-run
```

`example.sh` starts a private loopback service, waits for the expected rank count, makes one request and stops its own service. Use a separate checkout if a service is already running. The final lines show the movie and `example.json` under `output/api_videos/<job_id>/`. Compare request time with `cold_wall_s`, which also includes preparation, startup and shutdown. See `logs/magi2_api.log` for startup errors. `bash run.sh` without arguments runs the same example. With arguments, `run.sh` retains the low-level base-only CLI.

| Option | Default and behavior |
| --- | --- |
| `--prompt` | Override the [default prompt](opt/configs/default_prompt.txt) for video and audio. |
| `--devices` | `0,1,2,3,4,5,6,7` unless configured. Use 1, 2, 4 or 8 distinct IDs. Capacity depends on geometry, precision and host memory. |
| `--resolution` | `512p` and `540p` both mean 896×512. `256p` is 448×256 and `720p` is 1280×720. Use `WIDTHxHEIGHT` in multiples of 16. SR needs at least 128 pixels per axis. |
| `--fps`, `--seconds` | 12.5 or 25 fps, 0.5–20 s. Use `--dry-run` for exact frame rounding. |
| `--sparse`, `--no-sparse` | Automatic by default. Force hybrid sparse or full attention in MAGI only. |
| `--teacache`, `--no-teacache` | Enabled. Disable for a full-compute control. |
| `--sr-backend`, `--sr-scale` | Choose LTX-SR (`ltx`, ×2 at 25 fps) for richer detail. Choose WAN-SR (`wan21`, ×2 or ×4) for a closer match to the low-resolution input. WAN-SR preserves the original frame rate and audio. |
| `--sr-start` | 100% of 16 steps. At 75%, predict `x0` from step 12 velocity before handing over the latent. |
| `--ltx-steps`, `--ltx-noise` | Two steps with sigmas `0.725 → 0.421875 → 0`. One step starts at 0.421875 and three at 0.909375. Noise range is 0–1. Use `--ltx-steps 0` alone to skip refinement. |
| `--no-sr`, `--export-latent` | Base video only, or base video plus `sample_000.wan.safetensors` for a separate SR job. |

## 5. Reuse the service and tune it

```bash
export MAGI2_DEVICES=0,1,2,3,4,5,6,7 MAGI2_QUANT=int4 MAGI2_RESIDENT_SR=1
MAGI2_RR_ACT_BITS=4 MAGI2_RR_RESERVE_GIB=15.5 bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh status
# Wait for /health to report the expected quant, world_size and sr_backends.
python generate.py --prompt "A fox in autumn woods, leaves rustling." --resolution 512p --fps 12.5 --seconds 10 --sr
bash opt/serve_magi2.sh stop
```

- The direct `generate.py` client defaults to base only. Add `--sr` for LTX. For BF16, run `MAGI2_QUANT=bf16 bash opt/serve_magi2.sh start`. Use `restart` in place of `start` to switch a running service. The client’s `--quant bf16` flag only checks the loaded precision. Use `MAGI2_API_PORT` to change the default port 8088.
- Full attention keeps Q local and exchanges packed KV once. `MAGI2_ATTN_SP=ulysses` enables the two All-to-All control. Sparse attention uses Ulysses, Spark-H3 for steps 1–4 and block sparse attention for steps 5–16. The backend is [Spark-H3](https://github.com/zechengtang/Spark-H3) + [Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention). `MAGI2_SPARK_KEEP` and `MAGI2_BLOCK_KEEP` each default to 0.10. TeaCache uses `MAGI2_TEACACHE_THRESHOLD=0.25` and `MAGI2_TEACACHE_MAX_SKIP=1` in the service.
- Sequence-parallel ranks split MoE experts. Resident LTX uses tensor parallelism and keeps 20% of video attention blocks. The fixed context avoids encoding a new SR prompt. Clean audio participates in each forward pass and is never noised or updated. A 25 fps base skips the temporal upscaler.
- The eight-rank example keeps LTX resident. Smaller groups run SR after the base workers exit. Set `MAGI2_RESIDENT_SR=0` for staged execution. Wan defaults to staged execution so it only needs its 16 files. See [staged SR](sr/COLD.md) and [advanced options](docs/USAGE.md).
- Offline checks from the root run with `python -B -m unittest test_example test_generate test_prepare_base test_prepare_quant sr.test_assets`.

## Attribution

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

Derived from [SandAI MAGI-2](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe). This project modifies sampling, attention, parallelism, quantization, export and serving, and integrates hardware kernels and SR. See [LICENSE](LICENSE), [NOTICE](NOTICE), [third-party notices](opt/THIRD_PARTY_LICENSES.md), [UniLatent](sr/vendor/uni/LICENSE), [LTX](sr/vendor/ltx/LICENSE) and [FlashVSR](sr/vendor/flash/LICENSE-FlashVSR).
