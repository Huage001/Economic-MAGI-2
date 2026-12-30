# RedRoman INT4 inference

**English** · [中文](INT4_zh.md)

By default, `bash example.sh` and `bash run.sh` without arguments select G64 INT4, set `MAGI2_RR_ACT_BITS=4` and use native W4A4 for routed experts on the A100. They generate a 10-second 512p base video at 12.5 fps, then run two steps of LTX super-resolution.

With arguments, `run.sh` uses the standalone interface for base video generation. In this mode or when starting the resident service separately, use `--quant int4` or `MAGI2_QUANT=int4` to select G64 weights. Both modes default to W4A16 unless you set the activation bit width explicitly. Other supported large matrices use dynamic W8A8.

These weights use the `magi2-int4.s4-g64-v1` format with `rank=0`. The weight manifest specifies the smoothing factors and input rotation. The calibrated checkpoint uses `smooth=true`, `smooth_alpha=0.5` and `mse_fit=true` with no input rotation.

Before each Gate/Up or Down matrix multiplication, the runtime scales the input by the `inv` for that expert and projection. The loader converts BF16 scales in the shards to FP32. Both Triton and the PyTorch reference implementation apply scaling after routing to individual experts, then cast to the compute precision. G64 and NVFP4 use incompatible weight layouts.

## Use prequantized weights

See [RedRoman/MAGI-2-INT4](https://github.com/RedRoman/MAGI-2-INT4) for the quantization scripts. By default, the downloader fetches calibrated G64 weights from [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64). Set `MAGI2_INT4_URL` to use a different source. Skip the download if you already have the weights locally. Before running the commands below, follow the [installation instructions for this branch](../README.md#1-install) to install the dependencies.

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_RR_DIR=/data/MAGI-2/ckpt/int4-g64
export MAGI2_RR_ACT_BITS=4
export MAGI2_DEVICES=0,1,2,3,4,5,6,7
source env.sh
python prepare_base.py --aux
python prepare_quant.py --quant int4 --source download --url hf://Huage001/Economic-MAGI-2/INT4-G64
bash run.sh --quant int4 --plan
bash run.sh --quant int4 --check
```

Point `MAGI2_RR_DIR` directly at the directory containing `magi2_int4.json`. If you omit it, the launcher first checks `$MAGI2_CKPT_ROOT/int4-g64`, then `MAGI-2-INT4-G64-calibrated-20261230/base` and `MAGI-2-INT4-G64/base` alongside `$MAGI2_ASSETS`. It checks the legacy locations `$MAGI2_CKPT_ROOT/int4` and `MAGI-2-INT4-RedRoman/base` last. `MAGI2_CKPT_ROOT` defaults to `$MAGI2_ASSETS/ckpt`.

```text
$MAGI2_RR_DIR/
  magi2_int4.json
  model.safetensors.index.json
  audio_latent_stats.safetensors
  dense-*.safetensors
  experts-*.safetensors
$MAGI2_CKPT_ROOT/
  text_encoder/
  ear_vae/
  turbo_vae/
  vae/Wan2.2_VAE.pth
```

For the last four directories, follow [section 2 of the weights guide](WEIGHTS.md). INT4 loads the converted DiT directly. You can skip installing the 41 original DiT shards and building the W8A8 expert cache. `fetch.py --check` checks against the original manifest. Super-resolution also requires the files in [sections 4–6](WEIGHTS.md).

`--plan` estimates GPU memory use from the smoothing configuration in the manifest. If the manifest is missing, it assumes smoothing for both projections. `--check` verifies the shards, tensor metadata, layout for the selected GPU count and file sizes for the default Qwen, EAR and Turbo VAE models. A full load also rejects any nonpositive or nonfinite `inv` values.

Set `MAGI2_INT4_REVISION` to select a revision. By default, the downloader resolves the main branch and uses the same commit throughout the download. `tools/redroman/weights.sha256` applies only to the older uncalibrated shards.

## Standalone generation

```bash
bash run.sh --quant int4 \
  --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42
```

Put `--quant int4` first or export `MAGI2_QUANT=int4`. The `256p`, `540p` (equivalent to `512p`) and `720p` presets map to 448×256, 896×512 and 1280×720, respectively. Output goes to `output/hybrid/` by default. Set `MAGI2_SAMPLE_DIR` to choose a separate output directory. The job releases the GPUs when it exits.

By default, generation takes 16 steps. TeaCache uses a threshold of 0.25 and can reuse a cached result for at most 1 step in a row. Automatic attention uses full attention for fewer than 14337 video tokens. At or above that threshold, it uses Spark-H3 for the first 4 steps and Block-Sparse for the last 12. To use full attention with TeaCache, prefix the command above with `MAGI2_ATTN=full`. In service mode, you can also choose the attention mode per request.

## Native INT4 W4A4 on A100

Use the [calibrated G64 weights](../tools/redroman/CALIBRATION.md) and set `MAGI2_RR_DIR` to the root directory containing `magi2_int4.json`. Keep `--quant int4` and select the activation bit width before launching the process.

```bash
MAGI2_RR_ENGINE=cuda_stream MAGI2_RR_ACT_BITS=4 MAGI2_DEVICES=0,1,2,3,4,5,6,7 \
  bash run.sh --quant int4 --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 512p --fps 12.5 --seconds 10 --seed 42
```

The current kernel targets SM80 and has been tested on 8 A100 GPUs. On first use, nvcc builds a local shared library. All processes reuse the build cache under `TORCH_EXTENSIONS_DIR`. Triton schedules expert tiles and requires CUDA GMM to be enabled. A failed build or incompatible hardware raises an error immediately.

The native projections use `IMMA.16864.S4.S4`. For each group of 64 input channels, the kernel computes an INT32 dot product, multiplies it by the activation and weight scales, then accumulates the result in FP32. Both projections retain their own smoothing factors and dynamically quantize activations to signed INT4. Shared dense layers, attention, routing and super-resolution keep their own settings.

Before starting the service, run `export MAGI2_QUANT=int4 MAGI2_RR_ACT_BITS=4`. Check that `layers.moe_format` in `/health` reports `s4-g64-w4a4`. The first call prints the native instruction and rank. To restore W4A16, set `MAGI2_RR_ACT_BITS=16` and restart the service. To check the reference implementation, run `(cd opt && python -m unittest cuda_rr.test_s4)` from the repository root.

Even with the same prompt and seed, changing activation precision can alter the direction of motion, the subject's pose and textures. Keep the original precision when reproducing a particular sample.

## Resident service and super-resolution

Wait for the standalone job to finish before starting the service. If you have only the base weights, use the following commands for an initial test. Wait for `/health` to succeed and confirm that `quant` is `int4` before generating a video.

```bash
export MAGI2_QUANT=int4 MAGI2_RR_ACT_BITS=4
export MAGI2_API_PORT=8088
MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh logs
curl -fsS "http://127.0.0.1:$MAGI2_API_PORT/health"
python generate.py --quant int4 --prompt "A fox in snow." \
  --resolution 540p --seconds 10 --fps 12.5 --seed 42 --teacache --no-sr
```

If the super-resolution weights are ready, run the following commands. Wait for the queue to drain before switching modes and for the service to become ready after restarting. The integrated service preloads both UniLatent and LTX. You can also run [post-processing separately](../sr/COLD.md), in which case Wan runs without loading LTX.

```bash
MAGI2_QUANT=int4 bash sr/run_sr.sh check
MAGI2_QUANT=int4 MAGI2_RESIDENT_SR=1 bash opt/serve_magi2.sh restart
# Wait for /health to report readiness and check sr_backends.
python generate.py --quant int4 --prompt "A fox in snow." --resolution 256p \
  --fps 12.5 --seconds 10 --sparse --teacache --sr-start 75% \
  --sr-backend ltx --ltx-steps 2
python generate.py --quant int4 --prompt "A fox in snow." --resolution 256p \
  --fps 25 --seconds 10 --no-sparse --no-teacache --sr-backend wan21 --sr-scale 4
```

See the [usage guide](USAGE.md) for super-resolution options and the rules for predicting x0 early. Use the same code directory and `MAGI2_API_PORT` for the client and service. The client's `--quant` flag and the `"quant":"int4"` field in HTTP requests check the model already loaded by the service. Omit this setting to use the current model. A direct HTTP request for a different model returns HTTP 409.

To switch models, prepare the corresponding weights and restart the service. For example, run `export MAGI2_QUANT=w8a8` followed by `bash opt/serve_magi2.sh restart`. Use `bash opt/serve_magi2.sh stop` to shut down the service.

## Expert residency and prefetching

RedRoman INT4 and [NVFP4](NVFP4.md) both use `MAGI2_RR_ENGINE=cuda_stream`. MAGI can generate base videos on 1, 2, 4 or 8 GPUs. By default, Qwen streams its linear layers on 1 or 2 GPUs and uses pipeline-parallel W8A8 on 4 or 8 GPUs.

Integrated super-resolution is enabled by default on eight GPUs. For other GPU counts, set `MAGI2_RESIDENT_SR=1` explicitly to enable it. When running on one GPU, the entire LTX model must fit in its memory. If memory is tight, run the stages separately. Use the commands below to inspect the memory plan. The original fully resident eight-GPU path supports only W4A16.

```bash
MAGI2_DEVICES=0,1 bash run.sh --quant int4 --plan
MAGI2_DEVICES=0,1,2,3 bash run.sh --quant int4 --plan
MAGI2_DEVICES=0,1,2,3,4,5,6,7 MAGI2_RR_ENGINE=w4a16 MAGI2_RR_ACT_BITS=16 bash run.sh --quant int4 --plan
# Optionally, build the reader once with rustc on Linux.
bash rust/build_reader.sh
MAGI2_RR_READER=rust bash run.sh --quant int4 --check
```

The runtime first loads the dense layers, text encoder and codecs. With resident super-resolution enabled, it also warms up LTX and the mapper. It then places as many complete expert heads on each GPU as the available memory allows. Each head's packed weights and scales occupy contiguous buffers. The remaining heads stay on the host. A separate CUDA stream prefetches upcoming heads during computation. Configurations with fewer GPUs may need hundreds of GiB of host memory, and throughput depends on host-to-GPU bandwidth.

| Variable | Default and behavior |
| --- | --- |
| `MAGI2_RR_RESERVE_GIB` | Standalone base generation reserves 20, 16, 14 or 10.5 GiB on 1, 2, 4 or 8 GPUs, respectively. The full example reserves 15.5 GiB by default with resident super-resolution on eight GPUs. |
| `MAGI2_RR_PREFETCH` | Select 1 to 4 prefetch slots. The default is 2. The runtime allocates no slots when all heads are resident. |
| `MAGI2_RR_PIN` | Defaults to 1 to request pinned memory. If allocation fails, the runtime warns and falls back to unpinned memory. Set to 0 to disable pinning. |
| `MAGI2_RR_LOAD_THREADS` | Defaults to 8, 4, 2 or 2 reader threads per process on 1, 2, 4 or 8 GPUs, respectively. |
| `MAGI2_RR_READER` | Defaults to `auto`, which uses the Rust reader to read packed bytes directly once compiled. You can select `rust` or `safetensors` explicitly. |
| `MAGI2_RR_ACT_BITS` | Sets the activation bit width for G64 routed experts. The full example defaults to `4`. Standalone base generation and the manually started API default to `16`. A value of `4` requires SM80, `cuda_stream`, nvcc and Triton grouped scheduling. |
| `MAGI2_RR_HIDDEN_MIB` | Sets the memory budget for chunks of intermediate MoE activations. W4A4 has additional buffers for packed activations and scales. The default is 256 MiB. Set to 0 to disable chunking. |

Rust handles file reads on Linux. CUDA handles transfers and inference. The service's `/health` response includes an `expert_pool` field with the first GPU's resident head count, the number of heads on the host, the number of prefetch slots and the cumulative bytes copied.

## GPU memory and validation

Consider a single node with eight GPUs, SP8 and EP8. Each of the 36 MoE layers has 16 expert heads. Each GPU holds 2 heads per layer, or 72 in total. In the calibrated checkpoint, each head contains 408 MiB of compressed weights and scales plus 2.5 MiB of inverse scales. Each GPU holds about 28.86 GiB of experts and 17.94 GiB of other DiT weights. With all heads resident, the **static footprint is 46.80 GiB per GPU**.

Peak memory also includes communication buffers, workspace, activations, Qwen, VAEs and optional super-resolution. To reduce chunk sizes, lower `MAGI2_RR_CHUNK_MAX` and `MAGI2_RR_CHUNK_MAX_720P`. Their defaults are 32768 and 20480, respectively. The token count determines when the second limit applies.

During super-resolution, the runtime moves whole packed expert heads to host memory as needed. It restores as many as will fit when GPU memory becomes available. During the forward pass, the runtime transfers any remaining heads on demand, avoiding repeated disk reads and repacking. Check `expert_pool` and `resident_sr.int4` in `/health` and reserve enough host memory for the copies. High resolutions or long videos can still exhaust GPU memory.

W4A16 uses packed S4 shards directly. GPUs with compute capability 8.0 or higher can use Triton for grouped matrix multiplication. With the default `MAGI2_CUDA_TRITON=auto`, the runtime warns if compilation is unavailable and falls back to a PyTorch implementation that dequantizes each active expert. Set the variable to `1` to force the fast path or `0` for a reference run. This setting controls quantization. Sparse attention still uses the [official operators](SPARSE.md).

```bash
# This comparison covers W4A16 only. Switch activation precision first.
export MAGI2_RR_ACT_BITS=16
# On the target GPU, check the test output to confirm that test_triton_vs_torch ran.
MAGI2_CUDA_TRITON=1 python -B -m unittest -v cuda_rr.test_int4
MAGI2_ATTN=full MAGI2_CUDA_TRITON=1 MAGI2_SAMPLE_DIR=output/rr-fast \
  bash run.sh --quant int4 --prompt "A fox in snow." --resolution 256p --fps 12.5 --seconds 10 --seed 42
MAGI2_ATTN=full MAGI2_CUDA_TRITON=0 MAGI2_SAMPLE_DIR=output/rr-reference \
  bash run.sh --quant int4 --prompt "A fox in snow." --resolution 256p --fps 12.5 --seconds 10 --seed 42
```

**Scope of earlier comparisons**

Early W4A16 tests covered CPU tensors, weight layout, routing, dense quantization and host offloading. The A100 W4A4 tests described above used a different activation precision. When comparing results, record `layers.moe_format`, the weight revision, the GPU count and the super-resolution settings.

## Convert the original model (optional)

Run `python prepare_base.py --all` to prepare the full official BF16 model. If the target weights are missing, `bash example.sh --quant int4 --source quantize` automatically collects calibration data from BF16, converts the weights and continues to inference. To prepare only the weights, use `python prepare_quant.py --quant int4 --source quantize` or follow the manual steps below.

Use `$MAGI2_CKPT_ROOT/base` as the input and a separate new directory as the destination. Allow roughly 265 GiB at a minimum, plus space for temporary files. If conversion stops, rerun it with the same input and arguments to reuse completed shards.

```bash
export MAGI2_RR_DIR=/data/converted/magi2-int4-g64
export MAGI2_DEVICES=0,1,2,3
bash opt/quant/calibrate.sh --resolution 448x256 --fps 12.5 --seconds 10 --steps 0,5,10,15
bash convert_int4.sh --calibrated
bash run.sh --quant int4 --check
```

If you already have activation statistics, set `RR_CALIBRATION` and skip collection. Conversion runs on the CPU by default. Set `RR_DEVICE=cuda:0` to use one idle GPU. See [calibration and conversion](../tools/redroman/CALIBRATION.md) and the [pinned RedRoman/MAGI-2-INT4 revision](https://github.com/RedRoman/MAGI-2-INT4/tree/88c2559b1a4320e51fa6c5e2f0655c798dbc14ca).

This repository retains the [upstream notes and local changes](../opt/magi2_int4/MODIFICATIONS.md), [license](../opt/magi2_int4/LICENSE) and [notice](../opt/magi2_int4/NOTICE). It includes only code and checksum manifests. Model weights are distributed separately.
