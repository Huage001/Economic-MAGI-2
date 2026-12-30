# Calibrated RedRoman G64 W4A16

**English** · [中文](INT4_zh.md)

Use `--quant int4` to select RedRoman expert weights. Each group of 64 values shares one scale. Expert activations use FP16, and supported dense projections use dynamic W8A8 by default. The calibrated checkpoint uses `rank=0`, `smooth=true`, `smooth_alpha=0.5` and `mse_fit=true`. The new and legacy checkpoints may produce different results.

## Weight sources

Follow the [setup and weights guide](WEIGHTS.md) to prepare Qwen and the auxiliary audio and video models. Choose one of the following three options and run the commands from the repository root.

- If you already have calibrated weights, set `MAGI2_RR_DIR` to their local directory.
- To download calibrated G64 weights from the default [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64) folder, reserve about 265 GiB plus temporary space and run `bash convert_int4.sh --download`. You can set `MAGI2_INT4_REVISION` to select a revision. If the download stops, rerun the same command to resume.
- To calibrate the model yourself, run `python prepare_base.py --all` to prepare all the official BF16 shards. Run `bash opt/quant/calibrate.sh --seconds 10` followed by `bash convert_int4.sh --calibrated`. The scripts are based on [RedRoman/MAGI-2-INT4](https://github.com/RedRoman/MAGI-2-INT4). See the [calibration guide](../tools/redroman/CALIBRATION.md) for details on the calibration corpus, device selection, statistics format, MSE fitting and resuming interrupted runs.

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_RR_DIR=/data/MAGI-2/ckpt/int4-g64
export MAGI2_QUANT=int4
export MAGI2_DEVICES=0,1
source env.sh
python prepare_base.py --aux
python prepare_quant.py --quant int4 --source download --url hf://Huage001/Economic-MAGI-2/INT4-G64
bash run.sh --quant int4 --check
```

Point `MAGI2_RR_DIR` at the directory containing `magi2_int4.json` and `model.safetensors.index.json`. If you omit it, the launcher checks `$MAGI2_CKPT_ROOT/int4-g64` first, then looks for the newer directories alongside `MAGI2_ASSETS`. It checks the legacy `int4` and `MAGI-2-INT4-RedRoman/base` locations last. If multiple versions are installed, set the path explicitly and check the `smooth` field in `magi2_int4.json`.

The preflight check verifies the full shard layout, auxiliary files and device count configuration. To compare the weights against the upstream hash manifest as well, run `python -m ascend_rr.check --root "$MAGI2_RR_DIR" --hashes`.

## Devices and loading strategy

| NPUs | Example MAGI2_DEVICES | MoE heads per layer per NPU | Engine selected automatically for calibrated weights | Text encoding |
| ---: | --- | ---: | --- | --- |
| 8 | `0,1,2,3,4,5,6,7` | 2 | `w4a16` | pp_w8a8 |
| 4 | `0,1,2,3` | 4 | `w4a16_nz` | pp_w8a8 |
| 2 | `0,1` | 8 | `w4a16_nz` | stream |
| 1 | `0` | 16 | `w4a16_nz` | stream |

- With eight NPUs, the default engine computes directly on packed INT4 weights. With 1, 2 or 4 NPUs, it offloads Qwen and sizes the expert pool to fit the remaining device memory. It keeps some compressed weights in pinned host memory, transfers them asynchronously and uses Ascend C to unpack them into double-buffered FP16 FRACTAL_NZ slots. The first request includes this initialization time. The process group holds 576 heads across 36 layers. Smaller configurations require hundreds of GiB of free host memory.
- Both projections apply the inverse scale for the expert selected by routing. The inverse scale vectors stay in device memory, indexed by layer and expert head, so they stay aligned with the correct head as temporary slots are reused. The input stays in BF16 before Gate/Up and FP16 before Down. The runtime applies the inverse scales in FP32 and casts the scaled inputs to FP16.
- With `smooth=true`, the default is `MAGI2_RR_INV=ascendc`. The operator compiles automatically at first launch. A file lock coordinates builds when processes share a code directory. See the [operator guide](../opt/g64_invop/README.md) for manual builds and verification. For a reference run with `w4a16` on eight NPUs, set `MAGI2_RR_INV=torch`. The legacy `rust_w4a16_nz` engine lacks per-expert input scaling and only supports older uncalibrated weights without rotation.
- Automatic chunking for calibrated weights defaults to a limit of 32768 tokens, or 16384 on one or two NPUs. Sequences longer than 65536 tokens use `MAGI2_RR_CHUNK_MAX_720P=12288`. The runtime divides the tokens evenly across the resulting chunks. Each token goes to 8 experts, so raising the limit increases temporary memory use. For long sequences, the runtime also splits local projections, reordering and attention into chunks.
- `MAGI2_RR_RESERVE_GIB` reserves device memory outside the streaming expert pool for activations and other allocations. The defaults are 40, 30 and 20 GiB for 1, 2 and 4 NPUs, respectively. Whether a run fits also depends on available HBM, input dimensions, duration and other processes.

## Generation and super-resolution

By default, `bash example.sh` and `bash run.sh` without arguments use G64 W4A16 to generate a 10-second 512p base video at 12.5 fps, then run two steps of LTX super-resolution. If the weights are missing, `bash example.sh --source quantize` runs calibration and conversion first. The following `run.sh` command uses the device and path settings above and generates only the base video.

```bash
bash run.sh --quant int4 --prompt "A fox in autumn woods." \
  --resolution 512p --fps 12.5 --seconds 10 --seed 42
```

The resident API service can reuse the loaded weights and export the inputs for post-processing.

```bash
export MAGI2_RESIDENT_SR=0
bash opt/serve_magi2.sh start
# Wait for the service to be ready.
curl -fsS http://127.0.0.1:8088/health
python generate.py --quant int4 --prompt "A fox in autumn woods." \
  --resolution 512p --seconds 10 --fps 12.5 --sparse --teacache --export-latent
```

With 1, 2, 4 or 8 NPUs, follow the [staged workflow](../sr/COLD.md) to run Wan and LTX in sequence on idle devices using the same `sample_000.wan.safetensors` file. To reuse the original devices, wait until the service has no active requests, then run `bash opt/serve_magi2.sh stop`.

With eight NPUs, you can also start the service with `MAGI2_RESIDENT_SR=1` and choose a backend as described in the [client guide](USAGE.md). Restart the service whenever you change the weights, device count or residency mode. The client's `--quant` option guards against accidentally using a different model already loaded by the service.
