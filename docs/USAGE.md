# Ascend950 inference guide

**English** · [中文](USAGE_zh.md)

## Run the full pipeline in one command

From the repository root, set the paths as described in the [weights guide](WEIGHTS.md). `bash example.sh` and `bash run.sh` with no arguments run the same example. If you omit the device list, the example uses 4 devices. On the 950DT, it uses MXFP4.

By default, MAGI generates a 10-second base video at 896×512 and 12.5 fps. LTX applies 2× spatial and 2× temporal upsampling, producing 249 frames at 1792×1024 and 25 fps. The default LTX refinement uses two steps with the video sigma schedule `0.725 → 0.421875 → 0`. The audio participates in the joint forward passes without added noise. The final video is muxed with the original audio track.

```bash
source env.sh
# Preview offline without loading weights
bash example.sh --dry-run
# Prepare the text encoder and VAE before the first run
python prepare_base.py --aux
# Run the default job and stop any service it started when the job finishes
bash example.sh
# Alternatively, select the devices and super-resolution backend
bash example.sh --devices 0,1 --sr-backend wan21 --sr-scale 2
```

By default, the example keeps LTX resident on 1, 2, 4, or 8 devices. Wan runs in separate stages by default. Set `MAGI2_RESIDENT_SR=0` to force separate stages. The launcher looks for quantized weights in the local directory first. If the default 4-bit model is missing, it downloads the files this branch needs from `hf://Huage001/Economic-MAGI-2/MXFP4`. If you already have all the weights, run `MAGI2_SR_SOURCE=local bash example.sh --source local` to work offline.

For BF16 inference, dynamic INT8, or local 4-bit quantization, first run `python prepare_base.py --all` to prepare the original BF16 model and auxiliary models. Use `--quant w8a8` for dynamic INT8 or `--source quantize` for 4-bit conversion. See the [quantization recipes](QUANT_RECIPES.md) and [super-resolution assets](SR_ASSETS.md).

With arguments, `bash run.sh` uses the base video generation entry point, as in `bash run.sh --quant w8a8 --prompt "A fox in snow." --resolution 512p --fps 12.5 --seconds 10`. If the resident service is already running, submit requests with `generate.py`. The client generates only the base video by default. Add `--sr` to enable LTX, or use `--export-latent` to also save the Wan latent for [standalone post-processing](../sr/COLD.md).

### Use the original BF16 weights

Once you have the full checkpoint, choose one command below and run it on idle devices. `--quant bf16` selects the precision for MAGI. The LTX super-resolution DiT still uses INT8.

```bash
# Run the full example with LTX super-resolution by default
bash example.sh --quant bf16

# Generate only the MAGI base video
bash run.sh --quant bf16 --prompt "A fox in snow." --resolution 512p --fps 12.5 --seconds 10
```

In BF16 mode, MAGI keeps expert weights in host memory by default and streams them to the devices one head at a time. This requires substantial host RAM and transfer bandwidth. If MAGI and the SR model cannot fit in device memory together, use `MAGI2_RESIDENT_SR=0 bash example.sh --quant bf16` to run them in separate stages.

## Use the resident service

Start a BF16 service with `MAGI2_QUANT=bf16 bash opt/serve_magi2.sh start`. To switch a running service, use `MAGI2_QUANT=bf16 bash opt/serve_magi2.sh restart`. Once `/health` reports `bf16` in the `quant` field, run `python generate.py --quant bf16 --prompt "A fox in snow."`. The client checks the loaded precision and skips the generation request if it differs.

Run `source env.sh`. The client reads `world_size` from `/health` and sends post-processing to the same group of processes. Each checkout manages one service. By default, the service writes logs to `logs/magi2_api.log` and saves jobs in `output/api_videos/<job_id>/`. The client and service must both have access to the same job directory and local socket.

### Devices and model selection

```bash
export MAGI2_DEVICES=0,1,2,3       # Also accepts "0", "0,1", or "0,1,2,3,4,5,6,7"
export MAGI2_API_PORT=8088
export MAGI2_QUANT=mxfp4           # Alternatives include int8 and bf16
export MAGI2_RESIDENT_SR=1          # Set to 0 if you only need the base video
bash opt/serve_magi2.sh start
curl -fsS "http://127.0.0.1:$MAGI2_API_PORT/health"
```

The `start` command prepares the weights for the selected precision and starts the service in the background. Use `logs` to monitor progress and `status` to check service status. Both `stop` and `restart` check for queued or running jobs. Restart the service after changing the device count or precision. To run the base model once, make sure the selected devices are idle and run the following command.

```bash
MAGI2_DEVICES=0,1 bash run.sh --quant int8 --prompt "A fox walks in the snow." \
  --resolution 448x256 --fps 12.5 --seconds 2 --seed 42
```

`run.sh --plan` only reads the arguments. Use `--check` to verify existing models and runtime dependencies. Normal runs support `--prompt-file`, `--image`, `--reference-groups`, and `--samples`. See `bash run.sh --help` for details. The service and one-off inference runs share the same [Ascend950 settings](../opt/a5_env.sh).

The table shows the default MXFP4 configuration. In BF16 mode, Qwen defaults to `stream` on 1 or 2 devices and `pp_bf16` on 4 or 8. The Rust chunk size limits apply only to MXFP4.

| Devices | Qwen pipeline parallelism | Heads per MoE layer per device | Rust chunk size limit | Resident LTX |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 16 | 20480 | TP1 |
| 2 | 2 | 8 | 24576 | TP2 |
| 4 | 4 | 4 | 24576 | TP4 |
| 8 | 8 | 2 | 39000 | TP8 |

MAGI uses sequence parallelism. By default, full attention keeps Q local and uses a combined KV All-Gather, preserving GQA and the boundaries between modalities. Pass `attn_sp=ulysses` for comparison. Sparse attention uses a Ulysses exchange across heads. MoE partitions heads independently, with 256 experts per head. When device memory is tight, MAGI streams experts from the host one head at a time. Super-resolution temporarily offloads MAGI experts as needed and restores them within the memory budget.

## Request parameters

```bash
p="A red fox walks through fresh snow among pine trees."
python generate.py --prompt "$p" --resolution 512p --fps 12.5 --seconds 10 \
  --seed 42 --sparse --teacache --sr-backend ltx --sr-start 75%
python generate.py --prompt "$p" --resolution 448x256 --fps 25 --seconds 2 \
  --no-sparse --no-teacache --sr-backend ltx --ltx-noise 0.4 --ltx-steps 1
python generate.py --prompt "$p" --resolution 256p --fps 12.5 --seconds 10 \
  --sr-backend wan21 --sr-scale 4 --sr-start 100% --dry-run
```

| Parameter | Behavior |
| --- | --- |
| `--resolution` | `256p` selects 448×256, `512p` and `540p` select 896×512, and `720p` selects 1280×720. For custom dimensions in `WIDTHxHEIGHT` format, both dimensions must be multiples of 16. Super-resolution requires at least 128 pixels per side. |
| `--fps`, `--seconds` | Choose 12.5 or 25 fps and a duration of 0.5 to 20 seconds. The frame count is rounded to match the VAE temporal stride. Use `--dry-run` to preview the frame count and dimensions without allocating device memory. Long videos and high resolutions may still exhaust device memory. |
| `--sparse`, `--no-sparse` | Force hybrid sparse attention or full attention. If you omit both flags, MAGI uses full attention for fewer than 14337 video tokens. For longer inputs, it uses Spark-H3 (R=0) for the first 4 steps and BSA for the last 12 steps. Both phases default to 10% retention. |
| `--teacache`, `--no-teacache` | Enabled by default with a threshold of 0.25. TeaCache can skip at most 1 step in a row and applies only to base generation. |
| `--sr-start` | Defaults to 100%. MAGI rounds the step count up. The values `75%`, `75`, and `0.75` all select 12 of the 16 steps. At early handoff, MAGI uses the velocity from the last executed step to predict the clean sample x₀ before passing it on. Early handoff requires super-resolution or latent export. |
| `--no-sr`, `--sr` | By default, the client generates only the base video. Using `--sr` is equivalent to selecting `--sr-backend ltx`. |
| `--export-latent` | Saves only the base video and the Wan latent. You can combine it with `--sr-start`. It is mutually exclusive with `--sr`, `--no-sr`, and `--sr-backend`. |
| `--sr-backend ltx` | Applies 2× spatial upsampling. For 12.5 fps input, LTX also applies 2× temporal upsampling. For 25 fps input, it preserves the frame count. The service reuses fixed text conditioning and the resident INT8 LTX model. Block-sparse video attention defaults to 20% retention. Audio participates in the refinement passes without added noise. The output uses the original audio track. |
| `--ltx-noise`, `--ltx-steps` | The defaults are 0.725 and 2, respectively. Noise strength must be in [0,1]. Setting either option to 0 on its own skips the DiT and runs only upsampling and decoding. You cannot set one option to zero and explicitly give the other a positive value. |
| `--sr-backend wan21 --sr-scale 2` | Wan 2.1 FlashVSR supports 2× or 4× upscaling and preserves the original frame rate, frame count, and audio track. Before startup, set `FLASHVSR_ATTN=auto`, `bsa`, or `dense`. Standalone runs default to `bsa` and require native 128×128 BSA on the 950. The resident service defaults to `auto`. |

LTX initializes the video as `(1 - sigma) * upsampled_video + sigma * gaussian_noise`. If you omit `--ltx-noise`, the initial noise strength is the first sigma in the selected schedule.

| `--ltx-steps` | Video sigma schedule |
| --- | --- |
| 1 | `0.421875 → 0` |
| 2 (default) | `0.725 → 0.421875 → 0` |
| 3 (original) | `0.909375 → 0.725 → 0.421875 → 0` |
| 4 to 2048 | LTX linearly interpolates the original three-step schedule by step index. |

Setting `--ltx-noise` explicitly scales the selected schedule proportionally. At a strength of 1, the initial video consists entirely of noise. Inputs at 12.5 fps require the 2× temporal upsampler. The LTX 2.5 and 2.3 weights for this upsampler have the same SHA-256 hash, so you can use either file. See [super-resolution assets](SR_ASSETS.md) for paths.

A 10-second base video at 12.5 fps contains 125 frames. LTX produces 249 frames. In the client’s JSON output, `output_path` points to the final video and `generation.output_path` points to the base video. The `wall_s` value includes time spent on the request and post-processing. The service lists available models in `sr_backends`. To run Wan through the resident super-resolution service, prepare the 5 FlashVSR files in addition to the LTX weights. Standalone Wan runs do not require LTX. See the [instructions for running the stages separately](../sr/COLD.md).

## Run the stages separately over HTTP

Setting `enable_sr` tells the service to export `sample_000.wan.safetensors` alongside the base video. The base generation endpoint does not start the second stage automatically. This example assumes a 4-device service. For other device counts, set `--workers` to the actual number of ranks.

```bash
result=$(curl -fsS "http://127.0.0.1:${MAGI2_API_PORT:-8088}/v1/videos/generations" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A fox in autumn woods.","resolution":"512p","fps":12.5,"seconds":10,"seed":42,"enable_sr":true,"sr_start":0.75,"sparse_attention":true,"teacache":true}')
job=$(python -c 'import json,sys; print(json.load(sys.stdin)["job_dir"])' <<<"$result")
bash sr/run_sr.sh post --job "$job" --workers 4 --backend ltx --ltx-noise 0.6 --ltx-steps 2
# To run Wan on the same export, prepare all FlashVSR weights first
bash sr/run_sr.sh post --job "$job" --workers 4 --backend wan21 --scale 2
```

By default, the service listens on localhost. It has no built-in authentication. For access from another machine, use SSH local port forwarding. Post-processing must still run on the service host.
