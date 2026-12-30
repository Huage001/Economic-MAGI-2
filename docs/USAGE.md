# Video generation, early handoff, and super-resolution

**English** · [中文](USAGE_zh.md)

## Run the full pipeline in one command

From the repository root, set the paths as described in the [weights guide](WEIGHTS.md). `bash example.sh` and `bash run.sh` with no arguments run the same example. If you omit the device list, the example uses 8 devices. On the `main` branch, the example uses RedRoman G64 INT4 W4A4 and sets `MAGI2_RR_ACT_BITS=4` automatically. If you start the resident service separately or run `run.sh` with arguments, set `MAGI2_RR_ACT_BITS=4` explicitly before launch to enable INT4 activations.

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

By default, the example keeps LTX resident on 8 devices. On 1, 2, or 4 devices, it unloads MAGI before running LTX separately. Wan runs in separate stages by default. Set `MAGI2_RESIDENT_SR=0` to force separate stages. The launcher looks for quantized weights in the local directory first. If the default 4-bit model is missing, it downloads the files this branch needs from `hf://Huage001/Economic-MAGI-2/INT4-G64`. If you already have all the weights, run `MAGI2_SR_SOURCE=local bash example.sh --source local` to work offline.

To use the [calibrated NVFP4 checkpoint](NVFP4.md) with the `--aux` files, run `unset MAGI2_RR_ACT_BITS` to clear the G64-only setting, then run `bash example.sh --quant nvfp4`. The first run downloads from `hf://Huage001/Economic-MAGI-2/NVFP4`. Subsequent runs reuse the installed files. Add `--no-sr` for base generation only.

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

Once the service is running, you can call it on local port 8088 from the repository root. Use `--dry-run` to check the dimensions and frame count without invoking the model.

```bash
python3 generate.py --prompt "A fox in autumn woods, gentle wind and leaves." \
  --resolution 512p --fps 12.5 --seconds 10 --seed 42 \
  --sparse --teacache --sr
```

In the JSON response, `output_path` points to the final video and `wall_s` includes both stages and the time spent switching between them. With super-resolution enabled, `generation.output_path` points to the base video and `post` contains timing and loading details for super-resolution. The service saves jobs under `output/api_videos` by default.

| Option | Effect |
| --- | --- |
| `--quant int4` / `--quant nvfp4` / `--quant w8a8` / `--quant bf16` | Checks the precision of the resident model. If you omit this option, the client uses `MAGI2_QUANT` or follows the service configuration. [INT4](INT4.md), [NVFP4](NVFP4.md), [W8A8](W8A8.md), and BF16 can use 1, 2, 4, or 8 devices. Resident super-resolution is enabled by default on 8 devices. With fewer devices, set `MAGI2_RESIDENT_SR=1` or [run the stages separately](../sr/COLD.md). Restart the service to switch precision. |
| `--resolution` | 256p selects 448×256, 512p (the default) and its alias 540p select 896×512, and 720p selects 1280×720. You can also specify width and height directly, as in `656x368` or `368x656`. Both dimensions must be multiples of 16. Super-resolution requires at least 128 pixels per side. |
| `--fps 12.5` | The default. LTX applies 2× spatial and 2× temporal upsampling. For a 10-second input with 125 frames, LTX interpolates between adjacent frames to produce 249 frames at 25 fps. The video track lasts 9.96 seconds and the audio track lasts 10 seconds. |
| `--fps 25` | Super-resolution increases only the spatial resolution and keeps the frame rate at 25 fps. A 10-second output has 250 frames. The last frame follows the same rule as in base generation. |
| `--sparse` / `--no-sparse` | Applies only to MAGI. When enabled, MAGI uses Spark for the first 4 steps and Block-Sparse attention from step 5 onward. With early handoff, it stops at the specified step. Disabling this option forces full attention. If you omit both flags, MAGI selects the attention mode by token count. |
| `--teacache` / `--no-teacache` | Controls whether MAGI skips denoising steps. The client enables TeaCache by default with a threshold of 0.25. MAGI can reuse cached results for at most 1 step in a row. See `generation.timings.skipped_steps` for the steps actually skipped. |
| `--export-latent` | Generates only the base video and the Wan latent. You can combine it with `--sr-start`. Super-resolution does not run automatically. This option is mutually exclusive with `--sr`, `--no-sr`, and `--sr-backend`. See [standalone post-processing](../sr/COLD.md). |
| `--sr` / `--no-sr` | Off by default. Enabling it automatically exports the Wan latent, runs latent mapping and super-resolution, and muxes the audio and video. Disabling it saves only the base video at the input frame rate. |
| `--sr-backend ltx` / `--sr-backend wan21` | Selecting a backend automatically enables super-resolution. Using `--sr` alone keeps LTX as the default. Wan 2.1 upscales only the spatial dimensions, preserving the original frame count, frame rate, and audio track. |
| `--sr-scale 2` / `--sr-scale 4` | Defaults to 2×. Only Wan 2.1 supports 4×. It feeds the high-resolution latent from the first pass directly into the second and decodes to RGB only once at the end. |
| `--ltx-noise 0.6` | Sets the LTX video noise strength from 0 to 1. The default for two steps is 0.725. Higher values increase the proportion of added noise. |
| `--ltx-steps 2` | Sets the number of LTX denoising steps. The default is 2. The resident service accepts integers from 0 to 2048. |
| `--sr-start 75%` | Defaults to 100%. You can also write 75% as `0.75` or `75`. The value must be greater than 0. The value 1 without a percent sign runs the full schedule. To request 1%, include the percent sign. Values below 100% require super-resolution or latent export. MAGI rounds the resulting step count up. |
| `--seconds` / `--seed` | The defaults are 10 seconds and seed 42. The API accepts durations from 0.5 to 20 seconds. The VAE temporal stride constrains the frame count. Use the preview command to check it. |

```bash
# Custom dimensions, 25 fps, full attention and no step skipping in MAGI, 2× spatial upscaling
python3 generate.py --prompt "A kingfisher crossing a quiet lake." \
  --resolution 656x368 --fps 25 --seconds 10 --no-sparse --no-teacache --sr

# Generate only the base video
python3 generate.py --prompt "Clouds above a meadow." \
  --resolution 256p --fps 12.5 --seconds 10 --no-sparse --teacache --no-sr
```

## Choose a super-resolution model and settings

The commands below share the same base settings. Each generates a new video. Add `--dry-run` to preview the output dimensions, frame count, and LTX sigma schedule (`ltx_sigmas`) offline. Both backends support `--sr-start 75%`. The `--sr-start` option controls only the MAGI handoff step. The `--ltx-steps` option controls only LTX denoising after handoff.

```bash
base=(--prompt "A fox in autumn woods." --resolution 256p --seconds 10 --fps 12.5)
python3 generate.py "${base[@]}" --sr-backend wan21 --sr-scale 2
python3 generate.py "${base[@]}" --sr-backend wan21 --sr-scale 4
python3 generate.py "${base[@]}" --sr-backend ltx --ltx-noise 0.6 --ltx-steps 2
python3 generate.py "${base[@]}" --sr --ltx-steps 0
```

LTX initializes the video as `(1 - sigma) * upsampled_video + sigma * gaussian_noise`. If you omit `--ltx-noise`, the initial noise strength is the first sigma in the selected schedule.

| `--ltx-steps` | Video sigma schedule |
| --- | --- |
| 1 | `0.421875 → 0` |
| 2 (default) | `0.725 → 0.421875 → 0` |
| 3 (original) | `0.909375 → 0.725 → 0.421875 → 0` |
| 4 to 2048 | LTX linearly interpolates the original three-step schedule by step index. |

Setting `--ltx-noise` explicitly scales the selected schedule proportionally. At a strength of 1, the initial video consists entirely of noise. Inputs at 12.5 fps require the 2× temporal upsampler. The LTX 2.5 and 2.3 weights for this upsampler have the same SHA-256 hash, so you can use either file. See [super-resolution assets](SR_ASSETS.md) for paths.

Specifying either `--ltx-noise 0` or `--ltx-steps 0` on its own skips noise injection and the DiT. Spatial and temporal upsampling, decoding, and muxing with the original audio still run. There is no audio forward pass in this mode. You cannot set one option to zero and explicitly give the other a positive value. With all other settings, the audio participates in every joint forward pass without added noise. Check `post` and the job directory’s `result.json` for the effective values. These settings apply per request and require no restart. Wan keeps the original frame rate and does not accept LTX noise or step options.

## Predict the clean sample for early handoff

`--sr-start 75%` runs the first 12 steps of the original 16-step schedule. Step 12 uses the input state from the original schedule and a fresh velocity prediction from the model at that step. Video and audio each use their own shifted noise time to compute `x0 = x_t - t * v`. Image-to-video generation retains the first-frame constraint. TeaCache can still reuse intermediate results, but the model always runs at the handoff step. The exported base video, audio, and super-resolution input all come from the same prediction. `generation.timings` records `base_steps`, `scheduled_steps`, `x0_predicted`, `last_video_t`, and `last_audio_t`. At 100%, MAGI keeps the original update rule. Early handoff can reduce detail or affect motion and audio quality. The end-to-end speedup may differ from the reduction in step count.

```bash
python3 generate.py --prompt "A fox in autumn woods, gentle wind and leaves." \
  --resolution 256p --fps 12.5 --seconds 10 --seed 42 \
  --teacache --sr-backend wan21 --sr-scale 2 --sr-start 75%
```

The example produces 125 frames at 896×512 and 12.5 fps. Switching to `--sr-scale 4` increases the resolution to 1792×1024. With the same base settings, `--sr-backend ltx --sr-start 75%` produces 249 frames at 896×512 and 25 fps.

The supported dimensions depend on available HBM, clip duration, and model capabilities. `--dry-run` checks only shapes and timing. Resolutions beyond the presets, longer clips, or higher frame rates can exhaust device memory. LTX pads the right and bottom edges to a 32-pixel grid. Wan 2.1 pads symmetrically to align the tiles. Both backends crop the output to the dimensions implied by the requested scale factor.

## HTTP API and service

`GET /health` reports `chain_version=1`, the available `sr_backends`, early handoff support (`sr_start`), LTX defaults and ranges (`ltx_controls`), queue status, device memory, and the status of resident models. The raw HTTP API keeps the two stages separate. The `enable_sr` field controls the export of intermediate files. When calling the API directly, wait for the job to complete and use the returned `job_dir` to run the second stage. Use the client above to run both stages automatically. The example below uses 8 devices. Set `--workers` to match the service’s `world_size` or omit it to let the resident service use its current device group.

```bash
curl -fsS http://127.0.0.1:8088/health
curl -fsS http://127.0.0.1:8088/v1/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A fox in autumn woods.","resolution":"464x272","fps":25,"seconds":10,"seed":42,"sparse_attention":true,"teacache":false,"enable_sr":true,"sr_start":0.75}'
# Set job_dir to the job directory returned in the previous response
bash sr/run_sr.sh post --job "$job_dir" --workers 8
# To customize LTX, replace the previous command with the one below. Each job directory holds one LTX output.
# bash sr/run_sr.sh post --job "$job_dir" --workers 8 --backend ltx --ltx-noise 0.6 --ltx-steps 2
# Run either command below, or run both separately on the same export
bash sr/run_sr.sh post --job "$job_dir" --workers 8 --backend wan21 --scale 2
bash sr/run_sr.sh post --job "$job_dir" --workers 8 --backend wan21 --scale 4
```

LTX writes `sample_000.x2.mp4`. Wan 2.1 writes `sample_000.wan21.x2.mp4` or `sample_000.wan21.x4.mp4`. Each mode saves its own timing data. Repeating the same mode in the same directory leaves existing results intact. The `sr_start` setting takes effect during generation. Post-processing cannot change the number of denoising steps used for an existing export.

## Wan FlashVSR self-attention

The [self-attention adapter](../sr/vendor/flash/wan_sr/attention.py) uses the 2 × 8 × 8 window mask from `wan_flashvsr_after_mapper_bsa_20261229`. The service defaults to [MIT Han Lab Block-Sparse-Attention](SPARSE.md#block-sparse-attention-integration) and preserves FlashVSR’s dynamic per-head top-K selection, local windows, and streaming KV cache. The adapter zeros out the outputs of fully masked query rows after computation. MAGI’s `--sparse` and `--no-sparse` flags and LTX’s 20% retention rate have no effect on Wan. Cross-attention with fixed text conditioning and audio processing follow the original pipeline.

Set `FLASHVSR_ATTN` **when starting the service**. Restart a running service to switch modes. Setting this variable only for `generate.py` or `post` has no effect on the resident process. Keep your existing quantization, device, and asset directory settings.

```bash
FLASHVSR_ATTN=bsa bash opt/serve_magi2.sh start
# Wait for /health to report readiness before submitting a request. You can also set --sr-scale to 4.
python generate.py --prompt "A fox in autumn woods." --resolution 256p \
  --seconds 10 --fps 12.5 --sr-backend wan21 --sr-scale 2
```

| Mode | Behavior |
| --- | --- |
| `bsa` (service default) | Runs the block-sparse operator directly and reports an error if a preflight check fails. On CUDA it uses FP16 or BF16 with the official extension pinned in [requirements-sparse.txt](../requirements-sparse.txt). |
| `dense` | Expands the same mask using chunked SDPA for comparison. `MASK_Q_BLOCKS` controls how many query blocks to process at a time and defaults to 12. |
| `auto` | Prefers BSA and can fall back if a device, shape, or library loading check fails. Operator execution failures and out-of-memory errors stop the run immediately. |

In the job directory, check `result.wan21.x2.json` or `result.wan21.x4.json`. For each stage, `stages[].attention_calls` totals successful `bsa` and `dense` calls across all devices. The 4× path first produces a 2× latent, then upscales it again and decodes it. Each stage has its own counts. When comparing modes, keep the input, seed, and tile grid fixed and use separate output directories.

In a CUDA environment with the official extension installed, run `LTX_TEST_CUDA=cuda:0 PYTHONPATH=opt:sr python -m unittest sr.test_official_bsa` to test cached KV, fully masked rows, and numerical results from both backends. This branch has no references to Ascend shared libraries.

## Resource use and timing

- On 8 devices, MAGI uses SP8 and MoE sharding. The example defaults to G64 INT4 W4A4 and also offers the original BF16 weights, dynamic INT8, or [NVFP4](NVFP4.md). On the A100, NVFP4 uses the reference implementation and native INT4 uses SM80 instructions. The 8-device LTX service uses resident W8A8 weights with TP8, block-sparse attention with 20% retention, and two joint refinement steps. The audio participates in the joint forward passes without added noise or updates. The final audio track is encoded from the original PCM to AAC.
- The Wan 2.1 backend is adapted from `magi_rr_flash_grid_20261229/code/grid.py`. It reuses the resident UniLatent source encoder to map 48-channel Wan 2.2 latents to 16-channel Wan 2.1 latents. FlashVSR uses a fixed `posi_prompt.pth` and crops noise patches from a global noise field generated with seed 0. It blends the results in overlapping windows. The original audio bypasses FlashVSR and is muxed directly into the output. Each device loads the model on first use. Between jobs, the DiT parameters stay in host memory and LTX remains resident. The processes divide the spatial tiles among themselves. Small images may have fewer tiles than devices. Tiling and mapping windows adapt to the input shape, so results may differ from those of the original script with its fixed grid.
- Wan 2.1 can use the resident service or [standalone post-processing](../sr/COLD.md). Higher resolutions, longer videos, and 4× upscaling all require more temporary disk space.
- At startup, the resident W8A8 service pins host memory for restoring experts. The extra host memory required depends on how many expert heads remain resident on each device. To disable this preallocation, set `MAGI2_PREPIN_RESTORE=0` before startup. Expert restoration runs concurrently with muxing. The `post.wall_s` value already includes `post.restore_max_s`. The `post.after_mux_s` value includes wait time and final coordination across devices. The `generation.timings.moe_transfer_wait` metric counts only events where the primary device’s compute stream waits for expert transfers.

INT4 [offloads and restores entire expert heads](INT4.md). For large requests, W8A8 checks the minimum free memory across all devices. For a 10-second video at 1280×720 and 12.5 fps on 8 devices, the target before generation is 15.5 GiB. For longer sequences, the target increases with the video token count. If memory falls short, W8A8 moves some experts to the existing streaming prefetch queue and keeps the prepared host buffers. If free memory still falls short of the target, the request returns an error before generation. This check cannot guarantee that every configuration will run.
