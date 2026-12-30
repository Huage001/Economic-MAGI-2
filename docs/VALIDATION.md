# Ascend 950DT validation results

**English** · [中文](VALIDATION_zh.md)

## Calibration used for the MXFP4 checkpoint

The original converter, `opt/quant/quantize_magi2_4bit.py`, supported several recipes. Its default arguments alone cannot identify the recipe used to produce a checkpoint. The checks below examine the actual files. This branch implements conversion and calibration in [quantize_mxfp4.py](../opt/quant/quantize_mxfp4.py) and [collect_calib_amax.py](../opt/quant/collect_calib_amax.py).

1. The original deployment recorded three prompts in `logs/calib_amax.log`, with four denoising steps sampled per prompt. The activation peak file contained 72 tensors and predated the MXFP4 expert shards. The entry in `logs/quantize_4bit.log` was `mx_smooth=(gu:head025, dn:none)`.
2. The format in `mxfp4_manifest.json` was `magi2-mxfp4-h32-g32-v1`, with `smooth_gu=head025` and `smooth_dn=none`. Inspection of every shard header confirmed that all 576 Gate/Up shards contained a non-identity `inv` and all 576 Down shards omitted `inv`.
3. The comparison used the first 256 experts of `block.layers.2.mlp.moe_mlp.W_gate_up` from the original BF16 weights and the existing `experts-001-000000.safetensors`. Both conversions used the same H32 transform, MX format and grouping. The table measures differences in stored bytes or elements. It does not measure video error.

| Comparison | `qw` differing / total bytes | `sw` differing / total bytes | `inv` differing BF16 elements |
| --- | ---: | ---: | ---: |
| No smoothing (`none`) | 245,076,467 / 268,435,456 | 16,777,216 / 16,777,216 | No `inv` generated |
| Original statistics + `head025` | 0 / 268,435,456 | 0 / 16,777,216 | 0 / 512 |

A separate test simulated an interruption in an isolated directory. The startup preparation step reused the remaining shards and rebuilt Gate/Up and Down for the first head of layer 2. The index and manifest matched the originals. Every tensor in both shards matched element by element. This test did not recollect all activation statistics or rebuild all 1,152 shards. Loading an existing checkpoint and running dynamic INT8 both work without calibration data.

## Ascend950 branch regression tests

The runs used 4 devices, a dedicated port, all 40 layers and a resident TP4 LTX model. Each used the prompt `A red fox walks through fresh snow among pine trees.` and seed 42. Client `wall_s` includes the request, decoding, audio/video muxing and any selected super-resolution. It excludes initial model startup. The short clips check configuration and are unsuitable for direct quantization speed comparisons.

| MXFP4 configuration | Base video | Upscaled video | Time |
| --- | --- | --- | ---: |
| Full attention warmup with TeaCache | 448×256, 25 frames, 12.5 fps | Off | 11.373 s |
| 10 seconds, sparse attention and TeaCache, all 16 steps | 896×512, 125 frames, 12.5 fps | 1792×1024, 249 frames, 25 fps | 77.451 s |
| Custom dimensions, sparse attention and TeaCache off, 75% handoff, noise 0.4, 1 LTX step | 448×256, 50 frames, 25 fps | 896×512, 50 frames, 25 fps | 9.282 s |

The third run recorded `base_steps=12` and `x0_predicted=true`. The MP4 checks covered frame count, dimensions, frame rate and audio tracks. For the 10-second sample, both the original deployment and this branch skipped steps 6, 8 and 10. The output files differed at the byte level. Using the original 4-device run as the reference, sampling every 4 frames and computing aggregate PSNR on decoded RGB8 gave about 28.10 dB for the base video and 24.97 dB after upscaling. These numbers describe the difference on this rerun only. They do not establish subjective quality.

A separate test of the final launcher used devices 4 through 7, the 40-layer Rust MXFP4 implementation and resident TP4 LTX. It ran 448×256 for 2 seconds at 12.5 fps with sparse attention and TeaCache enabled, a 75% handoff and 1 LTX step. The first request took 13.794 seconds and produced 49 frames at 896×512 and 25 fps with one audio track.

## Wan 2.1 FlashVSR benchmarks for 10-second videos

The 40-layer Rust MXFP4-H32 runs used 4 Ascend 950DT devices with the same fox prompt and seed 42. All 5 files passed SHA-256 checks against the [manifest](../sr/vendor/flash/weights.sha256). Every video lasted 10 seconds. Base generation explicitly enabled `--sparse --teacache`, and super-resolution used `FLASHVSR_ATTN=bsa`.

| Input | Handoff | Output | Frame rate and count | Base generation | Wan upscaling | Wan BSA calls |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 448×256 | 16/16 | ×2 → 896×512 | 12.5 fps, 125 frames | 15.215 s | 3.742 s | 840 |
| 448×256 | 16/16 | ×4 → 1792×1024 | 12.5 fps, 125 frames | Same input | 8.791 s | 2,520 |
| 896×512 | 16/16 | ×2 → 1792×1024 | 12.5 fps, 125 frames | 48.863 s | 8.450 s | 1,680 |
| 896×512 | 16/16 | ×4 → 3584×2048 | 12.5 fps, 125 frames | Same input | 32.140 s | 7,980 |
| 1280×720 | 16/16 | ×2 → 2560×1440 | 12.5 fps, 125 frames | 115.004 s | 17.305 s | 3,360 |
| 1280×720 | 16/16 | ×4 → 5120×2880 | 12.5 fps, 125 frames | Same input | 80.810 s | 19,740 |
| 448×256 | 12/16 | ×4 → 1792×1024 | 25 fps, 250 frames | 18.312 s | 15.808 s | 5,400 |

Base time is `timings.total_s` from `job.json`. Super-resolution time is `wall_s` from `result.wan21.x{2,4}.json` and includes mapping, model activation, tiled inference, offloading and muxing. Both exclude service startup and client wait time. The runs reused cached text conditioning and loaded Wan weights. Each ×2 and ×4 pair shared one export. Every ×4 run started from the low-resolution latent and ran both stages again. Each entry is a single measurement.

Wan distributes spatial tiles across devices, with one model replica per device. The first stage used only two tiles at 448×256 and four at 896×512. Every request recorded `loads_by_rank` of `[1,1,1,1]`. The DiT returned to host memory between requests. There was no fallback to dense attention. The BSA call counts do not indicate sparsity.

For 720p ×4, the two stages processed 8 and 39 tiles in 5.208 and 36.732 seconds, respectively. Stitching, encoding and muxing the 5120×2880 output took 35.482 seconds in total, about 44% of this super-resolution run. Activating Wan from host memory took 0.311 seconds.

Frame-by-frame decoding verified dimensions, frame counts, frame intervals and visual changes. Every upscaling job had an input PCM hash matching the original export. Output AAC decoded to 44.1 kHz stereo with 441,000 samples per channel. Wan only increases spatial resolution.

The 25 fps request predicted x₀ from the velocity at step 12, then ran Wan ×4. The client measured 34.295 seconds from request to final video. Following the 25 fps convention, both the base and upscaled videos duplicated the last frame once after 249 frames.

### Base generation comparison at 256p

All configurations used 448×256, 10 seconds, 12.5 fps, 16 steps and Wan ×4 with the same prompt, seed and persistent service. The total is the sum of the two stage times.

| Base attention | TeaCache | Base generation | Wan ×4 | Total |
| --- | --- | ---: | ---: | ---: |
| Full attention | Off | 16.674 s | 8.950 s | 25.624 s |
| Full attention | On | 13.684 s | 8.849 s | 22.533 s |
| Forced hybrid sparse | Off | 16.386 s | 8.793 s | 25.179 s |
| Forced hybrid sparse | On | 15.215 s | 8.791 s | 24.006 s |

Full attention with TeaCache was fastest in this test, matching the default automatic policy. This resolution has exactly 14,336 video tokens, just below the automatic sparse attention threshold of 14,337. Both TeaCache runs skipped steps 6, 8 and 10. Frames sampled at 1, 5 and 9 seconds from all four ×4 videos showed no obvious grid artifacts. Frames from one seed cannot establish temporal stability across all scenes.

## INT8 quantization at startup

The 4-device run started from original BF16 shards with the persistent expert cache disabled. The service reported a cold start of 652.42 seconds, including shared storage reads, quantization, Qwen, both VAEs and resident TP4 super-resolution warmup. Some pending BF16 shards were manually prefetched in parallel during the test. Actual timing depends on storage and the filesystem cache. All 40 layers loaded. Each device had 108.63 GiB of quantized expert data, with 60 heads resident and 84 streamed from the host through 3 prefetch slots.

The first request used full attention at 448×256 for 2 seconds at 12.5 fps, TeaCache, a 75% handoff and 1 LTX step. End-to-end time was 37.119 seconds, including 4.256 seconds for initial text encoding and 30.080 seconds for denoising. The result had 49 frames at 896×512 and 25 fps with one audio track.

The next request on the same INT8 process switched to Spark-H3 + BSA and kept all other settings. It took 32.631 seconds in total, with 30.634 seconds for base generation and 1.823 seconds for super-resolution. The frame count, dimensions, frame rate and audio track passed verification. The second request reused cached text conditioning, so the timing difference cannot isolate the benefit of sparse attention. Both super-resolution runs recorded `audio_forward=true` and `audio_noise=0`.

## Multi-device reference from the original deployment

These numbers come from the original MXFP4-H32 deployment on the same 950DT machine before the port. All runs used the same 10-second 896×512 to 1792×1024 configuration. Startup time is listed separately. Compare requests after warmup. These historical runs do not establish coverage of every device count on the new branch.

| Devices | Launch to ready | Base generation | LTX upscaling | End to end |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 112.50 s | 26.17 s | 21.00 s | 47.34 s |
| 4 | 79.70 s | 49.99 s | 26.43 s | 76.60 s |
| 2 | 92.75 s | 99.34 s | 37.56 s | 137.08 s |
| 1 | 114.67 s | 182.70 s | 52.75 s | 235.64 s |

## Reproduce the checks

```bash
source env.sh
python opt/native/check_950.py --load
python -m unittest test_generate test_startup inference.server.test_a5 quant.test_quantize
source sr/ltx_env.sh
# Select an idle device
ASCEND_RT_VISIBLE_DEVICES=0 LTX_TEST_NPU=npu:0 python -m unittest discover -s sr -p 'test_*.py'
```

The 950 build compiled Rust, the C++ bridge and 14 Ascend C extensions from source. All 17 binaries passed architecture checks. Runtime libraries loaded and operators registered successfully. All 54 base and startup tests and all 51 super-resolution tests passed. Coverage included dynamic INT8, MXFP4, the API, device assignment, sparse attention, TeaCache, device memory handoff for both upscalers and a numerical comparison of native 950 BSA against the reference. At the time of testing, the MXFP4 download URL was a placeholder. Only staging and publication were tested with a mock repository.
