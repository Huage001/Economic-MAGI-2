# Sparse attention on NVIDIA GPUs

**English** · [中文](SPARSE_zh.md)

The [dependency list](../requirements-sparse.txt) pins two upstream commits. Install a CUDA build of PyTorch, the matching CUDA Toolkit and the build tools. Selecting a sparse backend without its required operators raises an error.

For full attention in MAGI, pass `--no-sparse` explicitly. To disable sparse attention in LTX as well, set `LTX_BLOCK_SPARSE=0` before startup. Wan FlashVSR uses the official block-sparse extension by default. For a dense comparison using the same mask, set [`FLASHVSR_ATTN=dense`](USAGE.md#wan-flashvsr-self-attention) before starting the service.

## Scheduling and communication

[AttentionPlan](../opt/inference/model/hybrid_attention.py) selects the attention backend using the original 16-step schedule. By default, it uses full attention when the target video token count satisfies `T × (H/16) × (W/16) < 14337` and hybrid sparse attention otherwise. T is the number of latent frames after temporal compression. Pass `--sparse` to force hybrid sparse attention.

TeaCache can skip intermediate steps without changing the step numbers. With an early handoff at 75%, denoising runs through step 12 and always computes a fresh velocity on that final step.

| Stage | Implementation | Default fraction of video blocks retained |
| --- | --- | --- |
| Steps 1–4 | [Spark-H3](https://github.com/zechengtang/Spark-H3/tree/fa30ffca9d72c697f7e8de4c6784552330727548) | `MAGI2_SPARK_KEEP=0.10` |
| Steps 5–16 | [MIT Han Lab Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention/tree/49d6c39e4dc0303442cda3bb758b3925d4399c49) | `MAGI2_BLOCK_KEEP=0.10` |
| LTX spatial and temporal refinement | The same official Block-Sparse-Attention kernel with LTX masks | `LTX_BLOCK_KEEP=0.20` |
| Wan FlashVSR | The same official Block-Sparse-Attention kernel with the original mask for each window | FlashVSR selects the blocks |

MAGI uses Ulysses to exchange complete GQA head groups for sparse attention. It sends packed QKV in a single All-to-All operation. A second exchange returns the output for each token to its original GPU. With eight GPUs, each GPU computes 8 Q heads and 1 KV head. Full attention keeps Q local by default and combines K and V into one All-Gather. Lossy KV communication quantization is off by default to preserve the numerical baseline.

## Spark-H3 integration

The [Spark adapter](../opt/inference/model/official_spark.py) imports the following upstream implementations directly. MAGI needs a normalization factor for each query row to incorporate its learned attention sink. The upstream MiniMax-H3 processor returns only the final vector, so the adapter calls the individual stages to obtain the normalization factors. Some calls use internal upstream functions. Recheck their interfaces when upgrading.

1. The [upstream LMv2 partitioning and Top-K routing code](https://github.com/zechengtang/Spark-H3/blob/fa30ffca9d72c697f7e8de4c6784552330727548/h3_sparse_attention/spark_integration.py) uses 64-token blocks. With the default `MAGI2_SPARK_GQA_SHARED_KV=1`, each GQA group shares a K tree. Only the clustering metric uses the group mean of Q. Set the variable to 0 to order Q and K independently for each query head. The adapter expands KV locally only when an upstream call requires matching head counts.
2. [exact_attention](https://github.com/zechengtang/Spark-H3/blob/fa30ffca9d72c697f7e8de4c6784552330727548/h3_sparse_attention/sol_vaware_compensation.py) computes attention and log-sum-exp for the selected blocks. [spark_reweight and skipped_virtual](https://github.com/zechengtang/Spark-H3/blob/fa30ffca9d72c697f7e8de4c6784552330727548/h3_sparse_attention/sol_numerator_virtual_q.py) compute the reweighted contribution of the remaining blocks. Each query head has one global representative.
3. The adapter combines the two contributions using their log-normalizers. It adds the final partial block and the multimodal context before restoring the original row order. It applies `sigmoid(logsumexp - sink)` exactly once per valid query. It masks rows added for parallel execution so that zero vectors do not count as valid keys.

This upstream revision lists SM80, 86, 89, 90, 100 and 120. Actual support depends on the hardware and the installed versions of Triton, CuTe and CUDA. MAGI's `MAGI2_CUDA_TRITON` controls only quantization operators. Spark still requires Triton.

## Block-Sparse-Attention integration

The [official block_sparse_attn_func](https://github.com/mit-han-lab/Block-Sparse-Attention/blob/49d6c39e4dc0303442cda3bb758b3925d4399c49/block_sparse_attn/block_sparse_attn_interface.py) takes a Boolean mask over 128 × 128 blocks. Each of the three stages builds its own mask and calls the same official attention operator.

- [MAGI](../opt/inference/model/official_block.py) selects blocks on the video grid using the existing means and second moments and always retains the diagonal. GQA keeps its native head counts. With dropout set to zero, `return_attn_probs=True` returns FP32 log-normalizers. MAGI splits edge blocks according to the number of valid keys, repeats each part to fill 128 rows and subtracts the logarithm of the repetition count from each log-normalizer before merging. This excludes padding from normalization. Irregular grids may require multiple calls.
- [LTX](../sr/ltx_block_sparse.py) keeps its original 3D tiling and parallel layout. For edge blocks, it uses the variable-length interface to pack valid keys together.
- [Wan](../sr/vendor/flash/wan_sr/attention.py) keeps FlashVSR's per-head window masks. For query blocks with no visible keys, it temporarily unmasks the first key block and zeros the affected rows after computation.

## Recommended hardware checks

Follow the [installation instructions](../README.md#1-install), then run the [small-tensor test](../opt/smoke_parallel.py) from the repository root on two idle GPUs. It calls Spark-H3 and Block-Sparse-Attention directly and requires no model weights.

```bash
MAGI2_KV_COMM_INT8=0 torchrun --standalone --nproc_per_node=2 opt/smoke_parallel.py --sparse
```

First measure the error against full attention with all blocks retained. Then use the intended retention rate to check that the outputs are finite and that boundary cases behave correctly. When retaining less than 100% of the blocks, compare against a reference that uses the same block selection policy. Outputs can differ from full attention element by element.

For end-to-end comparisons, fix the seed, frame count and resolution, and disable TeaCache and super-resolution. Exclude initial compilation and loading from timings. Save the JSON and logs from each run.
