# NVIDIA 稀疏注意力

[English](SPARSE.md) · **中文**

[依赖清单](../requirements-sparse.txt) 固定两个上游提交。安装时需同时安装 CUDA PyTorch、与其匹配的 CUDA Toolkit 及编译工具。选择稀疏后端后，缺少相应算子会报错。需要全注意力时显式传 `--no-sparse`，对 LTX 单独在启动前设置 `LTX_BLOCK_SPARSE=0`。Wan FlashVSR 默认使用官方块稀疏扩展，也可在服务启动前设置 [`FLASHVSR_ATTN=dense`](USAGE_zh.md#wan-flashvsr-自注意力) 做同掩码对照。

## 调度和通信

[AttentionPlan](../opt/inference/model/hybrid_attention.py) 按原始 16 步时间表选择路径。默认按目标视频 token 数自动判断，`T × (H/16) × (W/16) < 14337` 走全注意力，其他情况用混合稀疏。T 是时间压缩后的潜帧数。显式 `--sparse` 固定使用混合稀疏。TeaCache 可跳过部分中间步，调度不会因此重新编号。提前在 75% 交接时，执行到第 12 步，最后一步强制求新 velocity。

| 阶段 | 实现 | 视频默认保留比例 |
| --- | --- | --- |
| 第 1 至 4 步 | [Spark-H3](https://github.com/zechengtang/Spark-H3/tree/fa30ffca9d72c697f7e8de4c6784552330727548) | `MAGI2_SPARK_KEEP=0.10` |
| 第 5 至 16 步 | [MIT Han Lab Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention/tree/49d6c39e4dc0303442cda3bb758b3925d4399c49) | `MAGI2_BLOCK_KEEP=0.10` |
| LTX 空间与时间细化 | 同一官方 Block-Sparse-Attention，LTX 自己的掩码 | `LTX_BLOCK_KEEP=0.20` |
| Wan FlashVSR | 同一官方 Block-Sparse-Attention，使用各窗口原有掩码 | 由 FlashVSR 选块 |

MAGI 稀疏路径通过 Ulysses 交换完整 GQA 头组，先合并 QKV 发一次 All-to-All，输出再换回本卡 token。八卡时每卡计算 8 个 Q 头和 1 个 KV 头。全注意力默认保留本地 Q、合并 K/V 做一次 All-Gather。为避免数值基线变化，默认关闭有损的 KV 通信量化。

## Spark-H3 适配

[Spark 适配器](../opt/inference/model/official_spark.py) 直接导入上游的下列实现。MAGI 需要每个查询行的归一化值来加入模型自带的 Sink，因而选择能够给出该值的分步接口。上游 MiniMax-H3 的一体化处理器只返回最终向量。这里有对上游内部函数的调用，更新版本时需要重新验证接口。

1. [官方 LMv2 分块与 Top-K](https://github.com/zechengtang/Spark-H3/blob/fa30ffca9d72c697f7e8de4c6784552330727548/h3_sparse_attention/spark_integration.py) 使用 64 token 块。默认 `MAGI2_SPARK_GQA_SHARED_KV=1`，一个 GQA 组共享 K 树，仅聚类度量使用 Q 组均值。设置为 0 时为每个查询头独立排列 Q 和 K。仅在本卡调用上游等头数接口时按需展开 KV。
2. [exact_attention](https://github.com/zechengtang/Spark-H3/blob/fa30ffca9d72c697f7e8de4c6784552330727548/h3_sparse_attention/sol_vaware_compensation.py) 求入选块的注意力及 log-sum-exp。[spark_reweight 和 skipped_virtual](https://github.com/zechengtang/Spark-H3/blob/fa30ffca9d72c697f7e8de4c6784552330727548/h3_sparse_attention/sol_numerator_virtual_q.py) 求其余块的重加权贡献。一个查询头有一个全局代表。
3. 按两部分的对数归一化值合并。调整回原始行序前，另加入不足一块的尾部和多模态上下文。每个有效查询只施加一次 `sigmoid(logsumexp - sink)`。屏蔽并行填充行，避免将零向量当成有效键。

上游该版本列出的架构为 SM80、86、89、90、100 和 120。实际可用性取决于所装 Triton、CuTe、CUDA 和硬件。MAGI 的 `MAGI2_CUDA_TRITON` 只控制量化算子，无法替代 Spark 的 Triton 依赖。

## Block-Sparse-Attention 适配

[官方 block_sparse_attn_func](https://github.com/mit-han-lab/Block-Sparse-Attention/blob/49d6c39e4dc0303442cda3bb758b3925d4399c49/block_sparse_attn/block_sparse_attn_interface.py) 接受 128 × 128 的块级布尔掩码。三个阶段分别构造各自的掩码，使用同一个官方注意力算子。

- [MAGI](../opt/inference/model/official_block.py) 在视频网格上用原有均值、二阶矩和对角保护选块。GQA 保持原生头数。零 dropout 时借助 `return_attn_probs=True` 取 FP32 对数归一化值。边缘块按有效键数拆分，每份重复到 128 行，在合并前扣除重复次数的对数。这样填充行不参与归一化。非整齐网格可能需要多次调用。
- [LTX](../sr/ltx_block_sparse.py) 保留原有 3D 分块与并行布局，边缘块使用变长接口压紧有效键。
- [Wan](../sr/vendor/flash/wan_sr/attention.py) 保留 FlashVSR 的逐头窗口掩码。全空查询块临时开放第一个键块，算完后将这些行清零。

## 真机验收建议

按[安装说明](../README_ZH.md#1-配置环境)配置环境后，在仓库根目录用两张空闲 GPU 运行[小张量测试](../opt/smoke_parallel.py)。测试直接调用 Spark-H3 和 Block-Sparse-Attention，无需模型权重。

```bash
MAGI2_KV_COMM_INT8=0 torchrun --standalone --nproc_per_node=2 opt/smoke_parallel.py --sparse
```

先测全保留率与全注意力的误差，再测实际保留率下的输出有限性和边界。稀疏率小于 100% 时应对照相同选块策略，输出不保证与全注意力逐元素相等。端到端对比时固定种子、帧数和分辨率，关闭 TeaCache 和超分，排除首次编译与载入，记录每次任务的 JSON 与日志。
