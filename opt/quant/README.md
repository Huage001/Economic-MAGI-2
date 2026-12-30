# 在 Ascend 950 上量化 MAGI-2

已有完整的 MXFP4-H32 权重时，设置 `MAGI2_MXFP4_DIR` 后即可启动。使用动态 INT8（`MAGI2_QUANT=int8` 或 `w8a8`）时，推理进程会直接从 `MAGI2_BF16_DIR` 读取原始 BF16 分片并量化，不需要激活校准数据。

下面介绍如何在启动前单独生成 MXFP4-H32 权重，方便检查校准结果或恢复大文件转换。从仓库根目录执行，使用安装了 PyTorch、torch_npu 和 safetensors 的推理环境。

## 默认配方

950 实机的配方采用 `smooth_gu=head025`、`smooth_dn=none`、32 维 Hadamard 旋转和 32 元素分组。先确定以下目录和文件。

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `MAGI2_BF16_DIR` | `$MAGI2_CKPT_ROOT/base` | 官方 BF16 原始权重、索引和音频统计 |
| `MAGI2_MXFP4_CALIB` | `$MAGI2_CKPT_ROOT/calib_amax.safetensors` | 现有的激活峰值统计文件，或新采样的保存位置 |
| `MAGI2_MXFP4_SMOOTH` | `head025` | 门控和上投影的平滑方式，可选 `head050`、`none` |
| `MAGI2_MXFP4_DIR` | `$MAGI2_CKPT_ROOT/mxfp4` | 成品目录，首次转换时需为空 |

以下示例使用 4 张卡。可将两个命令的 `--nproc-per-node` 改成 1、2、4 或 8。单卡与双卡采样需要足够的主机内存来存放未常驻显存的 INT8 专家。

```bash
source env.sh
torchrun --standalone --nproc-per-node=4 -m quant.collect_calib_amax \
  --source "$MAGI2_BF16_DIR" --output "$MAGI2_MXFP4_CALIB"
torchrun --standalone --nproc-per-node=4 -m quant.quantize_mxfp4 \
  --source "$MAGI2_BF16_DIR" --dest "$MAGI2_MXFP4_DIR" \
  --calib "$MAGI2_MXFP4_CALIB" --smooth-gu head025
```

有校准文件可直接执行第二条 torchrun 命令。工具检查第 2 至第 37 层的 `block.layers.{L}.mlp.moe_mlp.W_gate_up`，每层需要形状为 `[4096,512]` 的浮点张量。已有文件中附带的 `W_down` 统计不会参与计算。新采样只保存这 36 个 gate/up 张量，约 288 MiB。

没有校准文件时，第一条命令从 BF16 加载动态 W8A8 模型和文本编码器，使用三个固定提示词各生成一段 448×256、4 秒、12.5 fps 的去噪序列。工具启用全注意力、关闭 TeaCache，在第 1、6、11、16 步记录每个专家接收的输入激活绝对值峰值，跳过 VAE 解码和超分。分布式采样要求所有进程都能访问输出文件的父目录，rank 0 合并各卡负责的 MoE 头并校验后再发布文件。再次执行会验证并复用已有统计。切换原始模型或重新采样时请指定新的输出文件。

设置 `MAGI2_W8A8_CACHE` 可在 INT8 推理和校准间复用相同卡数与权重分区的缓存，整套缓存额外占用约 435 GiB 磁盘。留空时只在内存中准备 INT8 权重。

## 显式跳过平滑

只需原始 BF16 权重即可执行下例。省略平滑会改变数值结果，建议使用独立输出目录。

```bash
source env.sh
export MAGI2_MXFP4_DIR="$MAGI2_CKPT_ROOT/mxfp4-unsmoothed"
python -m quant.quantize_mxfp4 --smooth-gu none
```

## 输出和恢复

- 工具按源文件分配任务，单个分片先写临时文件，再原子替换。中断后使用相同的原始权重、校准统计、配方和输出目录重跑，会跳过已经写入完成的分片。
- 36 个 MoE 层各有两组权重，每组按 16 个头拆分，共 1152 个专家分片。每个分片对应 256 个专家。仅专家分片约需 229.5 GiB，另需预留稠密层复制和临时文件空间。
- `qw` 采用 U8 打包，形状为 `[256,K,N/2]`。`sw` 为 U8，形状为 `[256,K/64,N,2]`。使用平滑时，gate/up 分片还包含 BF16 `inv[1,512]`。Rust 与 Python 读取相同布局。
- 转换结束复制音频统计并生成稠密索引与 `mxfp4_manifest.json`。启动服务前将 `MAGI2_MXFP4_DIR` 指向成品目录。文本编码器和 VAE 仍从 `MAGI2_CKPT_ROOT` 读取。
- 可使用 `python -m unittest -v quant.test_quantize` 在 CPU 上检查路由统计、采样步、平滑公式和分片规划。这些检查不需要模型权重。
