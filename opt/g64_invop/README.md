# G64 校准权重的逐专家输入缩放

这条路径面向 Ascend 910B3 的 1、2、4、8 卡上的 `smooth=true`、`rank=0` 的 G64 W4A16 权重。专家分派后，同一个专家收到的行已经连续。算子读取两次分组矩阵乘法共用的专家行数表，在片上复用每个专家的逆缩放向量。Gate/Up 之前保留 BF16 输入，Down 之前保留 FP16 输入，均在 FP32 下相乘，最终转为 FP16。权重和激活量化格式保持不变。

## 编译与校验

在仓库根目录执行。使用与服务相同的 PyTorch、torch_npu 和 CANN 环境。验证机器使用 CANN 9.0.1，以下路径按实际位置替换。

```bash
export MAGI2_CANN=/path/to/cann-9.0.1
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_RR_DIR=/data/MAGI-2-INT4-G64-calibrated-20261230/base
source env.sh
bash opt/g64_invop/build.sh
python -B opt/g64_invop/check.py --device 0 --rows 65536 --stress
```

在空闲 NPU 上执行校验。脚本比较 120 组输出的 FP16 二进制位，再测两种通道宽度。`--stress` 额外连续提交 384 次大张量，检查是否有显存累积。参考路径计时不含生成逐行专家编号的开销。无设备时用 `python -B opt/g64_invop/check.py --cpu` 检查行分配与尾块逻辑。

## 启动

```bash
export MAGI2_DEVICES=0,1,2,3,4,5,6,7
export MAGI2_QUANT=int4 MAGI2_RR_ENGINE=w4a16 MAGI2_RR_DTYPE=fp16
export MAGI2_RR_INV=ascendc MAGI2_W8A8_DENSE=1
export MAGI2_RESIDENT_SR=0 MAGI2_TEXT_MODE=pp_w8a8
export MAGI2_MOE_CHUNK=auto
bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh status
```

日志中的 `G64 inverse scaling=ascendc` 表示已加载融合实现。八卡 `w4a16` 可用 `MAGI2_RR_INV=torch` 对照原计算路径。1、2、4 卡使用 `w4a16_nz` 时需要 Ascend C 缩放算子，按[启动说明](../../docs/INT4_zh.md)让脚本自动选引擎。没有逐专家逆缩放的旧权重不会调用该算子。默认从当前目录加载 `libmagi2_g64_inv.so`，也可通过 `MAGI2_G64_SO` 指定编译产物的完整路径。

自动分块时，`MAGI2_RR_CHUNK_MAX` 限制每块的输入 token 数，超过 65,536 个 token 的请求改用 `MAGI2_RR_CHUNK_MAX_720P`。先按上限确定块数，再均分 token。每个 token 路由到 8 个专家，算子的实际输入行数为每块 token 数的 8 倍。分块大小会影响矩阵乘法调用次数和峰值显存，不改变注意力保留比例、去噪步数或 TeaCache 设置。
