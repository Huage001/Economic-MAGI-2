# W4A8-ConvRot 与 Pure-Rust 1/2/4/8 卡引擎

选择 `--quant w4a8` 后，MAGI-2 使用 `mesmertech/MAGI-2-W4A8-ConvRot`（`asym_w4a8_int8` + 256 块 ConvRot Hadamard 旋转）权重，并在昇腾 910B3 上结合自研 Ascend C 算子与零依赖 Rust 多流引擎实现 **1 / 2 / 4 / 8 卡全卡数统一推理**：

- **Ascend C 直出 `FRACTAL_NZ` 解包核**（`opt/native/w4a8_unpack/` → `libexec/libw4a8_unpack_910b3.so`）：直接将 4-bit 码本索引与 FP8 E4M3FN 分组缩放解包并转置写入 Cube 原生 `FRACTAL_NZ` 布局（支持 `f32` 精确模式与 `f16` 极速模式，后者单头 3.81 ms / 331 GB/s）。
- **Ascend C 三合一融合核 v3**（`opt/native/w4a8_fused/` → `libexec/libw4a8_fused_910b3.so`）：单核融合 `SwiGLU7 + Radix-4 FWHT256 + DynamicRowQuant`，在 UB 上三流水重叠执行，省去两次 HBM 读写并消除中间 BF16 截断误差。
- **零 PyTorch 纯 C++ ACL/Ascend C 桥**（`opt/native/w4a8_c_api/` → `libexec/libmagi2_ascendc_c.so`）：仅链接 CANN `libascendcl.so` / `libopapi.so` 与上述静态 AIV 核库，供 Rust 引擎直接调度。
- **Pure-Rust 1/2/4/8 卡分片 NUMA 三流引擎**（`rust/magi2-engine/` → `libexec/libmagi2_rust_engine.so`、`libexec/magi2-bench`）：
  - 自动按 `ASCEND_RT_VISIBLE_DEVICES` 探测每张 NPU 的真实 PCIe BDF 与本地 NUMA 节点，使用 `MPOL_PREFERRED` + `sched_setaffinity` 将流式主机权重锁页在本地 NUMA 节点（避免跨 NUMA 跳数）；
  - 并行 `mmap` 读取 safetensors 并按 `(head_start, local_heads)` 分片加载，零 Python/PyTorch CPU 副本；
  - 静态 `StaticHbmArena` + Bresenham 均匀交错 HBM 常驻 + 3 槽位 SDMA H2D 环 + 2 槽位 `FRACTAL_NZ` 环，完整覆盖 1 / 2 / 4 / 8 卡。
- **混合无损稠密层模式**（`MAGI2_W4A8_DENSE_MODE`）：
  - `auto`（默认）：若 `$MAGI2_CKPT_ROOT/base`（或 `MAGI2_W4A8_BF16_DIR`）存在原始 BF16 分片，自动将 40 层 Attention 与首尾 4 层稠密 MLP（L0/L1/L38/L39）升级为 42.5 dB 无损 W8A8-NZ（`hybrid_attn_mlps`，仅增 ~3.7 GiB/卡，显著提升画质）；否则平滑回退为纯 `w4a8`（~10.1 GiB/卡，极限省显存，推荐用于单卡 720p）。
  - 可显式设为 `w4a8`、`hybrid_attn_mlps`、`hybrid_all_dense` 或 `hybrid_attn_shared`。

## 权重与预检

将 `mesmertech/MAGI-2-W4A8-ConvRot` 分片与 `model.safetensors.index.json` 放到 `$MAGI2_CKPT_ROOT/w4a8`（或设置 `MAGI2_W4A8_DIR` 指向包含 `model.safetensors.index.json` 的目录；省略时还会自动查找与 `$MAGI2_ASSETS` 同级的 `MAGI-2-W4A8-ConvRot/base`）。Qwen、TurboVAED、EAR-VAE 沿用[权重说明第 2 节](WEIGHTS.md)。

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_W4A8_DIR=/data/MAGI-2-W4A8-ConvRot/base
source env.sh

# 查看不同卡数的自动引擎/显存规划（离线，不占卡）
MAGI2_DEVICES=0         bash run.sh --quant w4a8 --plan
MAGI2_DEVICES=0,1       bash run.sh --quant w4a8 --plan
MAGI2_DEVICES=0,1,4,5   bash run.sh --quant w4a8 --plan
MAGI2_DEVICES=0,1,2,3,4,5,6,7 bash run.sh --quant w4a8 --plan

# 完整预检（权重索引、动态库、辅助模型）
MAGI2_DEVICES=0,1,4,5   bash run.sh --quant w4a8 --check
```

## 1 / 2 / 4 / 8 卡运行示例

`opt/w4a8_env.sh` 会按 `MAGI2_DEVICES` 卡数自动选择最优配置（均可通过环境变量覆盖）：

| 卡数 | 推荐 `MAGI2_DEVICES`（Kunpeng 4-NUMA 均衡） | 默认 MoE 引擎 | 默认 `MAGI2_TEXT_MODE` | 默认 `RESERVE_GIB` |
| --- | --- | --- | --- | ---: |
| 1 卡 | `0`（任一空闲卡） | `RustW4A8MoEPool` (`MAGI2_RUST_MOE=1`) | `stream` | 20.0 |
| 2 卡 | `0,1`（分跨 2 个 NUMA 节点） | `RustW4A8MoEPool` (`MAGI2_RUST_MOE=1`) | `stream` | 16.0 |
| 4 卡 | `0,1,4,5`（分跨 4 个 NUMA 节点，PCIe 带宽翻倍） | `RustW4A8MoEPool` (`MAGI2_RUST_MOE=1`) | `pp_w8a8` | 18.0 |
| 8 卡 | `0,1,2,3,4,5,6,7` | `W4A8MoEPool`（72/72 100% HBM 常驻） | `stream` | 10.5 |

> 启用 `MAGI2_RUST_MOE=1` 时，`opt/w4a8_env.sh` 会自动导出 `TASK_QUEUE_ENABLE=0`，确保 `torch_npu` 不与 Rust 侧原生 `aclrtStream` 发生异步队列竞态。若直接用 `python` 启动，请务必在 `import torch_npu` 之前导出 `TASK_QUEUE_ENABLE=0`。

### 独立生成（单次释放设备）

```bash
# 单卡 540p 10s
MAGI2_DEVICES=0 bash run.sh --quant w4a8 \
  --prompt "A red fox walks through fresh snow among pine trees. Only soft footsteps and wind, no music." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42

# 单卡 720p 10s（零 OOM：使用纯 W4A8 稠密层释放 ~3.7 GiB 显存）
MAGI2_DEVICES=0 MAGI2_W4A8_DENSE_MODE=w4a8 bash run.sh --quant w4a8 \
  --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 720p --fps 12.5 --seconds 10 --seed 42

# 2 卡 Rust 540p 10s（跨 NUMA 节点）
MAGI2_DEVICES=0,1 bash run.sh --quant w4a8 \
  --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42

# 4 卡 Rust 540p / 720p 10s（4 个独立 NUMA 节点 + PP4 Qwen + Parallel VAE）
MAGI2_DEVICES=0,1,4,5 bash run.sh --quant w4a8 \
  --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42

# 8 卡全 HBM 常驻（72/72 heads 常驻，0 PCIe 流量）
MAGI2_DEVICES=0,1,2,3,4,5,6,7 bash run.sh --quant w4a8 \
  --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42
```

### 常驻 API 服务（支持 1 / 2 / 4 / 8 卡）

```bash
export MAGI2_QUANT=w4a8
export MAGI2_DEVICES=0,1,4,5
export MAGI2_API_PORT=8088
bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh logs
curl -fsS "http://127.0.0.1:$MAGI2_API_PORT/health"

python generate.py --quant w4a8 --prompt "A fox in autumn woods." \
  --resolution 540p --seconds 10 --fps 12.5 --seed 42 --teacache --no-sr
```

`/health` 返回 `"quant": "w4a8"`，并在 `expert_pool` 中报告 `RustW4A8MoEPool`（含 `numa_node`、`hbm_resident_heads`、`host_overflow_heads`）或 `W4A8MoEPool`。常驻服务同时继承本仓库的 `MAGI2_OFFLOAD_NON_DIT=1`（去噪阶段将 VAE 卸载到 CPU）与 `MAGI2_PARALLEL_VAE=1`（多卡并行解码 TurboVAED）。

## 实测参考数据（Ascend 910B3 × 64 GiB，12.5 fps 10s 125 帧，TeaCache 0.25）

以下为 482B 完整 40/40 真层在 910B3 上测得的热请求去噪耗时及相对全精度/W8A8 参考帧的 SSIM / PSNR：

| 卡数 & 引擎 | 分辨率 | 稠密层模式 | 热去噪耗时 | 整卡常驻 / 流式头数 | 画质（相对基准） |
| --- | --- | --- | ---: | --- | --- |
| 1 卡 Rust (`NPU 0`) | 256p 10s | `hybrid_attn_mlps` | ~183 s | 71 / 505 | 无异常 |
| 1 卡 Rust (`NPU 0`) | 540p 10s | `hybrid_attn_mlps` | ~511 s | 57 / 519 | SSIM 0.8076 / 23.32 dB |
| 1 卡 Rust (`NPU 0`) | 720p 10s | `w4a8` | 零 OOM 可跑 | 4 / 572（峰值 52.5 GiB） | 完整出片 |
| 2 卡 Rust (`NPU 0,1`) | 540p 10s | `hybrid_attn_mlps` | **276.3 s**（4.60 min） | 65 / 223 每卡 | SSIM 0.8227 / 24.13 dB |
| 4 卡 Rust (`NPU 0,1,4,5`) | 540p 10s | `hybrid_attn_mlps` | **136.2 s**（2.27 min） | ~56 / 88 每卡 | 比特一致 |
| 4 卡 Rust (`NPU 0,1,4,5`) | 720p 10s | `hybrid_attn_mlps` | **~286 s**（4.77 min） | ~48 / 96 每卡 | 零 OOM |
| 8 卡 Ascend C v3 (`0..7`) | 540p 10s | `hybrid_attn_mlps` | **64.7 s**（1.08 min） | **72 / 72 全常驻** | SSIM 0.8166 / 23.97 dB |

## 从源码重新编译 Ascend C 与 Rust 引擎

仓库 `libexec/` 已附带 910B3 + CANN 9.0.1 预编译产物。若更换 CANN / PyTorch ABI 或修改核代码，可在目标机上执行一键构建脚本（需安装 `rustc`/`cargo`）：

```bash
source env.sh
bash opt/native/build_w4a8_all.sh
```

脚本按序编译并安装：
1. `libexec/libw4a8_unpack_910b3.so`（Ascend C 直接 `FRACTAL_NZ` 解包核）
2. `libexec/libw4a8_fused_910b3.so`（Ascend C 融合 SwiGLU7 + FWHT256 + DynamicQuant 核）
3. `libexec/libmagi2_ascendc_c.so`（零 PyTorch 依赖的纯 C++ ACL/Ascend C C-ABI 桥）
4. `libexec/libmagi2_rust_engine.so` 与 `libexec/magi2-bench`（Pure-Rust NUMA 三流引擎及零 Python 基准程序，采用 `$ORIGIN` RPATH 自动定位同目录 `libmagi2_ascendc_c.so`）
