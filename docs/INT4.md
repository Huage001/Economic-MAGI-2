# RedRoman INT4 1/2/4/8 卡推理（W4A16 无损 + Ascend C FP16-NZ + Pure-Rust 三流引擎）

选择 `--quant int4` 后，MAGI 的路由专家保持**100% 原版 W4A16 精度**（有符号 4 bit 权重、G=64 分组缩放、FP16 激活，与旧版 `int4pack` 对比 **125 帧像素级完全一致，`PSNR = 99.00 dB`, `SSIM = 1.00000`, `max_abs = 0.0`**）。支持的稠密大矩阵默认做动态 W8A8。Qwen、音视频编解码器和超分继续使用各自原有的精度。默认启动仍为 W8A8。

这套权重的格式为 `magi2-int4.s4-g64-v1`，`rank=0`，在本次样本中没有平滑和输入旋转。原有 [W4A8 ConvRot](WEIGHTS.md#3-可选的-magi-w4a8-convrot) 有独立的权重格式和加载器，两者不能混用。

## 自动引擎选择（1 / 2 / 4 / 8 卡）

`opt/int4_env.sh` 会根据 `MAGI2_DEVICES` 卡数与 `MAGI2_RESIDENT_SR` 自动选择最优且**完全等价原版精度**的 W4A16 执行引擎（亦可通过 `MAGI2_RR_ENGINE` 手动覆盖）：

| 卡数 / 场景 | 自动选择的引擎 (`MAGI2_RR_ENGINE`) | 关键硬件适配 |
| --- | --- | --- |
| **8 卡（含常驻超分 `MAGI2_RESIDENT_SR=1`）** | `w4a16_nz`（`RedRomanFP16NZPool`） | 零 CPU 重排直接加载（~15s 对比旧版 ~85s，**5.5×**）；72/72 头全常驻 HBM（`28.69 GiB` 原始打包 + `3.00 GiB` **瞬态**双缓冲 FP16-NZ，去噪后进入 TurboVAED 与超分交接前自动释放）；独立流异步运行 Ascend C `librr_w4a16_unpack_910b3.so`（`OpCommand::RunOpApi` + `stream(false)` 无队列刷新）直出 FP16 `FRACTAL_NZ`（`4.33 ms/head`, `435–491 GB/s`）与纯 FP16-NZ Cube GMM（**1.52×–1.54×** 算子加速），并完整接入 `Int4Residency` 兼容 LTX-2.5 / Wan 2.1 常驻超分 |
| **8 卡旧版回退（显式 `MAGI2_RR_ENGINE=w4a16`）** | `w4a16`（原版 `Int4Residency`） | 100% 保留原有 `int4pack` 路径供对比或回退 |
| **1 / 2 / 4 卡** | `rust_w4a16_nz`（`RustRedRomanW4A16Pool`） | Pure-Rust 零依赖 `mmap` 并行加载 + 自动 PCIe BDF → NUMA 亲和性锁页 + 静态 HBM Arena + Bresenham 均匀常驻 + 3 槽 SDMA H2D / 2 槽 Ascend C FP16-NZ 异步解包 / CANN `aclnnGroupedMatmulWeightNz` + `aclnnClippedSwiglu` 三流流水线；1 卡免 HCCL 单进程直跑（自动设置 `TASK_QUEUE_ENABLE=0`） |

## 有现成权重时

量化脚本参见 [RedRoman/MAGI-2-INT4](https://github.com/RedRoman/MAGI-2-INT4)。也可直接下载 [Huage001/MAGI-2-INT4-RedRoman-W4A8](https://huggingface.co/Huage001/MAGI-2-INT4-RedRoman-W4A8) 的完整权重。先按本分支 [README](../README.md) 安装依赖。在仓库根目录的 Bash 中执行，按实际位置替换路径。

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_RR_DIR=/data/MAGI-2-INT4-RedRoman/base
# 已有权重时跳过下一行。若上次下载被中断，重新执行同一命令。
HF_HUB_OFFLINE=0 hf download Huage001/MAGI-2-INT4-RedRoman-W4A8 --local-dir "$MAGI2_RR_DIR"
export MAGI2_DEVICES=0,1,2,3,4,5,6,7
source env.sh
bash run.sh --quant int4 --plan
bash run.sh --quant int4 --check
```

`MAGI2_RR_DIR` 直接指向含 `magi2_int4.json` 的目录。省略时先找 `$MAGI2_CKPT_ROOT/int4`，该目录不存在时再找与 `$MAGI2_ASSETS` 同级的 `MAGI-2-INT4-RedRoman/base`。默认的 `MAGI2_CKPT_ROOT` 是 `$MAGI2_ASSETS/ckpt`。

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

后四个目录沿用[权重说明第 2 节](WEIGHTS.md)。INT4 直接加载已转换的 DiT，无需安装原始 41 个 DiT 分片或生成 W8A8 专家缓存。`fetch.py --check` 对应原始清单。超分还需准备[第 4 至 6 节](WEIGHTS.md)对应文件。

`--plan` 不加载模型文件。`--check` 核对分片、张量元数据、八卡布局和默认 Qwen、EAR、Turbo VAE 文件大小，不会遍历全部权重字节。若要核对**本次验收的同一份权重**，可在 Linux 上执行以下可选步骤，完整读取约 264.3 GiB。重新转换后，序列化元数据或分片方式的变化也会导致哈希不同。

```bash
manifest="$PWD/tools/redroman/weights.sha256"
(cd "$MAGI2_RR_DIR" && sha256sum --quiet -c "$manifest")
```

## 独立生成（支持 1 / 2 / 4 / 8 卡）

```bash
# 8 卡（自动走 w4a16_nz：72/72 HBM 常驻 + Ascend C FP16-NZ）
MAGI2_DEVICES=0,1,2,3,4,5,6,7 bash run.sh --quant int4 \
  --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42

# 4 卡（推荐跨独立 NUMA 节点，如 0,1,4,5；自动走 rust_w4a16_nz）
MAGI2_DEVICES=0,1,4,5 bash run.sh --quant int4 \
  --prompt "A fox in autumn woods, gentle wind and leaves." \
  --resolution 540p --fps 12.5 --seconds 2 --seed 42

# 单卡 910B3（免 HCCL 单进程直跑；自动走 rust_w4a16_nz）
MAGI2_DEVICES=0 bash run.sh --quant int4 \
  --prompt "A fox in autumn woods, gentle wind and leaves." \
  --resolution 256p --fps 12.5 --seconds 2 --seed 42
```

将 `--quant int4` 放在首位，也可以导出 `MAGI2_QUANT=int4`。预设 `256p`、`540p`（同 `512p`）、`720p` 分别对应 448×256、896×512、1280×720。结果默认写入 `output/hybrid/`。用 `MAGI2_SAMPLE_DIR` 设置独立输出目录。单次任务退出会释放设备。

默认 16 步，TeaCache 阈值 0.25，最多连续复用 1 步。自动注意力在视频 token 数小于 14337 时走全注意力，达到阈值时前 4 步 Spark-H3、后 12 步 Block-Sparse。若要全注意力配 TeaCache，在上面的命令前加 `MAGI2_ATTN=full`。在服务模式也可以按请求切换。

## 常驻服务和超分

独立任务结束后再启动服务。只有基础权重时，先用下列方式验证。等待 `/health` 成功并确认 `quant` 为 `int4`。

```bash
export MAGI2_QUANT=int4
export MAGI2_API_PORT=8088
MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh logs
curl -fsS "http://127.0.0.1:$MAGI2_API_PORT/health"
python generate.py --quant int4 --prompt "A fox in snow." \
  --resolution 540p --seconds 10 --fps 12.5 --seed 42 --teacache --no-sr
```

如已准备超分权重，执行以下命令。切换前等待队列清空，重启后等待服务就绪。Wan 2.1 也依赖常驻服务的 UniLatent 和 LTX 初始化。

```bash
MAGI2_QUANT=int4 bash sr/run_sr.sh check
MAGI2_QUANT=int4 MAGI2_RESIDENT_SR=1 bash opt/serve_magi2.sh restart
# 等待 /health 就绪，确认 sr_backends
python generate.py --quant int4 --prompt "A fox in snow." --resolution 256p \
  --fps 12.5 --seconds 10 --sparse --teacache --sr-start 75% \
  --sr-backend ltx --ltx-noise 0.909375 --ltx-steps 3
python generate.py --quant int4 --prompt "A fox in snow." --resolution 256p \
  --fps 25 --seconds 2 --no-sparse --no-teacache --sr-backend wan21 --sr-scale 4
```

超分参数和提前预测 x0 的规则见[调用说明](USAGE.md)。客户端和服务使用同一代码目录与 `MAGI2_API_PORT`。客户端的 `--quant` 和 HTTP 请求中的 `"quant":"int4"` 用于核对已加载模型。省略时可跟随当前服务。直接请求与服务不符时返回 HTTP 409。更换模型需在对应权重已备好时重启，例如 `export MAGI2_QUANT=w8a8` 后执行 `bash opt/serve_magi2.sh restart`。用 `bash opt/serve_magi2.sh stop` 关闭。

## 显存和验证

`--quant int4` 支持 1 / 2 / 4 / 8 卡（SP/EP = 1 / 2 / 4 / 8），每层 16 个专家头（36 层共 576 个头）按卡数均分。8 卡每卡持有 72 个头（`28.69 GiB` 原始打包专家 + `17.94 GiB` W8A8 稠密 + `w4a16_nz` 的 `3.00 GiB` 双缓冲 FP16-NZ 槽 ≈ `49.6 GiB` 静态分配，余约 `11 GiB` HBM）。1 / 2 / 4 卡通过 Pure-Rust 静态 HBM Arena 按 `MAGI2_RR_RESERVE_GIB` 自动将尽可能多的头均匀常驻 HBM，其余头按本卡 PCIe BDF 对应的本地 NUMA 节点锁页流式传输。可以用 `MAGI2_RR_CHUNK_MAX` 和 `MAGI2_RR_CHUNK_MAX_720P` 调小工作分块，默认分别为 32768 和 20480。

8 卡常驻超分模式（`MAGI2_RESIDENT_SR=1`）默认同样运行 `w4a16_nz` + `Int4Residency`：进入超分前先自动调用 `release_workspace()` 立即释放 `3.00 GiB` 瞬态 FP16-NZ 槽，再按需将整头原始打包权重挪到锁页主机内存（空闲或复用期间自动恢复），查看 `/health` 的 `expert_pool` 与 `resident_sr.int4`；如需回退旧版可显式设置 `MAGI2_RR_ENGINE=w4a16`。

若需重新编译 Ascend C FP16-NZ 解包核、LTX-2.5 MIX `ConvRot256 + DynamicRowQuant` 融合核、C-ABI 桥接与 Rust 引擎（仓库 `libexec/` 已附带 910B3 + CANN 9.0.1 预编译产物）：

```bash
bash opt/native/build_rr_all.sh
```

> **LTX-2.5 超分算子适配**：`libexec/libltx_convrot256_quant_910b3.so` 使用 910B3 `MIX`（20 AIC Cube + 40 AIV Vector 1:2 + 5 MiB L2 驻留双缓冲环 + 全程 FP32 累加）一步完成 `ConvRot256 + DynamicRowQuant`（单算子提速 `1.73×–2.97×`，有效带宽达 `840 GB/s`），并在 `sr/ltx_int8.py` 中对 288 个 `Attention` 模块的同输入 `Q/K/V/Gate` 线性层做作用域内位精确量化复用（默认 `LTX_CONVROT_FUSED=1 LTX_SHARED_QUANT=1`，1080p 8 卡 TP8 `_quantize_npu` 硬件耗时由 `2.76 s` 降至 `1.21 s`，`dit_3step` 端到端减少 `1.17 s`）。

以下单头测试从实际分片独立解包，用 FP32 参考比较投影和整头路由。用于空闲的单张 NPU。

```bash
export MAGI2_QUANT=int4
source opt/int4_env.sh
python -B -m unittest ascend_rr.test_int4
python -B -m ascend_rr.smoke_head --device 0 --layer 2 --head 15 --dtype fp16
python -B -m ascend_rr.smoke_head --device 0 --layer 37 --head 0 --dtype fp16
```

### 910B3 实测数据（Ascend C FP16-NZ + Pure-Rust 1/4/8 卡）

1. **单头算子精度与加速（910B3, E=256, K=512, D=2048）**：
   - `librr_w4a16_unpack_910b3.so` 直出 FP16 `FRACTAL_NZ`：`W_gate_up` `2.77 ms` (`490.9 GB/s`) + `W_down` `1.56 ms` (`435.6 GB/s`) = **`4.33 ms/head`**，`max_diff = 0.0`；
   - 整头 MoE FFN（`aclnnGroupedMatmulWeightNz(FP16 NZ)` → `aclnnClippedSwiglu` → `GMM`）对比原版 `int4pack`：**`max_diff = 0.000000, relL2 = 0.000000, cos = 1.0000000`**，Cube GMM 提速 **1.52×（540p `5.42 ms` vs `8.22 ms`）/ 1.54×（720p `4.98 ms` vs `7.64 ms`）**。
2. **端到端真机实测（提示词 `"A fox in autumn woods, gentle wind and leaves."`，12.5 fps，seed=42，TeaCache 0.25）**：

| 配置 | 引擎 | 分辨率 / 时长 | MoE 加载 | HBM 常驻 / NUMA 流式 | 文本编码 | 去噪（热去噪） | 端到端 | 画质对比原版 `w4a16` |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| **8 卡** (`0..7`) | `w4a16`（旧版） | 540p 10s | ~85 s | 72 / 0 | PP8 W8A8 | `69.28 s` | `102.27 s` | 基线（`int4pack`） |
| **8 卡** (`0..7`) | **`w4a16_nz`** | 540p 10s | **`15.4 s`**（5.5×） | **72 / 0** (`49.6 GiB` alloc) | PP8 W8A8 (`12.3 s` 首调) | **`81.68 s`（`~66.3 s` 热）** | `113.94 s` | **125 帧 `PSNR=99.00 dB, SSIM=1.00000, max_abs=0.0`** |
| **4 卡** (`0,1,4,5`) | **`rust_w4a16_nz`** | 540p 2s | **`18.8 s`** | 43 / 101（4 独立 NUMA） | PP4 W8A8 (`10.5 s`) | **`60.69 s`（`~41.9 s` 热）** | **`84.82 s`** | 100% 原版 W4A16 精度 |
| **1 卡** (`0`) | **`rust_w4a16_nz`** | 256p 2s | **`36.8 s`** | 39 / 537（NUMA 6，免 HCCL） | Stream BF16 | **`213.96 s`（`~177.2 s` 热）** | **`260.02 s`** | 100% 原版 W4A16 精度 |

旧版八卡 `w4a16` 预设参考（含热文本复用）：

| 预设 | 自动注意力 | 复用步（从 1 开始） | 去噪 | 含编码、解码与封装 |
| --- | --- | --- | ---: | ---: |
| 256p | 全注意力 | 6、8、10 | 16.70 s | 19.25 s |
| 540p | Spark-H3 + Block-Sparse | 6、8、10、13 | 64.16 s | 91.71 s |
| 720p | Spark-H3 + Block-Sparse | 6、8、10 | 156.62 s | 186.12 s |

单头测试的两组相对 L2 误差约为 0.17%，参考值来自同一份 INT4 权重。这验证了解包、算子和路由实现。量化相对 BF16 原始模型的画质变化需要另做多提示词对照。

### 910B3 八卡实测 · Wan 2.1 FlashVSR 两倍超分

按上文启动八卡常驻服务，使用 `w4a16_nz`。每次新建 FP16-NZ 工作区时，解包流和启用的主机传输流会等待初始化完成，避免超分交接后重新分配缓冲区时并发写入。同一请求的后续去噪步复用这些缓冲区。

```bash
python generate.py --quant int4 \
  --prompt "A red fox walks through fresh snow among pine trees. Only soft footsteps in snow and gentle forest wind, no music." \
  --resolution 256p --fps 25 --seconds 10 --seed 42 --teacache \
  --sr-start 100% --sr-backend wan21 --sr-scale 2
```

MAGI-2 生成 448×256 原片，前 4 步用 Spark-H3，后 12 步用 Block-Sparse，TeaCache 在第 6、8、10、13 步复用结果。Wan 输出 896×512，保持 25 fps 和 250 帧，使用原始双声道 PCM。两次相同提示词和种子的原片与成片分别通过了逐字节比对。

| 请求 | MAGI-2 总计 | Wan 总计 | 端到端 |
| --- | ---: | ---: | ---: |
| 首次请求，含首步数值检查 | 56.06 s | 41.50 s | 97.74 s |
| 热跑，复用文本条件 | 33.45 s | 15.70 s | 49.32 s |
| 热跑，更换提示词 | 37.31 s | 16.70 s | 54.19 s |

每种情况各测一次。客户端端到端计时包含请求往返，服务启动另耗时 154.55 s。八个进程参与 UniLatent 映射，该分辨率下 FlashVSR 只分出两块，由两卡并行渲染，每条视频共调用 1,800 次 BSA。换词热跑中，分块推理和解码用时 6.64 s，拼接与音视频封装用时 6.87 s。

## 从原始模型转换（可选）

仅在持有授权的原始 BF16 分片且没有目标权重时使用。输入是 `$MAGI2_CKPT_ROOT/base`，目标使用独立的新目录。预留至少约 265 GiB 并另留临时空间。中断后使用同一输入和参数重跑即可复用已写分片。

```bash
export MAGI2_RR_DIR=/data/converted/magi2-int4
bash convert_int4.sh
bash run.sh --quant int4 --check
```

参考 [RedRoman/MAGI-2-INT4 固定版本](https://github.com/RedRoman/MAGI-2-INT4/tree/88c2559b1a4320e51fa6c5e2f0655c798dbc14ca)。保留了[上游说明与本地改动](../opt/magi2_int4/MODIFICATIONS.md)、[许可](../opt/magi2_int4/LICENSE)和[声明](../opt/magi2_int4/NOTICE)。仓库仅包含代码和校验清单，不提供模型权重。
