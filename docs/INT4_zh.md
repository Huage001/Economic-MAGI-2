# RedRoman INT4 推理

[English](INT4.md) · **中文**

`bash example.sh` 和无参数 `bash run.sh` 默认选择 G64 INT4，自动设置 `MAGI2_RR_ACT_BITS=4`，在 A100 上使用原生 W4A4 路由专家。默认原片为 512p、10 秒、12.5 fps，随后执行 LTX 两步超分。带参数的 `run.sh` 沿用独立原片入口。使用该入口或单独启动常驻服务时，`--quant int4` 或 `MAGI2_QUANT=int4` 选择 G64 权重，未显式设置激活位数时沿用 W4A16。支持的其余大矩阵使用动态 W8A8。

这套权重的格式为 `magi2-int4.s4-g64-v1`，`rank=0`，平滑系数和输入旋转跟随权重清单。校准版包含 `smooth=true`、`smooth_alpha=0.5`、`mse_fit=true`，不含输入旋转。每个专家的 Gate/Up 与 Down 在输入矩阵乘法前分别乘以对应的 `inv`。分片中的 BF16 缩放因子在加载时转为 FP32，Triton 和 PyTorch 参考实现均在按专家路由后应用缩放，再转为计算精度。G64 与 NVFP4 的权重布局不同，两者不能混用。

## 有现成权重时

量化脚本参见 [RedRoman/MAGI-2-INT4](https://github.com/RedRoman/MAGI-2-INT4)。默认从 [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64) 下载校准版 G64，可用 `MAGI2_INT4_URL` 更换来源。已有本地权重时跳过下载。先按本分支 [中文安装说明](../README_ZH.md#1-配置环境)（[English](../README.md#1-install)） 安装依赖。

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_RR_DIR=/data/MAGI-2/ckpt/int4-g64
export MAGI2_RR_ACT_BITS=4
export MAGI2_DEVICES=0,1,2,3,4,5,6,7
source env.sh
python prepare_base.py --aux
python prepare_quant.py --quant int4 --source download --url hf://Huage001/Economic-MAGI-2/INT4-G64
bash run.sh --quant int4 --plan
bash run.sh --quant int4 --check
```

`MAGI2_RR_DIR` 直接指向含 `magi2_int4.json` 的目录。省略时依次检查 `$MAGI2_CKPT_ROOT/int4-g64`、与 `$MAGI2_ASSETS` 同级的 `MAGI-2-INT4-G64-calibrated-20261230/base` 和 `MAGI-2-INT4-G64/base`，最后兼容旧路径 `$MAGI2_CKPT_ROOT/int4` 及 `MAGI-2-INT4-RedRoman/base`。默认的 `MAGI2_CKPT_ROOT` 是 `$MAGI2_ASSETS/ckpt`。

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

后四个目录沿用[权重说明第 2 节](WEIGHTS_zh.md)。INT4 直接加载已转换的 DiT，无需安装原始 41 个 DiT 分片或生成 W8A8 专家缓存。`fetch.py --check` 对应原始清单。超分还需准备[第 4 至 6 节](WEIGHTS_zh.md)对应文件。

`--plan` 在有清单时按实际平滑配置估算显存，缺少清单时默认两处平滑。`--check` 检查分片、张量元数据、所选卡数的布局和默认 Qwen、EAR、Turbo VAE 文件大小。完整加载时还会拒绝非正或非有限的 `inv`。使用 `MAGI2_INT4_REVISION` 指定修订，未指定时解析主分支。下载任务全程使用同一提交。`tools/redroman/weights.sha256` 只适用于旧版未校准分片。

## 独立生成

```bash
bash run.sh --quant int4 \
  --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42
```

将 `--quant int4` 放在首位，也可以导出 `MAGI2_QUANT=int4`。预设 `256p`、`540p`（同 `512p`）、`720p` 分别对应 448×256、896×512、1280×720。结果默认写入 `output/hybrid/`。用 `MAGI2_SAMPLE_DIR` 设置独立输出目录。单次任务退出会释放设备。

默认 16 步，TeaCache 阈值 0.25，最多连续复用 1 步。自动注意力在视频 token 数小于 14337 时走全注意力，达到阈值时前 4 步 Spark-H3、后 12 步 Block-Sparse。若要全注意力配 TeaCache，在上面的命令前加 `MAGI2_ATTN=full`。在服务模式也可以按请求切换。

## A100 原生 INT4 W4A4

使用[校准版 G64 权重](../tools/redroman/CALIBRATION.md)，指定 `MAGI2_RR_DIR` 指向包含 `magi2_int4.json` 的根目录。保留 `--quant int4`，在启动进程前选择激活位数。

```bash
MAGI2_RR_ENGINE=cuda_stream MAGI2_RR_ACT_BITS=4 MAGI2_DEVICES=0,1,2,3,4,5,6,7 \
  bash run.sh --quant int4 --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 512p --fps 12.5 --seconds 10 --seed 42
```

当前内核面向 SM80，已在 8 张 A100 上验证。首次使用会通过 nvcc 构建本地共享库，各进程复用 `TORCH_EXTENSIONS_DIR` 下的编译缓存。Triton 负责专家分块调度，需启用 CUDA GMM。构建失败或硬件不匹配会直接报错。原生投影使用 `IMMA.16864.S4.S4`，每 64 个输入通道计算一次 INT32 点积，乘激活和权重缩放系数后按 FP32 累加。两次投影均保留各自的平滑系数，动态量化激活为有符号 INT4。共享稠密层、注意力、路由和超分沿用各自设置。

服务启动前执行 `export MAGI2_QUANT=int4 MAGI2_RR_ACT_BITS=4`。从 `/health` 的 `layers.moe_format` 核对 `s4-g64-w4a4`，首次调用会打印原生指令和 rank。设回 `MAGI2_RR_ACT_BITS=16` 并重启即可恢复 W4A16。可从仓库根目录执行 `(cd opt && python -m unittest cuda_rr.test_s4)` 核对参考实现。

同一提示词和随机种子下，切换激活精度可能改变运动方向、主体姿态和纹理。复现已选样片时请保留原精度。

## 常驻服务和超分

独立任务结束后再启动服务。只有基础权重时，先用下列方式验证。等待 `/health` 成功并确认 `quant` 为 `int4`。

```bash
export MAGI2_QUANT=int4 MAGI2_RR_ACT_BITS=4
export MAGI2_API_PORT=8088
MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh logs
curl -fsS "http://127.0.0.1:$MAGI2_API_PORT/health"
python generate.py --quant int4 --prompt "A fox in snow." \
  --resolution 540p --seconds 10 --fps 12.5 --seed 42 --teacache --no-sr
```

如已准备超分权重，执行以下命令。切换前等待队列清空，重启后等待服务就绪。集成服务同时预载 UniLatent 和 LTX。可改用[独立后处理](../sr/COLD.md)，此时 Wan 不加载 LTX。

```bash
MAGI2_QUANT=int4 bash sr/run_sr.sh check
MAGI2_QUANT=int4 MAGI2_RESIDENT_SR=1 bash opt/serve_magi2.sh restart
# 等待 /health 就绪，确认 sr_backends
python generate.py --quant int4 --prompt "A fox in snow." --resolution 256p \
  --fps 12.5 --seconds 10 --sparse --teacache --sr-start 75% \
  --sr-backend ltx --ltx-steps 2
python generate.py --quant int4 --prompt "A fox in snow." --resolution 256p \
  --fps 25 --seconds 10 --no-sparse --no-teacache --sr-backend wan21 --sr-scale 4
```

超分参数和提前预测 x0 的规则见[调用说明](USAGE_zh.md)。客户端和服务使用同一代码目录与 `MAGI2_API_PORT`。客户端的 `--quant` 和 HTTP 请求中的 `"quant":"int4"` 用于核对已加载模型。省略时可跟随当前服务。直接请求与服务不符时返回 HTTP 409。更换模型需在对应权重已备好时重启，例如 `export MAGI2_QUANT=w8a8` 后执行 `bash opt/serve_magi2.sh restart`。用 `bash opt/serve_magi2.sh stop` 关闭。

## 专家常驻与预取

RedRoman INT4 和 [NVFP4](NVFP4_zh.md) 共用 `MAGI2_RR_ENGINE=cuda_stream`。MAGI 原片支持 1、2、4、8 卡。1、2 卡默认流式加载 Qwen 线性层，4、8 卡默认分段 W8A8。集成超分默认在八卡开启，其余卡数可显式设置 `MAGI2_RESIDENT_SR=1`。单卡需容纳完整 LTX，显存紧张时建议分阶段运行。可用下列命令检查规划，原版八卡全常驻路径只适用于 W4A16。

```bash
MAGI2_DEVICES=0,1 bash run.sh --quant int4 --plan
MAGI2_DEVICES=0,1,2,3 bash run.sh --quant int4 --plan
MAGI2_DEVICES=0,1,2,3,4,5,6,7 MAGI2_RR_ENGINE=w4a16 MAGI2_RR_ACT_BITS=16 bash run.sh --quant int4 --plan
# 可选，在 Linux 上用 rustc 编译一次
bash rust/build_reader.sh
MAGI2_RR_READER=rust bash run.sh --quant int4 --check
```

先加载稠密层、文本和编解码器。启用常驻超分时还会先预热 LTX 和映射器，再按实际空闲显存安放完整专家头。每个头的打包权重和缩放系数放在连续缓冲区中。未常驻的头留在主机，独立 CUDA 流在计算期间预取后续头。少卡模式可能需要数百 GiB 主机内存，速度受主机到 GPU 带宽影响。

| 变量 | 默认值和作用 |
| --- | --- |
| `MAGI2_RR_RESERVE_GIB` | 独立原片按 1、2、4、8 卡分别保留 20、16、14、10.5 GiB。完整示例在八卡常驻超分时默认保留 15.5 GiB |
| `MAGI2_RR_PREFETCH` | 预取槽位 1 至 4，默认 2。全常驻时不分配 |
| `MAGI2_RR_PIN` | 默认 1，尝试使用锁页内存，分配失败则告警并回退。设 0 可禁用 |
| `MAGI2_RR_LOAD_THREADS` | 每进程默认 8、4、2、2 个读线程，对应 1、2、4、8 卡 |
| `MAGI2_RR_READER` | 默认 `auto`，编译后使用 Rust 直接读取打包字节。可指定 `rust` 或 `safetensors` |
| `MAGI2_RR_ACT_BITS` | G64 路由专家激活位数。完整示例默认 `4`，独立原片入口和手动启动的 API 默认 `16`。设置 `4` 需要 SM80、`cuda_stream`、nvcc 和 Triton 分组调度 |
| `MAGI2_RR_HIDDEN_MIB` | MoE 中间激活分块预算，W4A4 另有打包激活和缩放缓冲，默认 256 MiB，设 0 关闭分块 |

Rust 负责 Linux 文件读取。CUDA 负责传输和推理。服务 `/health` 中的 `expert_pool` 包含首卡常驻头数、主机头数、预取槽数和累计复制字节数。

## 显存和验证

以单机八卡 SP8、EP8 为例。36 层 MoE 每层 16 个专家头，每卡持有 2 个，共 72 个。校准权重每个头含 408 MiB 压缩权重与尺度、2.5 MiB 逆缩放系数。每卡约 28.86 GiB 专家和 17.94 GiB 其他 DiT 权重，全常驻时合计 **46.80 GiB 静态占用**。峰值还包括通信、工作区、激活、Qwen、VAE 和可选超分。可以用 `MAGI2_RR_CHUNK_MAX` 和 `MAGI2_RR_CHUNK_MAX_720P` 调小工作分块，默认分别为 32768 和 20480。后者按 token 数触发。

超分阶段按需要将完整的打包专家头移到主机内存，空闲后按显存余量恢复。未恢复的头在前向按需传入，避免反复读盘和重打包。查看 `/health` 的 `expert_pool` 与 `resident_sr.int4`，并给主机镜像预留内存。大分辨率或长视频仍可能超出显存。

W4A16 直接使用打包的 S4 分片。计算能力 8.0 及以上可用 Triton 完成分组矩阵乘。默认 `MAGI2_CUDA_TRITON=auto`，编译不可用时告警并切换到按活跃专家反量化的 PyTorch 路径。设为 `1` 强制快路径，设为 `0` 可作参考对照。此设置针对量化，稀疏注意力仍用[官方算子](SPARSE_zh.md)。

```bash
# 以下仅对照 W4A16，运行前先切换激活精度
export MAGI2_RR_ACT_BITS=16
# 在目标 GPU 上核对测试输出，确认 test_triton_vs_torch 实际执行
MAGI2_CUDA_TRITON=1 python -B -m unittest -v cuda_rr.test_int4
MAGI2_ATTN=full MAGI2_CUDA_TRITON=1 MAGI2_SAMPLE_DIR=output/rr-fast \
  bash run.sh --quant int4 --prompt "A fox in snow." --resolution 256p --fps 12.5 --seconds 10 --seed 42
MAGI2_ATTN=full MAGI2_CUDA_TRITON=0 MAGI2_SAMPLE_DIR=output/rr-reference \
  bash run.sh --quant int4 --prompt "A fox in snow." --resolution 256p --fps 12.5 --seconds 10 --seed 42
```

**历史对照说明**　早期 W4A16 测试覆盖 CPU 张量、权重布局、路由、稠密量化和主机卸载。上文的 A100 W4A4 验证使用另一种激活精度。比较结果时请同时记录 `layers.moe_format`、权重修订、卡数与超分参数。

## 从原始模型转换（可选）

执行 `python prepare_base.py --all` 准备完整官方 BF16 模型。可用 `bash example.sh --quant int4 --source quantize` 在缺少目标权重时从 BF16 自动采集、转换并继续推理。只需准备权重时可用 `python prepare_quant.py --quant int4 --source quantize`，或按下文手动操作。输入是 `$MAGI2_CKPT_ROOT/base`，目标使用独立的新目录。预留至少约 265 GiB 并另留临时空间。中断后使用同一输入和参数重跑即可复用已写分片。

```bash
export MAGI2_RR_DIR=/data/converted/magi2-int4-g64
export MAGI2_DEVICES=0,1,2,3
bash opt/quant/calibrate.sh --resolution 448x256 --fps 12.5 --seconds 10 --steps 0,5,10,15
bash convert_int4.sh --calibrated
bash run.sh --quant int4 --check
```

已有激活统计可设置 `RR_CALIBRATION` 后跳过采集。转换默认使用 CPU，可用 `RR_DEVICE=cuda:0` 在单张空闲卡上转换。详见[校准与转换](../tools/redroman/CALIBRATION.md)。参考 [RedRoman/MAGI-2-INT4 固定版本](https://github.com/RedRoman/MAGI-2-INT4/tree/88c2559b1a4320e51fa6c5e2f0655c798dbc14ca)。保留了[上游说明与本地改动](../opt/magi2_int4/MODIFICATIONS.md)、[许可](../opt/magi2_int4/LICENSE)和[声明](../opt/magi2_int4/NOTICE)。仓库仅包含代码和校验清单，不提供模型权重。
