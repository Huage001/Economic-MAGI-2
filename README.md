# Economic-MAGI-2 · NVIDIA 版

基于 Sand AI MAGI-2 修改的非官方推理工程。分支名为 `Nvidia`，对应单机 CUDA、NCCL。昇腾部署见 [main](https://github.com/Huage001/Economic-MAGI-2/tree/main)。客户端、HTTP 请求、Wan latent 交接格式和超分选项在两条分支中一致。

**验证范围**　已完成 CPU 张量、真实权重抽样、Gloo 多进程和 Triton 离线编译检查。尚未在 NVIDIA 真机完成 NCCL 推理、整模量化、显存、成片质量和耗时测试。

| 入口 | 内容 |
| --- | --- |
| [权重与目录](docs/WEIGHTS.md) | 原始 MAGI、W4A8、UniLatent、LTX、FlashVSR，固定文本缓存 |
| [可选 RedRoman INT4](docs/INT4.md) | 1、2、4、8 卡 W4A16，SM80 可选原生 INT4 W4A4。支持 CUDA 预取和 Rust 读取 |
| [可选 NVFP4](docs/NVFP4.md) | Blackwell W4A4，首次自动校准量化、下载成品或复用本地权重 |
| [生成与超分](docs/USAGE.md) | 全量参数、帧数、分辨率、提前交接和 HTTP 分步调用 |
| [官方稀疏后端](docs/SPARSE.md) | 版本、GQA 与 Sink 处理、分块、集成限制和排查 |
| [服务管理](opt/serve_magi2.sh) | 原片支持多种卡数，8 卡默认预载 LTX，支持两种超分 |

## NVFP4 首次启动

安装依赖前先看 [NVFP4 环境和权重说明](docs/NVFP4.md)。原生分组矩阵乘面向 SM100 和 SM120。以下命令在首次启动时从原始 BF16 转换并生成视频。若已有 950 的校准文件，设置 `MAGI2_NVFP4_CALIB` 指向该文件，即可跳过多步校准和 W8A8 缓存。下次启动自动复用 NVFP4 成品。

```bash
export MAGI2_ASSETS=/data/MAGI-2 MAGI2_DEVICES=0,1,2,3,4,5,6,7
bash run.sh --quant nvfp4 --plan
MAGI2_NVFP4_SOURCE=quantize bash run.sh --quant nvfp4 \
  --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42
```

下载地址待配置。发布后可将 `MAGI2_NVFP4_URL` 设为 Hugging Face 模型 ID 或仓库链接，执行 `MAGI2_NVFP4_SOURCE=download bash run.sh --quant nvfp4 --prepare`。也可设置 `MAGI2_NVFP4_SOURCE=local` 和 `MAGI2_NVFP4_DIR` 只用现成权重。默认 `auto` 优先复用现成权重，缺失时有链接就下载，否则从 BF16 量化。服务入口使用 `MAGI2_QUANT=nvfp4 bash opt/serve_magi2.sh start`。

## RedRoman INT4 权重与量化脚本

默认使用 W8A8。八卡运行 INT4 时，以下两种方式任选其一。

- **直接下载**。从 [Huage001/MAGI-2-INT4-RedRoman-W4A8](https://huggingface.co/Huage001/MAGI-2-INT4-RedRoman-W4A8) 下载，约 264.3 GiB。若模型页仍标注上传中，请等分片和两个索引发布齐全后再使用。
- **自行量化**。量化脚本参见 [RedRoman/MAGI-2-INT4](https://github.com/RedRoman/MAGI-2-INT4) 的 [convert.py](https://github.com/RedRoman/MAGI-2-INT4/blob/88c2559b1a4320e51fa6c5e2f0655c798dbc14ca/magi2_int4/convert.py)。已有原始 BF16 分片时，可用本仓库的 [`bash convert_int4.sh`](convert_int4.sh) 转换，详见[转换说明](docs/INT4.md#从原始模型转换可选)。

安装本分支依赖，准备好 [Qwen 和音视频 VAE](docs/WEIGHTS.md) 后，在仓库根目录执行下载和预检。已有权重时，直接将 `MAGI2_RR_DIR` 设为包含 `magi2_int4.json` 和 `model.safetensors.index.json` 的目录，跳过下载命令。

```bash
export MAGI2_RR_DIR=/data/MAGI-2-INT4-RedRoman/base
HF_HUB_OFFLINE=0 hf download Huage001/MAGI-2-INT4-RedRoman-W4A8 --local-dir "$MAGI2_RR_DIR"
bash run.sh --quant int4 --check
```

Hugging Face 仓库名中的 W4A8 指 4 位权重搭配 8 位激活。这里的 `--quant int4` 读取同一套 G64 权重，路由专家默认使用 W4A16（FP16 激活）。A100 可加 `MAGI2_RR_ACT_BITS=4` 选择原生 INT4 W4A4，部分稠密投影使用动态 W8A8。服务通过 `MAGI2_QUANT=int4` 启动。集成超分需八卡。详见[生成、超分和校验示例](docs/INT4.md)。

## 1. 安装

使用 Linux、Python 3.12、FFmpeg、ffprobe、Git、C++ 编译器和匹配 PyTorch 的 CUDA Toolkit（含 nvcc）。目标硬件需支持 BF16。推荐先在同型号的 8 张大显存 GPU 上验证。GPU 资源须由调度器或操作者分配，脚本遵循 `CUDA_VISIBLE_DEVICES`，也支持用 `MAGI2_DEVICES` 显式覆盖。

下方以 CUDA 12.8 为例。请在仓库根目录用 Bash 执行，先装好依赖再加载离线环境。

```bash
git branch --show-current              # Nvidia
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-venv.txt
nvcc --version
MAX_JOBS=4 BLOCK_SPARSE_ATTN_FORCE_BUILD=TRUE \
    python -m pip install --no-build-isolation -r requirements-sparse.txt
python -m pip check
export MAGI2_ASSETS="$PWD"             # 或包含 ckpt 和 sr/ckpt 的目录
source env.sh
python -c 'import torch, triton, block_sparse_attn, h3_sparse_attention; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())'
```

`requirements-sparse.txt` 固定 [Spark-H3](https://github.com/zechengtang/Spark-H3) 和 [Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention) 的上游提交。使用源码安装需要访问 GitHub 和 CUTLASS 子模块。纯全注意力 MAGI 原片可暂时跳过该文件，用 `MAGI2_RESIDENT_SR=0` 和 `--no-sparse --no-sr`。默认 LTX 和 Wan 都依赖官方块稀疏扩展。Wan 另有[带同一掩码的 SDPA 对照和按阶段调用统计](docs/USAGE.md#wan-flashvsr-自注意力)。

## 2. 先用小张量验卡

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7   # 按实际分配调整
source env.sh
source sr/ltx_env.sh
bash opt/run_fast.sh --plan --prompt "A fox." --resolution 512p --fps 12.5 --seconds 10
python -m unittest -v inference.model.test_official_spark inference.model.test_official_block
MAGI2_TEST_DEVICE=cuda:0 MAGI2_CUDA_TRITON=1 python -m unittest -v inference.model.test_cuda_quant
LTX_TEST_CUDA=cuda:0 python -m unittest -v sr.test_official_bsa sr.test_ltx_int8
torchrun --standalone --nproc_per_node=8 opt/smoke_parallel.py --sparse
torchrun --standalone --nproc_per_node=8 sr/test_tp_linear.py --device cuda
```

`opt/smoke_parallel.py` 用 64 个 Q 头、8 个 KV 头和逐头 Sink，对比 KV All-Gather、单独换头及合并 QKV 的 Ulysses。加 `--sparse` 后，分别测试两种官方算子的全保留率和 10% 路由，检查 padding 行和数值。CPU 机器可运行 `torchrun --standalone --nproc_per_node=4 opt/smoke_parallel.py --cpu` 检查 Gloo 布局。测试中若显示 skipped，须核对对应依赖与硬件。

## 3. 加载权重和运行服务

按[权重清单](docs/WEIGHTS.md)准备授权文件。默认使用原始权重动态 W8A8，清单约 954 GiB，完整专家缓存另需约 435 GiB，超分另计。预留足够的主机内存供专家卸载和预取。首次加载会生成缓存并编译算子。服务仅在本机监听 8088，后台启动后需等待 `/health` 可用。

```bash
source env.sh
sha256sum -c --quiet SHA256SUMS
python fetch.py --check
python opt/preflight.py --complete
bash sr/run_sr.sh check                       # 已准备 LTX
bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh logs
bash opt/serve_magi2.sh status
curl -fsS http://127.0.0.1:8088/health
```

先测原片，再逐项打开稀疏、TeaCache 和超分。下方参数可加 `--dry-run` 离线预览。

```bash
base=(--prompt "A red fox in autumn woods." --seconds 2 --resolution 256p --fps 12.5 --seed 42)
python generate.py "${base[@]}" --no-sparse --no-teacache --no-sr
python generate.py "${base[@]}" --sparse --no-teacache --no-sr
python generate.py "${base[@]}" --sparse --teacache --sr-start 75% --sr-backend ltx --ltx-noise 0.6 --ltx-steps 2
python generate.py "${base[@]}" --sparse --teacache --sr-backend wan21 --sr-scale 4
python generate.py --prompt "A fox." --resolution 656x368 --fps 25 --seconds 2 --sr
```

原片和成片默认存入 `output/api_videos/`。日志位于 `logs/magi2_api.log`。用 `bash opt/serve_magi2.sh stop` 停止或 `bash opt/serve_magi2.sh restart` 重启。仅在四卡测试原片时，启动前设置 `export MAGI2_DEVICES=0,1,2,3 MAGI2_RESIDENT_SR=0`。切回八卡前清除或更新这两个变量。

## 4. 并行与调试

| 模块 | 默认策略 | 可调参数 |
| --- | --- | --- |
| MAGI | 序列并行和 MoE 专家分片，Qwen 分段 W8A8，VAE 并行解码 | `MAGI2_PARALLEL=classic` 关闭部分重叠优化，`MAGI2_ATTN_SP=ulysses` 切换全注意力通信 |
| MoE | 默认动态 W8A8，可选 RedRoman W4A16、SM80 G64 原生 W4A4 或 NVFP4 W4A4。4 位模式共享 CUDA 流式加载 | `MAGI2_CUDA_TRITON=1` 强制量化快路径，`0` 走 PyTorch，`auto` 编译失败会告警并回退。原生 G64 W4A4 需要分组调度器，禁用时会报错。NVFP4 另用 `MAGI2_NVFP4_BACKEND`。稀疏注意力独立设置 |
| 归一化 | PyTorch RMSNorm、RoPE、FP32 Sinkhorn | `MAGI2_ROPE=complex64` 对照旋转实现，`MAGI2_MHC=graph` 尝试 CUDA Graph |
| LTX-2.5 | W8A8 TP8，20% 块保留，预计算固定文本条件，干净音频参与细化 | 默认视频初始 sigma 为 0.909375，共 3 步。12.5 fps 时加时间 ×2，25 fps 只加空间 ×2 |
| Wan 2.1 | UniLatent 映射到 16 通道，FlashVSR 分块，原音封装 | 空间 ×2 或 ×4，保持源帧率。常驻服务会同时预载 LTX |
| 显存 | 专家按各卡可用显存自动调节，超分时让出空间并恢复 | `MAGI2_HBM_RESERVE_GIB` 设置预留量，`MAGI2_EXPERT_RESIDENT_GIB` 限制驻留预算，`MAGI2_PIN_EXPERTS=auto` 控制锁页 |

在八卡模式下 MAGI 和 LTX 复用同一组 GPU。控制消息与部分 CPU 数据走 Gloo。不同 GPU 的可用内存、互联与主机带宽会影响是否能运行和实际速度。请将首次加载时间、首次编译时间与连续请求的 `wall_s` 分开记录。

LTX TP8 对共用输入与相同旋转的投影复用量化结果。设置 `LTX_SHARED_QUANT=0` 可做对照，`LTX_SHARED_QUANT_MIB` 默认 512，限制一次注意力调用内的复用空间。`LTX_CONVROT_FUSED=auto` 对符合条件的 CUDA 输入尝试融合 ConvRot-256 和行量化，设为 `1` 强制启用，设为 `0` 关闭。保留原有张量并行通信和官方稀疏注意力。

## 来源与修改

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

以 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) 为基础。`opt/inference/**`、`opt/configs/**`、启动脚本和服务为本项目修改版，涉及并行、CUDA 算子、量化、注意力、采样、导出和接口。根目录工具、`opt/smoke_parallel.py` 与 `sr/**` 为新增或集成适配。请查阅 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[第三方说明](opt/THIRD_PARTY_LICENSES.md)、[UniLatent](sr/vendor/uni/LICENSE)、[LTX](sr/vendor/ltx/LICENSE) 和 [FlashVSR](sr/vendor/flash/LICENSE-FlashVSR)。
