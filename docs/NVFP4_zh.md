# NVFP4 本地量化、下载与启动

[English](NVFP4.md) · **中文**

[NVFP4 目录](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4) 已建立，暂未发布成品。首次使用时从 [MAGI-2 BF16](https://huggingface.co/sand-ai/MAGI-2) 采集校准数据并在本地转换，后续直接复用本地成品。请在 `main` 分支的仓库根目录执行。选择 `--quant nvfp4` 后，MAGI 的 36 层 MoE 路由专家使用 W4A4。其余符合条件的 DiT 大矩阵默认动态 W8A8，Qwen、VAE、LTX 和 Wan 维持各自的精度。`bash example.sh` 与无参数 `bash run.sh` 默认选择 G64 INT4 W4A4。运行 `bash example.sh --quant nvfp4` 可切换到 NVFP4，默认生成 512p、10 秒、12.5 fps 原片，再执行 LTX 两步超分。带参数的 `bash run.sh --quant nvfp4 --prompt ...` 只生成原片。

**A100 使用说明**　SM80 没有原生 NVFP4 指令。`MAGI2_NVFP4_BACKEND=auto` 会回退到保留 W4A4 舍入的参考实现，解量化后做 BF16 矩阵乘。参考实现主要用于小规模验证。A100 的原生四位矩阵乘请选 [G64 INT4 W4A4](INT4_zh.md)。

## 首次启动

先按 [中文安装说明](../README_ZH.md#1-配置环境)（[English](../README.md#1-install)） 安装依赖。原生 NVFP4 路径面向 SM100、SM120。离线编译使用 Triton 3.6.0，建议给 Blackwell 单独建环境，在安装依赖和编译稀疏算子**之前**选用 [PyTorch 的 CUDA 12.8 组合](https://pytorch.org/get-started/previous-versions/)。

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch, triton; print(torch.__version__, triton.__version__)'
```

先设路径和卡号。默认路径以 `MAGI2_CKPT_ROOT` 为准。若省略该变量，使用 `$MAGI2_ASSETS/ckpt`。建议使用绝对路径。

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_DEVICES=0,1,2,3,4,5,6,7
source env.sh
bash run.sh --quant nvfp4 --plan
```

`MAGI2_NVFP4_DIR` 默认为 `$MAGI2_CKPT_ROOT/nvfp4`。目录已有成品时，启动器直接复用。重新转换或更换配方时请指向新目录。`--source quantize` 指定本地转换，`--source local` 只读取已有成品，`--source download` 指定下载。`MAGI2_QUANT_SOURCE` 优先于 `MAGI2_NVFP4_SOURCE`。

默认的 `--source auto` 先复用本地成品，再续跑未完成的转换或下载。首次准备时默认从内置的 NVFP4 子目录下载，与 MXFP4 采用相同流程。成品发布前，首次安装请按下节显式选择本地转换。

### 从 BF16 启动

```bash
export MAGI2_BF16_DIR="$MAGI2_CKPT_ROOT/base"
python prepare_base.py --all
export MAGI2_NVFP4_DIR="$MAGI2_CKPT_ROOT/nvfp4"
export MAGI2_NVFP4_SOURCE=quantize
export MAGI2_NVFP4_CALIB="$MAGI2_CKPT_ROOT/magi2_redroman_calib_amax.safetensors"
export MAGI2_W8A8_CACHE=""
bash run.sh --quant nvfp4 --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42
```

- 需要原始 BF16 的 `base/` 和[推理辅助权重](WEIGHTS_zh.md)。已有 950 的同格式 amax 文件时，将 `MAGI2_NVFP4_CALIB` 指向该文件，保持它在成品目录之外。复用它可跳过整个 W8A8 校准。
- 首次采集支持 1、2、4、8 卡，需要空闲设备、Qwen 和 BF16 原始权重。校准过程关闭 TeaCache，用三条提示词和种子 42、202、303 执行 448×256、12.5 fps、10 秒的 16 步音视频联合去噪。按从零开始的步号 0、5、10、15 记录真实路由输入，排除 padding。跳过 VAE 解码。
- 校准输出 72 个 FP32 张量。每层 Gate/Up 为 `[4096,512]`，Down 为 `[4096,2048]`。数据约 1.41 GiB。上例关闭 W8A8 磁盘缓存。将 `MAGI2_W8A8_CACHE` 设为可写的本地目录时，另需约 435 GiB。
- 成品另占约 278 GiB，含约 243 GiB 专家、34.8 GiB 其余 DiT 权重。请留出临时写入空间。已有校准文件时可用 1、2、4 或 8 卡分片转换。默认每张卡一次处理 8 个专家，显存紧张可减小 `MAGI2_NVFP4_CHUNK_EXPERTS`。
- 转换按源文件分给多个进程，按专家头原子写入。中断后原命令重跑，核对源文件信息、配方、校准文件摘要和已完成分片的内容摘要，复用有效分片。最后写入 `nvfp4_manifest.json`。正常启动执行结构与元数据检查，不会每次读取全部权重计算摘要。

只准备权重时使用 `python prepare_quant.py --quant nvfp4 --source quantize`。单独采集或调试转换可直接调用下列入口。

```bash
bash opt/quant/calibrate.sh --source "$MAGI2_BF16_DIR" --output "$MAGI2_NVFP4_CALIB" --steps 0,5,10,15
CUDA_VISIBLE_DEVICES="$MAGI2_DEVICES" python -m torch.distributed.run --standalone --nproc_per_node=8 \
  --module quant.quantize_magi2_4bit --device cuda --source "$MAGI2_BF16_DIR" \
  --dest "$MAGI2_NVFP4_DIR" --calib "$MAGI2_NVFP4_CALIB" --smooth-gu head025 --smooth-dn none
```

直接使用 `torch.distributed.run` 时，进程数需等于设备数。可用 `--prompts` 传入自定义校准 JSON 数组，每项包含 `prompt` 和整数 `seed`，可选 `name`。

### 成品发布后下载

下面的命令适用于 [NVFP4 权重](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/NVFP4) 发布后。下载器内置 `hf://Huage001/Economic-MAGI-2/NVFP4`，只需另备辅助文件。下载中断时用相同配置重跑。

```bash
python prepare_base.py --aux
python prepare_quant.py --quant nvfp4 --source download
```

可用 `MAGI2_NVFP4_URL` 或 `--url` 指定其他 Hugging Face 模型目录，用 `MAGI2_NVFP4_REVISION` 或 `--revision` 指定分支、标签或提交。更换来源时使用新的 `MAGI2_NVFP4_DIR`，避免复用原有成品。

在公共仓库发布时，把下列权重与两份索引直接放在 `NVFP4/`，并加入 `SHA256.json`。该清单与 MXFP4 同格式，用文件名映射到 SHA-256 摘要，覆盖两份索引和全部 safetensors（含音频统计）。下载器会检查清单和模型布局。

### 复用本地成品

转换完成后，`MAGI2_NVFP4_DIR` 应含下列文件。`bash run.sh --quant nvfp4 --check` 还会核对模型布局和 Qwen、EAR、Turbo VAE 等辅助文件。

```text
nvfp4_manifest.json
model.safetensors.index.json
audio_latent_stats.safetensors
dense-*.safetensors
experts-*.safetensors
LICENSE
NOTICE
```

```bash
export MAGI2_NVFP4_DIR=/data/MAGI-2/ckpt/nvfp4
export MAGI2_NVFP4_SOURCE=local
bash run.sh --quant nvfp4 --check
MAGI2_NVFP4_BACKEND=auto MAGI2_ATTN=full bash run.sh --quant nvfp4 \
  --prompt "A fox in snow." --resolution 256p --fps 12.5 --seconds 10 --seed 42
```

## 常驻服务和超分

在本机已转换或准备好 BF16 时启动服务。准备工作在前台执行，完成后启动后台推理。只测原片时用 `MAGI2_RESIDENT_SR=0`。集成超分支持 1、2、4、8 卡，需要足够显存和[超分权重](WEIGHTS_zh.md)，使用原有固定文本条件和干净音频联合前向。

```bash
export MAGI2_QUANT=nvfp4 MAGI2_NVFP4_SOURCE=quantize MAGI2_DEVICES=0,1,2,3,4,5,6,7
export MAGI2_RESIDENT_SR=1 MAGI2_NVFP4_BACKEND=auto
bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh status
# 等待 /health 返回 quant=nvfp4，确认 sr_backends
python generate.py --quant nvfp4 --prompt "A fox in snow." --resolution 256p \
  --fps 12.5 --seconds 10 --sparse --teacache --sr-start 75% \
  --sr-backend ltx --ltx-steps 2
python generate.py --quant nvfp4 --prompt "A fox in snow." --resolution 256p \
  --fps 25 --seconds 10 --no-sparse --no-teacache --sr-backend wan21 --sr-scale 4
```

客户端传入的 `--quant` 核对服务精度。切换精度需要重启服务。两步 LTX 默认视频 sigma 为 `0.725 → 0.421875 → 0`。其余参数见[生成说明](USAGE_zh.md)。

## 量化配方和验证

[校准脚本](../opt/quant/collect_calib_amax.py) 和 [转换脚本](../opt/quant/quantize_magi2_4bit.py) 沿用 950 MXFP4 运行记录的平滑和 H32 旋转。默认 `MAGI2_NVFP4_SMOOTH_GU=head025`，每头 256 个专家共享输入通道的平滑系数，指数 0.25。`MAGI2_NVFP4_SMOOTH_DN=none`。两处都可选 `none`、`head025`、`head050`、`expert025`、`expert050`。两处均为 `none` 时跳过校准。权重除以平滑系数，输入乘以同一系数，两侧均沿 K 轴应用归一化 H32。

本分支使用 `magi2-nvfp4-h32-g16-v1`，每 16 个值共享 E4M3FN 块缩放，两个 E2M1 值按低位在前打包为一个字节，权重每专家、激活每行还有 FP32 缩放。每个投影每个头单独保存，共 1152 个专家分片。无法直接加载昇腾 MXFP4 或 RedRoman S4。原生路径使用 [Triton dot_scaled](https://triton-lang.org/main/python-api/generated/triton.language.dot_scaled.html)，Gate/Up 平滑按头共享时可在 top-k 展开前打包激活。

| MAGI2_NVFP4_BACKEND | 用途 |
| --- | --- |
| `auto` | 默认尝试原生算子。设备或编译不支持时警告并回退到慢速参考实现 |
| `native` | 真机验收与测速。要求 SM100 或 SM120，原生路径不可用时报错 |
| `reference` | 使用同一 W4A4 舍入规则，再逐个活跃专家解码计算。仅建议小规模对照 |

单机支持 1、2、4、8 卡的 [CUDA 专家预取](INT4_zh.md#专家常驻与预取)。八卡每卡 72 个头，专家约 30.375 GiB，打开稠密 W8A8 后另约 17.938 GiB，静态 DiT 约 **48.31 GiB/卡**。这个数不含激活、通信、文本编码、VAE、预取和超分。默认按 4096 个 token 分块。

```bash
source env.sh
python -B -m unittest -v quant.test_nvfp4 quant.test_prepare quant.test_calibration
python -B -m unittest -v cuda_rr.test_nvfp4_native
```

**历史验证范围**　已在 CPU 验证小模型转换、加载、路由、恢复，使用真实 BF16 和校准文件抽验了第 2 层第 0 头。512 个平滑系数与 950 脚本逐值一致，旋转后 Gate/Up 和 Down 权重的解码相对 L2 误差分别约 9.51% 和 9.53%。SM100 和 SM120 的 44 项算子配置通过离线 PTX 和 cubin 编译。硬件测试在没有对应设备时会跳过。上述记录未覆盖 NVFP4 整模转换、真实下载、CUDA 端到端出片和速度、画质验收。
