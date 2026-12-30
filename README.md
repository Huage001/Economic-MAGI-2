# Economic-MAGI-2 · 昇腾版

基于 Sand AI MAGI-2 修改的非官方推理工程。当前分支 `main` 对应单机 Ascend 910B3 和 HCCL。[Nvidia 分支](https://github.com/Huage001/Economic-MAGI-2/tree/Nvidia) 使用 CUDA、NCCL 和两套上游稀疏算子。两边使用相同的客户端、HTTP 接口和超分交接格式。

| 入口 | 使用场景 |
| --- | --- |
| [权重与目录](docs/WEIGHTS.md) | Qwen、音视频 VAE、MAGI、UniLatent、LTX 和 FlashVSR |
| [校准版 W4A16](docs/INT4.md) | 下载 RedRoman G64 或自行校准转换，核对 1、2、4、8 卡设置 |
| [动态 W8A8](docs/W8A8.md) | 按 vLLM Ascend 配方加载 BF16 权重，按需保存分片缓存 |
| [生成参数](docs/USAGE.md) | 自定义尺寸、帧率、稀疏注意力、TeaCache、提前交接和 API |
| [分阶段超分](sr/COLD.md) | 1、2、4、8 卡用同一个原片导出分别运行 Wan 和 LTX |

[查看 910B3 实测表](docs/910B.md)。校准版 G64 W4A16 和动态 W8A8 都已在 1、2、4、8 卡上测试。每种配置分别生成 256p、512p、720p 的 10 秒原片，再执行 Wan ×2 和 LTX 时空 ×2，合计 72 个输出通过音视频解码检查。表中单独标出常驻与独立超分、服务启动和重跑条件。

## 选择权重

两种模式均支持 1、2、4、8 张卡。默认是 `w8a8`，使用新校准权重请显式选 `int4`。

- **INT4** 选用 [Huage001/MAGI-2-INT4-G64](https://huggingface.co/Huage001/MAGI-2-INT4-G64)。路由专家用 W4A16，在 Gate/Up 和 Down 前分别应用逐专家输入缩放。也可以用 [RedRoman/MAGI-2-INT4](https://github.com/RedRoman/MAGI-2-INT4) 的量化方法，通过本仓库的[采集与转换脚本](tools/redroman/CALIBRATION.md)从原始 BF16 分片重新校准。
- **INT8** 从原始 BF16 启动，使用 [vLLM Ascend 动态 INT8 MoE 配方](https://github.com/vllm-project/vllm-ascend/blob/main/examples/quantization/llm-compressor/w8a8_int8_dynamic_moe.py)。权重逐输出通道对称量化，激活逐 token 动态量化，路由和输出头保留浮点。引擎直接打包 MAGI 的三维专家参数，默认不写磁盘缓存。

## 环境

原部署环境为 Linux aarch64、Python 3.12、PyTorch 2.7.1、匹配的 torch_npu、torchvision、torchaudio 和 CANN 9.0.1。用已安装该组合的镜像，确认 `npu-smi info`、FFmpeg 和 ffprobe 可用。预编译的 [AscendC 动态库](libexec) 依赖对应 ABI。跨设备或变更版本时需要重新验证。使用 Bash，在仓库根目录执行。

```bash
python3.12 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-venv.txt
# 若已加载工具包的 set_env.sh，env.sh 默认使用 ASCEND_HOME_PATH
# export MAGI2_CANN=/path/to/cann-9.0.1
export MAGI2_ASSETS="$PWD"   # 或包含 ckpt 和 sr/ckpt 的外部目录
source env.sh
python -c 'import torch, torch_npu; print(torch.npu.device_count())'
sha256sum -c --quiet SHA256SUMS
```

## 启动和验证

以下命令在同一个 Bash 会话中运行。准备好[辅助权重](docs/WEIGHTS.md)后，从下面三种情况中选一种。

```bash
# 1. 已有 G64 校准权重，直接指向包含 magi2_int4.json 的目录
export MAGI2_QUANT=int4
export MAGI2_RR_DIR=/data/MAGI-2-INT4-G64-calibrated-20261230/base
bash run.sh --quant int4 --check

# 2. 还没有 G64 权重，下载到新目录
# export MAGI2_QUANT=int4 MAGI2_RR_DIR="$MAGI2_CKPT_ROOT/int4-g64"
# bash convert_int4.sh --download
# bash run.sh --quant int4 --check

# 3. 使用官方全量 BF16 分片并在启动时量化
# export MAGI2_QUANT=w8a8
# python fetch.py --check
# bash run.sh --quant w8a8 --check
```

指定空闲物理卡。以下示例只开基础模型服务，既能生成原片，也能导出两种超分通用的输入。API 默认监听本机 8088，服务日志在 `logs/`，任务目录在 `output/api_videos/`。首次使用校准版 G64 会尝试[编译输入缩放算子](opt/g64_invop/README.md)，需要对应版本的 CANN 开发环境和 CMake。

```bash
export MAGI2_DEVICES=0,1,2,3  # 也可选 0、0,1 或 0,1,2,3,4,5,6,7
export MAGI2_RESIDENT_SR=0
bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh status
# 等待加载完成，确认 /health 的 status、world_size 和 quant
curl -fsS http://127.0.0.1:8088/health
python generate.py --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 512p --fps 12.5 --seconds 10 --seed 42 --sparse --teacache --export-latent
```

返回的 `generation.job_dir` 内有原片和 `sample_000.wan.safetensors`。按[分阶段超分](sr/COLD.md)在另一组空闲卡上运行，或在基础服务空闲时先用 `bash opt/serve_magi2.sh stop` 释放原卡。只需要原片时把 `--export-latent` 换成 `--no-sr`。

准备好全部超分权重后，八卡也可以启用同一进程组的常驻超分。先停止本目录的基础服务，再运行以下命令。启动前请确认所选卡空闲。

```bash
export MAGI2_DEVICES=0,1,2,3,4,5,6,7 MAGI2_RESIDENT_SR=1
bash opt/serve_magi2.sh start
# 等待 /health 返回可用的 sr_backends，任选一种
python generate.py --prompt "A fox in autumn woods." --resolution 256p \
  --seconds 10 --fps 12.5 --no-sparse --teacache --sr-backend wan21 --sr-scale 2
python generate.py --prompt "A fox in autumn woods." --resolution 512p \
  --seconds 10 --fps 12.5 --sparse --teacache --sr-start 75% --sr-backend ltx
```

## 推理策略

- MAGI 使用 16 步、序列并行和 MoE 专家分片，Qwen 分段运行。全注意力默认只做一次合并的 KV All-Gather，保留 64 个 Q 头、8 个 KV 头和逐头 Sink。`MAGI2_ATTN_SP=ulysses` 可切换回双 All-to-All。
- 稀疏注意力走 Ulysses，沿用 [Ascend-H3](https://github.com/Huage001/Ascend-H3) 的昇腾实现。显式 `--sparse` 前 4 步走 Spark-H3，余下 12 步走 128 token 块稀疏。默认各保留约 10%，非目标视频部分保持全注意力。自动策略在视频 token 数少于 14337 时选全注意力。
- 八卡常驻 LTX 使用 TP8 和 W8A8，块保留比例为 20%。固定文本条件直接读缓存。12.5 fps 时追加时间 ×2，25 fps 只做空间 ×2。音频不加噪，细化时参与前向。Wan 2.1 可做空间 ×2 或 ×4，保留原帧率和音轨。FlashVSR 默认使用[昇腾原生 128 × 128 块稀疏注意力](docs/USAGE.md#wan-flashvsr-自注意力)，无需另换权重。
- 若本机预编译稀疏或 mHC 库不兼容，可先设置 `MAGI2_SPARSE_ASCENDC=0 MAGI2_MHC=eager MAGI2_MHC_MIX_ASCENDC=0` 并导出后排查。分辨率、时长和显存余量都影响可行性。

## 离线测试

```bash
python -m unittest test_generate test_rr_api
PYTHONPATH=opt:sr python -m unittest sr.test_bundle sr.test_ltx_stage sr.test_flash_grid sr.test_flash_bsa sr.test_int4_residency
python generate.py --dry-run --prompt "A fox." --resolution 656x368 --fps 25 --sr-backend wan21 --sr-scale 4
```

这些测试检查参数和数据交接。真机验证应分别保留原片和超分任务的 JSON、耗时与输出视频，区分首次启动和热请求。

## 来源与修改

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

以 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) 为基础。`opt/inference/**`、`opt/configs/**` 与启动入口为本项目修改版，涉及并行、量化、注意力、采样、导出和服务。根目录工具、`opt/native/`、`libexec/` 与 `sr/` 为新增或集成适配。请查阅 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[第三方说明](opt/THIRD_PARTY_LICENSES.md) 以及 [UniLatent](sr/vendor/uni/LICENSE)、[LTX](sr/vendor/ltx/LICENSE)、[FlashVSR](sr/vendor/flash/LICENSE-FlashVSR) 各自许可。
