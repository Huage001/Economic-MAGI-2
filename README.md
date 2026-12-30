# Economic-MAGI-2 · 昇腾版

基于 Sand AI MAGI-2 修改的非官方推理工程。当前分支 `main` 对应单机 Ascend 910B3 和 HCCL。[Nvidia 分支](https://github.com/Huage001/Economic-MAGI-2/tree/Nvidia) 使用 CUDA、NCCL 和两套上游稀疏算子。两边使用相同的客户端、HTTP 接口和超分交接格式。

| 入口 | 适用场景 |
| --- | --- |
| [权重与目录](docs/WEIGHTS.md) | 准备原始分片、可选 W4A8、UniLatent、LTX 和 FlashVSR |
| [可选 RedRoman INT4](docs/INT4.md) | 1/2/4/8 卡原版精度 W4A16（Ascend C FP16-NZ + Pure-Rust 三流）、权重校验、原片和两种超分 |
| [生成与超分](docs/USAGE.md) | 自定义分辨率、12.5 或 25 fps、TeaCache、稀疏注意力、提前交接、HTTP 分步调用 |
| [启动脚本](opt/serve_magi2.sh) | W8A8 支持 4/8 卡，RedRoman INT4 支持 1/2/4/8 卡 |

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

Hugging Face 仓库名中的 W4A8 指 4 位权重搭配 8 位激活。这里的 `--quant int4` 读取同一套 G64 权重，路由专家保持**100% 原版 W4A16 精度（FP16 激活）**，并已适配 Ascend C 直出 FP16 `FRACTAL_NZ` 异步解包与 Pure-Rust 1/2/4/8 卡 NUMA 三流调度（8 卡含常驻超分默认走 `w4a16_nz` + 瞬态 NZ 槽 + `Int4Residency`，1/2/4 卡走 `rust_w4a16_nz`），部分稠密投影使用动态 W8A8。服务通过 `MAGI2_QUANT=int4` 启动。详见[1/2/4/8 卡生成、超分和校验示例](docs/INT4.md)。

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
python fetch.py --check
python opt/preflight.py --complete
bash sr/run_sr.sh check     # 需要 LTX 权重
```

服务默认开启 W8A8，首次生成专家缓存需要大量磁盘、主机内存与时间。原始文件约 954 GiB，完整专家缓存约 435 GiB，超分权重另计。目录里仅附固定的 LTX 文本条件，不包含模型分片。仅有 MAGI 权重时跳过最后一行，并在启动前设置 `export MAGI2_RESIDENT_SR=0`。

## 启动和验证

```bash
export MAGI2_DEVICES=0,1,2,3,4,5,6,7
bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh logs
bash opt/serve_magi2.sh status
curl -fsS http://127.0.0.1:8088/health

python generate.py --prompt "A fox in autumn woods." --resolution 256p \
  --seconds 2 --fps 12.5 --no-sparse --no-teacache --no-sr
python generate.py --prompt "A fox in autumn woods." --resolution 512p \
  --seconds 10 --fps 12.5 --sparse --teacache --sr-start 75% --sr-backend ltx
```

启动在后台执行，等待健康检查返回再提交请求。默认仅监听本机 8088。进程记录与日志在 `logs/`，生成结果在 `output/api_videos/`。停止和重启分别使用 `bash opt/serve_magi2.sh stop`、`bash opt/serve_magi2.sh restart`。仅跑四卡时用 `MAGI2_DEVICES=0,1,2,3 MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start`。请使用分配给当前任务的空闲卡。

## 推理策略

- MAGI 使用 16 步、序列并行和 MoE 专家分片，Qwen 分段运行。全注意力默认只做一次合并的 KV All-Gather，保留 64 个 Q 头、8 个 KV 头和逐头 Sink。`MAGI2_ATTN_SP=ulysses` 可切换回双 All-to-All。
- 稀疏注意力走 Ulysses，沿用 [Ascend-H3](https://github.com/Huage001/Ascend-H3) 的昇腾实现。显式 `--sparse` 前 4 步走 Spark-H3，余下 12 步走 128 token 块稀疏。默认各保留约 10%，非目标视频部分保持全注意力。自动策略在视频 token 数少于 14337 时选全注意力。
- LTX 使用同一组八卡 TP8 和 W8A8，块保留比例为 20%。固定文本条件直接读缓存。12.5 fps 时追加时间 ×2，25 fps 只做空间 ×2。音频不加噪，细化时参与前向。Wan 2.1 可做空间 ×2 或 ×4，保留原帧率和音轨。FlashVSR 默认使用[昇腾原生 128 × 128 块稀疏注意力](docs/USAGE.md#wan-flashvsr-自注意力)，无需另换权重。
- 若本机预编译稀疏或 mHC 库不兼容，可先设置 `MAGI2_SPARSE_ASCENDC=0 MAGI2_MHC=eager MAGI2_MHC_MIX_ASCENDC=0` 并导出后排查。W4A8 的解包库有独立的硬件要求。分辨率、时长和显存余量都影响可行性。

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
