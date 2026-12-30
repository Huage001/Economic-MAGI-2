# Economic-MAGI-2 · Ascend 950DT（A5）

`A5` 分支支持单机 1、2、4、8 卡推理。默认运行 **MXFP4-H32**，也可从官方 BF16 分片启动 **动态 INT8（W8A8）**。两种模式共用 MAGI-2 服务、稀疏注意力、TeaCache、提前交接、LTX-2.5 和 Wan 2.1 FlashVSR。仓库附源码、Linux ARM64 原生库和固定的 LTX 文本条件，模型权重另行准备。

| 需求 | 入口 |
| --- | --- |
| 准备已有 MXFP4、下载地址、BF16 或超分模型 | [权重和路径](docs/WEIGHTS.md) |
| 从 BF16 采样校准、量化和断点恢复 | [MXFP4 量化工具](opt/quant/README.md) |
| 分卡、分辨率、帧率、超分参数和 HTTP 接口 | [推理指南](docs/USAGE.md) |
| 重编 Rust、ACLNN 和 Ascend C 算子 | [原生组件](opt/native/README.md) |
| 实机测试与校准依据 | [950 验证记录](docs/VALIDATION.md) |

## 环境

在 Linux AArch64、Ascend 950DT 上使用匹配的运行时。实机为 CANN 9.2.1、Python 3.12、PyTorch 2.10.0、torch_npu 2.10.0.post7、torchvision 0.25、torchaudio 2.10、Triton 3.6.0 和 triton-ascend 3.6.0.post2。先在镜像内安装这组硬件依赖，确保 `npu-smi`、`ffmpeg`、`curl`、`setsid` 和 `flock` 可用。Spark-H3 的代理补偿部分使用 Triton Ascend，块稀疏注意力使用 `torch_npu.npu_block_sparse_attention`。

```bash
# 从仓库根目录执行。已经有匹配环境时可跳过创建虚拟环境和安装依赖。
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-venv.txt
export MAGI2_CANN=/usr/local/Ascend/cann-9.2.1
export MAGI2_ASSETS=/path/to/assets
source env.sh
python opt/native/check_950.py --load
```

所有模型目录覆盖项应在 `source env.sh` 前设置。使用外部 Python 环境时，设置 `MAGI2_VENV` 或激活环境并确保 `python` 指向它。环境 ABI 改变后请在目标机器重编。

## 启动与请求

```bash
# 先离线查看分卡，不加载权重
export MAGI2_DEVICES=0,1,2,3
bash run.sh --quant mxfp4 --plan --resolution 540p --seconds 10 --fps 12.5

# 默认读取 ckpt/mxfp4。若权重尚未就绪，请先阅读下方的首次启动规则。
MAGI2_QUANT=mxfp4 bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh logs
bash opt/serve_magi2.sh status
```

服务默认监听 `127.0.0.1:8088`。等待 `/health` 返回 `status=ok`，再从同一份代码目录调用。启动时若找到 LTX Transformer，默认预载超分。只有基础模型时设置 `MAGI2_RESIDENT_SR=0`。

```bash
python generate.py --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42 --sparse --teacache --no-sr

# 需要已配置超分权重，提前到第 12 步交接
python generate.py --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 896x512 --fps 12.5 --seconds 10 --seed 42 \
  --sr-start 75% --sr-backend ltx --ltx-noise 0.6 --ltx-steps 2

# Wan ×4，10 秒输出 1792×1024、125 帧，需另备 5 个 FlashVSR 文件
python generate.py --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 256p --fps 12.5 --seconds 10 --seed 42 \
  --no-sparse --teacache --sr-backend wan21 --sr-scale 4

# 切换到 INT8。服务会从原始 BF16 分片逐 rank 量化。
MAGI2_QUANT=int8 bash opt/serve_magi2.sh restart
bash opt/serve_magi2.sh status
# 完成全部任务后停止
bash opt/serve_magi2.sh stop
```

### 首次启动规则

- **MXFP4** 默认优先复用 `MAGI2_MXFP4_DIR` 下的成品。若没有清单、已设置 `MAGI2_MXFP4_URL`，则从指定 Hugging Face 模型仓库下载。地址默认留空，此时从 `MAGI2_BF16_DIR` 自动量化。只想检查和加载本地成品时，设置 `MAGI2_MXFP4_SOURCE=local`，可防止启动下载或量化。
- 950 实机使用 **Gate/Up 按头校准 `head025`、Down 无平滑**。初次转换若无 `MAGI2_MXFP4_CALIB` 会先采集激活峰值。显式指定 `MAGI2_MXFP4_SMOOTH=none` 可免校准转换，结果与实机已有的分片不同。请为不同配方使用不同目录。加载成品无需校准数据。
- **INT8** 支持 `MAGI2_QUANT=int8` 或 `w8a8`，服务统一报告 `w8a8`。采用 [vLLM Ascend 动态 MoE 示例](https://github.com/vllm-project/vllm-ascend/blob/main/examples/quantization/llm-compressor/w8a8_int8_dynamic_moe.py) 的 [INT8 粒度](https://github.com/vllm-project/compressed-tensors/blob/main/src/compressed_tensors/quantization/quant_scheme.py#L376-L392)。按输出通道对称量化权重，按 token 动态对称量化激活，保留浮点路由器和输出头。MAGI 的专家为三维权重，加载器直接处理各卡负责的专家，无需安装 vLLM 或 llm-compressor。默认不写磁盘缓存，可用 `MAGI2_W8A8_CACHE` 指定复用目录。
- Rust 引擎负责 MXFP4 MoE 的驻留、换入换出和执行。稠密投影与 Qwen 默认仍使用 W8A8。注意力、采样、分布式调度和超分由 Python、PyTorch 与昇腾算子执行。

## 来源

以 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) 为基础。`opt/inference/`、`opt/configs/` 和启动入口含本项目修改，涉及并行、量化、注意力、采样、导出和服务。原生组件与超分为新增或集成适配。请查阅 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[第三方说明](opt/THIRD_PARTY_LICENSES.md) 及 [UniLatent](sr/vendor/uni/LICENSE)、[LTX](sr/vendor/ltx/LICENSE)、[FlashVSR](sr/vendor/flash/LICENSE-FlashVSR) 各自许可。
