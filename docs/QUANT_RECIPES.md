# MAGI-2 量化准备

从仓库根目录执行 `source env.sh`。三个分支共用 `prepare_quant.py`，实际推理启动时会先调用它。已经有成品时，直接设置下表中的本地目录。目录中应包含清单、专家分片、稠密权重和音频统计。文本编码器和音视频 VAE 仍需单独准备。

| 分支 | `--quant` | 本地目录变量及默认位置 | 可选下载变量 |
|---|---|---|---|
| 三个分支 | `w8a8` | 原始 BF16，`$MAGI2_CKPT_ROOT/base` | 无需下载 INT8 |
| main、Ascend910B | `int4` | `MAGI2_RR_DIR`，`$MAGI2_CKPT_ROOT/int4-g64` | `MAGI2_INT4_URL` |
| main | `nvfp4` | `MAGI2_NVFP4_DIR`，`$MAGI2_CKPT_ROOT/nvfp4` | `MAGI2_NVFP4_URL` |
| Ascend950 | `mxfp4` | `MAGI2_MXFP4_DIR`，`$MAGI2_CKPT_ROOT/mxfp4` | `MAGI2_MXFP4_URL` |

## 选择来源

`--source` 优先于 `MAGI2_QUANT_SOURCE`，其次读取相应的 `MAGI2_INT4_SOURCE`、`MAGI2_NVFP4_SOURCE` 或 `MAGI2_MXFP4_SOURCE`。默认 `auto`。已存在的成品清单优先，常规启动会继续检查分片。切换配方请更换目标目录。

| 模式 | 缺少成品时的行为 |
|---|---|
| `local` | 立即报缺失文件，不下载，不量化 |
| `download` | 从指定的 Hugging Face 模型目录下载 |
| `quantize` | 从 BF16 读取权重，按需采集激活峰值，转换并保存 |
| `auto` | 续跑已启动的转换。新任务有下载地址时下载，否则量化 |

下载地址默认留空。可以填写仓库 ID、`hf://owner/model/path`、`https://huggingface.co/owner/model/tree/main/path`。对应的 `MAGI2_INT4_REVISION`、`MAGI2_NVFP4_REVISION`、`MAGI2_MXFP4_REVISION` 可指定版本。也可对单次命令使用 `--url` 与 `--revision`。私库使用本机 Hugging Face 登录或 `HF_TOKEN`。每次下载固定到提交哈希，默认 16 个下载线程，可用 `MAGI2_DOWNLOAD_WORKERS` 修改。中断后重跑，检查通过再将临时目录改名。成品目录中的索引使用扁平的 safetensors 文件名。

以 G64 为例，下列命令分别演示本地加载、下载和本地转换。按需要选择一种。其余格式使用表中对应变量和精度名称。

```bash
source env.sh
export MAGI2_DEVICES=0,1,2,3
export MAGI2_QUANT=int4
export MAGI2_RR_DIR=/data/weights/int4-g64
export MAGI2_QUANT_SOURCE=local
python prepare_quant.py --quant "$MAGI2_QUANT"
```

```bash
export MAGI2_QUANT_SOURCE=download
export MAGI2_INT4_URL=""  # 填入自己的 Hugging Face 仓库或目录
python prepare_quant.py --quant int4
```

```bash
export MAGI2_BF16_DIR="$MAGI2_CKPT_ROOT/base"
export MAGI2_QUANT_SOURCE=quantize
python prepare_quant.py --quant int4
```

`MAGI2_RR_DIR` 未指定时，保留启动器对 `int4-g64`、相邻 G64 目录、`ckpt/int4` 以及旧版 RedRoman 目录的搜索顺序。要重新量化请显式指向一个新目录。四位量化首次运行需要原始 BF16、Qwen 和空闲加速卡。已设置合适的校准文件时可跳过采集。下载成品不要求原始 BF16 DiT。

main 分支的 NVFP4 和 950DT 的 MXFP4 首次转换分别执行下列命令。两者共用同一个 BF16 根目录约定，输出写入各自的子目录。

```bash
# main（NVIDIA A100）
python prepare_quant.py --quant nvfp4 --source quantize
# Ascend950
python prepare_quant.py --quant mxfp4 --source quantize
```

## 配方

- **动态 INT8** 采用 [vLLM Ascend 官方示例](https://github.com/vllm-project/vllm-ascend/blob/main/examples/quantization/llm-compressor/w8a8_int8_dynamic_moe.py) 的 [INT8 预设](https://github.com/vllm-project/compressed-tensors/blob/main/src/compressed_tensors/quantization/quant_scheme.py)。加载 BF16 时，每个进程按输出通道对本地专家和适用的稠密投影做对称量化，推理时激活按 token 动态量化。保留浮点路由和输出头，无需语料校准。MAGI 的专家参数是三维张量，仓库使用等价的分行打包和对应设备的动态算子，不依赖 vLLM 运行时。默认不写 INT8 副本，可选 `MAGI2_W8A8_CACHE`。独立工具 `python opt/quant/w8a8_int8_dynamic_moe.py --plan` 可估算跨卡数复用缓存的空间。Ascend950 旧缓存与新权重尺度不同，首次使用时会生成新键。
- **INT4 G64** 按 [RedRoman 的量化方法](https://github.com/RedRoman/MAGI-2-INT4) 采集 36 层 Gate/Up 和 Down 的逐专家、逐通道峰值。默认使用三条提示词、448×256、12.5 fps、10 秒、去噪步号 0/5/10/15。用 `RR_CALIBRATION` 指定 72 个张量的统计文件。先平滑，再按 64 元素分组拟合带符号 INT4 的最小均方误差尺度。平滑乘数为权重峰值与激活峰值之比的平方根，限制在 [1/32, 32]，未观测的通道取 1。Ascend910B 使用 W4A16。main 在 A100 上设置 `MAGI2_RR_ACT_BITS=4` 启用原生有符号 INT4 W4A4。
- **NVFP4** 用 `MAGI2_NVFP4_CALIB` 指定统计文件。默认复用 G64 的采集器，Gate/Up 在每个 MoE Head 内共享 256 个专家的通道峰值，平滑指数 0.25，Down 不平滑。随后进行 H32 旋转、E2M1 量化和每 16 元素 E4M3 尺度编码。A100 无原生 NVFP4 矩阵乘指令，`MAGI2_NVFP4_BACKEND=auto` 使用保留 W4A4 舍入的参考实现，解量化后做 BF16 矩阵乘，性能与原生 INT4 不同。
- **MXFP4** 用 `MAGI2_MXFP4_CALIB` 指定统计文件。默认采集同样三条提示词的 4 秒样本，仅需要 36 个 Gate/Up 峰值张量。Head 共享指数 0.25 的平滑乘数，Down 不平滑，执行 H32 旋转、32 元素分组和 950 原生动态 MX 量化。NVFP4 与 MXFP4 参数布局不同，成品不能互换。

执行 `python -B -m unittest test_prepare_quant` 可离线检查来源选择、版本锁定与断点恢复。测试不会启动真实权重下载。
