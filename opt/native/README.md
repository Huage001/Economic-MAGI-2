# Ascend 950DT 原生组件

`libexec/` 提供 Linux AArch64、Ascend 950DT（`ascend950dt_9572`）和 CANN 9.2.1 的预编译文件。Rust 引擎负责 MAGI-2 MXFP4+H32 的 MoE。Python 负责采样、注意力、跨卡通信和超分流程。不同版本的 CANN、PyTorch 或 torch_npu 可能需要在目标机重编。

## 快速检查

从仓库根目录执行。若环境已配置，可直接运行最后一条命令。

```bash
export MAGI2_CANN=/usr/local/Ascend/cann-9.2.1
source env.sh
python3 opt/native/check_950.py --load
```

不传 `--load` 时只检查 17 个文件的 ELF 架构、内嵌算子的 950DT 标识和 Rust 产物的相对搜索路径，可在开发机执行。加上 `--load` 后检查 C++ 桥接、Rust 接口、每个 torch_npu 扩展的代表性算子注册，全程无需模型权重。此检查不执行推理。组合版和拆分版的算子有重名，脚本将它们分进程加载。

## 编译

需要 CANN 开发工具和 C++17 编译器。MXFP4 部分使用 Rust / Cargo 1.90 和仓库的 `Cargo.lock` 离线编译。Ascend C 部分需要 CMake 3.16 以上，以及已安装匹配的 PyTorch 和 torch_npu 的 Python 环境。运行前设置 `MAGI2_CANN`，否则脚本使用 `ASCEND_HOME_PATH` 或 `/usr/local/Ascend/cann-9.2.1`。

```bash
# 全部编译并安装到仓库的 libexec/
bash opt/native/build_950.sh

# 按需选择一个目标
bash opt/native/build_950.sh mxfp4
JOBS=4 PYTHON=python3 bash opt/native/build_950.sh ascendc
bash opt/native/build_950.sh magi2_mhc
bash opt/native/build_950.sh spark_inverse
```

- `mxfp4` 先从 `opt/native/mxfp4_c_api/` 编译 ACLNN 桥接，再从 `rust/magi2-mxfp4-engine/` 编译推理库和基准工具。两者用 `$ORIGIN` 找同目录的桥接库。CANN 运行库由环境提供。
- `ascendc` 重编 14 个 torch_npu 扩展，包含 mHC、SwiGLU、Spark-H3 及 Veda 相关算子。构建目录默认为 `build/ascend950dt_9572`，可用 `MAGI2_BUILD_DIR` 改写。脚本从 `PYTHON` 指定的解释器获取 torch / torch_npu 路径和 C++ ABI。
- `magi2_w8a8` 是部分融合算子的注册命名空间。此分支的 MAGI-2 专家权重使用 MXFP4+H32。组合库 `libmagi2_w8a8_ops_950dt.so` 和独立的 `libmagi2_mhc_mix_post_950dt.so`、`libmagi2_swiglu7_quant_950dt.so` 不能在同一进程重复加载。
- 重编后重新运行检查，并重启使用这些库的工作进程。

## 单卡 MoE 基准

该工具直接读取真实权重并分配 NPU 和主机内存，请使用空闲卡。参数顺序为含 `mxfp4_manifest.json` 的权重目录、逻辑设备编号、每层本地 MoE 头数、加载线程数。

```bash
libexec/magi2-mxfp4-bench "$MAGI2_MXFP4_DIR" 0 4 16
```

工具用合成激活和路由对 36 个 MoE 层计时，并检查专家从显存移出和恢复。输出仅反映单卡 MoE 耗时，未包含通信、注意力、VAE 或超分。推理服务启用 Rust 时，需要在导入 torch_npu 前设置 `TASK_QUEUE_ENABLE=0`，使原生 ACL 和 PyTorch 使用一致的提交顺序。可用 `MAGI2_MXFP4_DUAL_STREAM=0` 关闭桥接层的双流重叠。

## 来源

`spark_ops_src/` 与 `opt/native/vedafast_magi2/` 保留 950DT 服务所用的前向算子源码。相关实现参考 [Ascend-H3](https://github.com/Huage001/Ascend-H3)、Spark-H3 和 Miowtion / Veda。项目授权及第三方许可证见 [Ascend-H3](../../spark_ops_src/Ascend-H3-LICENSE)、[Spark-H3](../../spark_ops_src/Spark-H3-Apache-2.0.txt)、[Miowtion](../../spark_ops_src/Miowtion.txt) 和 [CANN Open Software License 2.0](../../spark_ops_src/CANN-Open-Software-2.0.txt)。CANN 衍生算子用于华为 AI 处理器和软件栈，具体条款见原文件声明和对应许可证。
