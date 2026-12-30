# MAGI-2 动态 W8A8

[English](W8A8.md) · **中文**

## 从原始 BF16 启动

按[权重清单](WEIGHTS_zh.md)准备 MAGI-2 的 `base/`、文本编码器及 VAE。W8A8 在加载时量化，不需要激活校准数据，也不需要另下 INT8 权重。以下命令在仓库根目录用 Bash 执行，先只测基础生成。

```bash
export MAGI2_CKPT_ROOT=/path/to/MAGI-2
source env.sh
export MAGI2_DEVICES=0,1,2,3
export MAGI2_QUANT=w8a8 MAGI2_RESIDENT_SR=0
bash run.sh --quant w8a8 --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42
```

需复用已加载的模型时，用相同环境启动 API。服务已运行时用 `restart` 切换权重或卡数。客户端的 `--quant` 仅核对服务加载的模式。

```bash
bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh status
curl -fsS http://127.0.0.1:8088/health
```

启动成功后，检查 `quant` 为 `w8a8`、`layers.quant_scheme` 为 `INT8`、`layers.real_layers` 为 40。日志中的首次加载耗时包含打包时间。

## 配方与执行路径

[vLLM Ascend 官方示例](https://github.com/vllm-project/vllm-ascend/blob/main/examples/quantization/llm-compressor/w8a8_int8_dynamic_moe.py)对 Qwen MoE 的线性层使用 `INT8`，跳过路由门和输出头。MAGI-2 的专家是三维参数，加载器将每个专家视作一组独立线性层，按 [compressed-tensors 的 INT8 配方](https://github.com/vllm-project/compressed-tensors/blob/main/src/compressed_tensors/quantization/quant_scheme.py#L377-L393)直接处理原始张量。

- **权重**按输出通道静态对称量化。每个通道使用 `max(abs(w)) / 127.5` 作为尺度，按原始 BF16 精度保存有效位，零行使用该精度的 epsilon。四舍六入五成双，整数范围为 `[-128, 127]`。计算依据见[尺度实现](https://github.com/vllm-project/compressed-tensors/blob/main/src/compressed_tensors/quantization/utils/helpers.py#L80-L130)。
- **激活**逐 token 动态对称量化。路由后进入 gate/up 和经过 SwiGLU7 后进入 down 时分别量化。昇腾沿用原生动态量化和分组矩阵乘，融合分发路径可直接消费已量化的行。后端取整细节可能不同。
- **范围**包括 `W_gate_up`、`W_down` 和 BF16 的 `GroupedLinear` 投影。路由器、FP32 门控和输出头保留浮点。设置 `MAGI2_W8A8_DENSE=0` 可单独关闭稠密投影的 INT8 打包。INT4 模式的混合精度路径独立。
- **存储**使用本引擎的分组矩阵乘布局，不依赖 vLLM 或 llm-compressor。产物只缓存路由专家，无法作为 Hugging Face 的完整 compressed-tensors 模型直接加载。稠密层每次启动时仍从原始权重打包。

## 卡数与内存

`MAGI2_DEVICES` 指定参与的卡。每层 16 个 MoE 头按卡均分，每头包含 256 个专家。下表是 `MAGI2_HBM_RESERVE_GIB=auto` 给激活和工作区预留的预算。实际驻留数量由加载后的空闲显存决定，预留值无法保证任意分辨率和时长都放得下。

| 卡数 | MAGI2_DEVICES 示例 | 每卡每层 MoE 头数 | 每进程主机专家 GiB | 文本编码 | 每卡预留 GiB |
| --- | --- | --- | --- | --- | --- |
| 8 | `0,1,2,3,4,5,6,7` | 2 | 54.32 | pp_w8a8 | 15.5 |
| 4 | `0,1,2,3` | 4 | 108.63 | pp_w8a8 | 18 |
| 2 | `0,1` | 8 | 217.27 | stream | 24 |
| 1 | `0` | 16 | 434.53 | stream | 40 |

每卡另有约 17.94 GiB 的 DiT 常驻参数，不含专家、文本模型、VAE 和运行时开销。1 或 2 卡时，文本模型留在主机，投影逐层送入设备。1 或 2 卡启用 TeaCache 时，单个缓存张量达到 1 GiB 后自动转存主机。专家池默认交错驻留，超出容量的专家从主机按头预取。可用 `MAGI2_EXPERT_RESIDENT_GIB` 限制专家驻留容量，用 `MAGI2_PIN_EXPERTS=staging` 限制锁页缓冲区数量。使用 staging 时默认分配两组预取槽位。

单卡长序列的本地行数超过 65536、输入已按模态排序且启用主机端 TeaCache 时，模型先在主机保存必要的输入快照，再直接复用设备上的嵌入缓冲区。以 720p、10 秒、12.5 fps 的 115657 行为例，可少保留一份约 5.29 GiB 的 BF16 张量。块稀疏阶段还会逐层等待计算完成，限制临时工作区同时在用的数量。交错的参考模态仍走重排路径。

## 可选的跨卡数磁盘缓存

默认不写盘，所有进程合计仅路由专家数据约占 434.53 GiB 主机内存，另需给文本编码器、预取和运行时留空间。命令行启动器在无磁盘缓存时检查至少 620 GB 可用主机内存。有磁盘缓存时通过内存映射访问，主机内存不足以保留热数据会增加读盘开销。

同一卡数重复启动可直接设置 `MAGI2_W8A8_CACHE`，首次加载将按当前分片写盘。要频繁切换 8、4、2、1 卡，建议**先生成一次完整缓存**，避免为不同卡数各生成一套。下面的命令依次估算容量、生成、检查，然后在启动时复用。选择本地高速磁盘，另留临时文件和文件系统空间。

```bash
export MAGI2_W8A8_CACHE=/path/to/local-disk/magi2-w8a8
python opt/quant/w8a8_int8_dynamic_moe.py --plan
python opt/quant/w8a8_int8_dynamic_moe.py --device cpu --cpu-threads 24
python opt/quant/w8a8_int8_dynamic_moe.py --check
MAGI2_QUANT=w8a8 MAGI2_DEVICES=0,1 MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
```

- CPU 预打包默认最多使用 24 个线程，可通过 `--cpu-threads` 调整。该选项仅对离线 CPU 转换生效。
- 脚本默认读取 `$MAGI2_CKPT_ROOT/base`。可用 `--base` 和 `--cache` 单独指定路径。CPU 打包只需要 PyTorch 和 safetensors，也可在空闲设备上使用 `--device npu:0`。
- 完整缓存有 36 层、72 组张量，每组按 `[专家, 输入, 输出]` 写入 INT8 权重，按 `[专家, 输出]` 写入 FP32 尺度。各进程通过内存映射读取本地头对应的切片。中断后重跑同一命令可复用已完成文件。已有文件损坏时请先检查报错路径。
- `--check` 校验原始权重和完整缓存的文件头、形状、类型及缓存键，不逐字节校验数据。单独按某一多卡布局生成的分片缓存无法通过完整缓存检查。
- 缓存键绑定原始分片的路径、文件信息和量化版本。移动、替换权重或升级配方后可能需要重新打包。保留原始 BF16 目录，设置 `MAGI2_W8A8_CACHE=` 可回到纯内存模式。

## CPU 回归检查

```bash
(cd opt && python -m unittest quant.test_w8a8_int8_dynamic_moe inference.model.test_teacache)
```

测试使用微型检查点跑实际加载器和 MoE 前向，拼接各分片并逐元素比较 1、2、4、8 卡布局，同时检查缓存恢复、内存预算、预取事件顺序和 TeaCache 复用缓冲区前后的结果。在 CPU 上使用 `compressed-tensors 0.21.0` 的 `INT8` 预设核对过 4096×512、512×2048、256×6144、64×8192 四组随机 BF16 权重，包含全零行。静态 INT8 权重和量化尺度均逐元素一致。设备端生成、超分和解码记录见 [910B3 实测](910B_zh.md)，其中没有对动态算子做逐元素精度验收或主观画质打分。
