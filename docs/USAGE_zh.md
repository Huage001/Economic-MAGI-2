# 生成、提前交接与超分

[English](USAGE.md) · **中文**

## 一次运行完整链路

在仓库根目录按[权重说明](WEIGHTS_zh.md)设置路径。`bash example.sh` 和不带任何参数的 `bash run.sh` 执行同一个示例。未指定设备时默认使用 8 张卡，910B 使用 RedRoman G64 W4A16。

默认生成 896×512、12.5 fps、10 秒的原片，再经 LTX 空间和时间各 ×2，输出 1792×1024、25 fps、249 帧的视频。LTX 默认细化两步，视频 sigma 为 `0.725 → 0.421875 → 0`。音频保持干净并参与联合前向，封装时使用原始音轨。

```bash
source env.sh
# 离线预览，不加载权重
bash example.sh --dry-run
# 首次运行先准备文本编码器和 VAE
python prepare_base.py --aux
# 运行默认任务，结束后释放本次启动的服务
bash example.sh
# 也可另选设备与超分后端
bash example.sh --devices 0,1 --sr-backend wan21 --sr-scale 2
```

示例默认在八卡上使用常驻 LTX，1、2、4 卡先释放 MAGI，再独立运行 LTX。Wan 默认分阶段执行。设置 `MAGI2_RESIDENT_SR=0` 可强制分阶段处理。量化权重优先复用本地目录。缺少默认四位模型时，启动器从 `hf://Huage001/Economic-MAGI-2/INT4-G64` 下载本分支所需的文件。已有全部权重可用 `MAGI2_SR_SOURCE=local bash example.sh --source local` 离线运行。

直接运行 BF16、使用动态 INT8 或在本地量化四位模型时，先运行 `python prepare_base.py --all` 准备原始 BF16 和辅助模型。动态 INT8 使用 `--quant w8a8`，四位转换使用 `--source quantize`。详见[量化配方](QUANT_RECIPES_zh.md)和[超分资源](SR_ASSETS_zh.md)。

`bash run.sh` 带参数时沿用原片入口，例如 `bash run.sh --quant w8a8 --prompt "A fox in snow." --resolution 512p --fps 12.5 --seconds 10`。已有常驻服务时，使用 `generate.py` 提交请求。该客户端默认只生成原片，可加 `--sr` 开启 LTX，或加 `--export-latent` 仅额外导出 Wan latent，供[独立后处理](../sr/COLD.md)使用。

### 使用原始 BF16 权重

准备好完整权重后，在空闲设备上任选一条命令。`--quant bf16` 指定 MAGI 的推理精度。LTX 超分的 DiT 仍为 INT8。

```bash
# 运行完整示例，默认包含 LTX 超分
bash example.sh --quant bf16

# 只生成 MAGI 原片
bash run.sh --quant bf16 --prompt "A fox in snow." --resolution 512p --fps 12.5 --seconds 10
```

BF16 模式下，专家权重默认保存在主机内存中，按头流式传入设备。主机内存和传输带宽需求很高。如果显存不足以同时常驻 MAGI 与超分模型，可用 `MAGI2_RESIDENT_SR=0 bash example.sh --quant bf16` 分阶段运行。

## 使用常驻服务

用 `MAGI2_QUANT=bf16 bash opt/serve_magi2.sh start` 启动 BF16 服务。若已有其他精度的服务在运行，改用 `MAGI2_QUANT=bf16 bash opt/serve_magi2.sh restart`。等 `/health` 报告 `quant` 为 `bf16` 后，再运行 `python generate.py --quant bf16 --prompt "A fox in snow."`。客户端只核对服务精度，精度不符时不会提交生成请求。

八卡常驻服务已启动时，可从仓库根目录直接调用本机 8088 服务。1、2、4、8 卡均可使用 `--export-latent` 后按[分阶段说明](../sr/COLD.md)运行超分。通过 `--dry-run` 先核对尺寸和帧数，跳过模型调用。

```bash
python3 generate.py --prompt "A fox in autumn woods, gentle wind and leaves." \
  --resolution 512p --fps 12.5 --seconds 10 --seed 42 \
  --sparse --teacache --sr
```

返回 JSON 的 `output_path` 指向最终视频，`wall_s` 包括两个阶段及中间切换。使用超分时，`generation.output_path` 是原片，`post` 是超分计时和载入记录。服务任务的默认落盘目录为 `output/api_videos`。

| 选项 | 功能 |
| --- | --- |
| `--quant int4` / `--quant w8a8` / `--quant bf16` | 核对常驻模型，省略时使用 `MAGI2_QUANT` 或跟随服务。[INT4](INT4_zh.md)、[W8A8](W8A8_zh.md) 和 BF16 均可选择 1/2/4/8 卡。切换精度需重启。 |
| `--resolution` | 256p 为 448×256，默认 512p 或别名 540p 为 896×512，720p 为 1280×720。也可直接传宽×高，例如 `656x368` 或 `368x656`。宽高均为 16 的倍数，使用超分时每边至少 128。 |
| `--fps 12.5` | 默认。LTX 同时做时间和空间 ×2。10 秒输入 125 帧，在帧间插帧后输出 249 帧，25 fps，视频轨 9.96 秒、音频 10 秒。 |
| `--fps 25` | 开启超分时仅放大空间，维持 25 fps。10 秒输出 250 帧，其中最后一帧沿用原片的尾帧规则。 |
| `--sparse` / `--no-sparse` | 只控制 MAGI。打开时前 4 步 Spark，从第 5 步起用 Block-Sparse，提前交接时只执行到约定步。关闭时全注意力。省略时沿用按 token 数自动选择的策略。 |
| `--teacache` / `--no-teacache` | 控制 MAGI 去噪跳步。客户端默认开，阈值 0.25，最多连续复用 1 步。实际跳步见 `generation.timings.skipped_steps`。 |
| `--export-latent` | 只导出原片和 Wan latent。可配合 `--sr-start`，与 `--sr`、`--no-sr`、`--sr-backend` 互斥。 |
| `--sr` / `--no-sr` | 默认关。开启时自动导出 Wan latent、执行映射和超分、封装音视频。关闭时只保存原片，保持输入帧率。 |
| `--sr-backend ltx` / `--sr-backend wan21` | 选择后自动启用超分。单独写 `--sr` 保持 LTX 默认行为。Wan 2.1 只做空间放大，保持源帧数、帧率及音轨。 |
| `--sr-scale 2` / `--sr-scale 4` | 默认两倍。四倍仅用于 Wan 2.1，第一遍的高分辨率 latent 直接作为第二遍输入，只做一次最终 RGB 解码。 |
| `--ltx-noise 0.6` | LTX 视频加噪强度，范围 0 到 1，默认两步时为 0.725。数值越大，加入的噪声比例越高。 |
| `--ltx-steps 2` | LTX 去噪步数，默认 2。常驻接口接受 0 到 2048 的整数。 |
| `--sr-start 75%` | 默认 100%。也可写 `0.75` 或 `75`。取值 > 0，裸数 1 表示跑满，1% 需带百分号。小于 100% 要开启超分或选择导出 latent，执行步数按比例向上取整。 |
| `--seconds` / `--seed` | 默认 10 秒、42。接口接受 0.5 到 20 秒。帧数受 VAE 时间步长约束，可用预览命令确认。 |

```bash
# 自定义尺寸，25 fps，基础阶段全注意力和关闭跳步，空间放大两倍
python3 generate.py --prompt "A kingfisher crossing a quiet lake." \
  --resolution 656x368 --fps 25 --seconds 10 --no-sparse --no-teacache --sr

# 仅生成原片
python3 generate.py --prompt "Clouds above a meadow." \
  --resolution 256p --fps 12.5 --seconds 10 --no-sparse --teacache --no-sr
```

## 选择超分模型和参数

下面的命令共用同一个基础配置，每次独立生成。加上 `--dry-run` 可离线查看输出尺寸、帧数和 LTX 的 `ltx_sigmas`。两类参数可以和 `--sr-start 75%` 搭配使用。`--sr-start` 只控制 MAGI 的交接步，`--ltx-steps` 只控制交接后的 LTX 去噪。

```bash
base=(--prompt "A fox in autumn woods." --resolution 256p --seconds 10 --fps 12.5)
python3 generate.py "${base[@]}" --sr-backend wan21 --sr-scale 2
python3 generate.py "${base[@]}" --sr-backend wan21 --sr-scale 4
python3 generate.py "${base[@]}" --sr-backend ltx --ltx-noise 0.6 --ltx-steps 2
python3 generate.py "${base[@]}" --sr --ltx-steps 0
```

LTX 视频初始值为 `(1 - sigma) * 上采样结果 + sigma * 高斯噪声`。未指定 `--ltx-noise` 时，初始强度等于所选时间表的第一个 sigma。

| `--ltx-steps` | 视频 sigma 时间表 |
| --- | --- |
| 1 | `0.421875 → 0` |
| 2（默认） | `0.725 → 0.421875 → 0` |
| 3（原版） | `0.909375 → 0.725 → 0.421875 → 0` |
| 4 至 2048 | 按原版三步曲线在步序上做线性插值 |

显式指定 `--ltx-noise` 会按比例缩放所选时间表。强度为 1 时初始视频完全由噪声替代。12.5 fps 输入需要时间 ×2 放大器。LTX 2.5 和 2.3 的时间 ×2 权重 SHA-256 相同，可复用任一文件，路径见[超分资源](SR_ASSETS_zh.md)。

单独写 `--ltx-noise 0` 或 `--ltx-steps 0` 都会保留时空上采样、解码和原声封装，跳过加噪和 DiT。此时没有音频前向。零值不能和显式正值搭配。其余设置下，音频保持干净并参与每次联合前向。实际值可在 `post` 和任务目录的 `result.json` 中查看。参数按请求生效，无需重启。Wan 使用原帧率，不接受 LTX 的加噪或步数参数。

## 提前预测干净样本

`--sr-start 75%` 走原来 16 步中的前 12 步。第 12 步使用原时间表上的输入状态和当步模型新算的 velocity。两种模态按各自偏移后的噪声时间计算 `x0 = x_t - t * v`，保留图生视频的首帧约束。TeaCache 仍可复用中间步，交接步强制计算。导出的原片、音频与超分输入均来自同一次预测。`generation.timings` 会记录 `base_steps`、`scheduled_steps`、`x0_predicted`、`last_video_t` 和 `last_audio_t`。100% 保留原始更新。提前交接有可能损失细节、影响运动或音质。减少的步数不直接等于端到端加速比例。

```bash
python3 generate.py --prompt "A fox in autumn woods, gentle wind and leaves." \
  --resolution 256p --fps 12.5 --seconds 10 --seed 42 \
  --teacache --sr-backend wan21 --sr-scale 2 --sr-start 75%
```

上例输出 896×512、125 帧、12.5 fps。切换成 `--sr-scale 4` 则输出 1792×1024。同样的基础设置配 `--sr-backend ltx --sr-start 75%` 会输出 896×512、249 帧、25 fps。

任意尺寸都受实际 HBM、时长和模型能力限制。`--dry-run` 只验证形状和时序。超出原始档位、大时长或高帧率的组合可能显存不足。LTX 会向右和向下补齐到 32 像素网格。Wan 2.1 对称扩边，以便对齐分块。两条路径都裁回指定倍率的输出尺寸。

## HTTP 接口与服务

`GET /health` 返回 `chain_version=1`、可用的 `sr_backends`、提前交接能力 `sr_start`、LTX 默认参数与范围 `ltx_controls`、队列、显存和常驻模型状态。原始 HTTP 接口保持分阶段行为，`enable_sr` 控制中间文件导出。直接用 HTTP 时，在任务完成后以返回的 `job_dir` 运行第二步。需要自动执行两步时，使用上面的客户端。

```bash
curl -fsS http://127.0.0.1:8088/health
curl -fsS http://127.0.0.1:8088/v1/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A fox in autumn woods.","resolution":"464x272","fps":25,"seconds":10,"seed":42,"sparse_attention":true,"teacache":false,"enable_sr":true,"sr_start":0.75}'
# 将 job_dir 设为上一步响应中的任务目录
bash sr/run_sr.sh post --job "$job_dir" --workers 8
# 如要自定义 LTX，将上一行替换为下面这条。同一任务目录只写一份 LTX 成片。
# bash sr/run_sr.sh post --job "$job_dir" --workers 8 --backend ltx --ltx-noise 0.6 --ltx-steps 2
# 可单独选择下方任一路径，也能在同一份导出上分别运行
bash sr/run_sr.sh post --job "$job_dir" --workers 8 --backend wan21 --scale 2
bash sr/run_sr.sh post --job "$job_dir" --workers 8 --backend wan21 --scale 4
```

LTX 输出 `sample_000.x2.mp4`，Wan 2.1 输出 `sample_000.wan21.x2.mp4` 或 `sample_000.wan21.x4.mp4`，分别保存计时。相同目录和相同模式不覆盖已有结果。`sr_start` 在生成时生效，已有导出的去噪步数无法在 post 时更改。

## Wan FlashVSR 自注意力

[自注意力适配器](../sr/vendor/flash/wan_sr/attention.py) 采用 `wan_flashvsr_after_mapper_bsa_20261229` 的 2 × 8 × 8 窗口掩码。服务默认使用昇腾原生 `veda_spark128_ext.forward`，保留 FlashVSR 的逐头动态 Top-K、局部窗口和流式 KV 缓存。全空查询行在计算后清零。MAGI 的 `--sparse`、`--no-sparse` 和 LTX 的 20% 保留率均不影响 Wan。固定文本交叉注意力和音轨处理沿用原流程。

在**启动服务时**设置 `FLASHVSR_ATTN`。切换已运行的服务需重启，只给 `generate.py` 或 `post` 设置环境变量不会改变常驻进程。沿用已有的量化、设备与资产目录配置。

```bash
FLASHVSR_ATTN=bsa bash opt/serve_magi2.sh start
# 等待 /health 就绪后提交请求，--sr-scale 也可设为 4
python generate.py --prompt "A fox in autumn woods." --resolution 256p \
  --seconds 10 --fps 12.5 --sr-backend wan21 --sr-scale 2
```

| 模式 | 行为 |
| --- | --- |
| `bsa`（服务默认） | 直接执行块稀疏算子，预检不通过时报错。910B3 上使用 BF16、BNSD 布局、头维 128，单次最多 4096 个 KV 块。 |
| `dense` | 使用原有的分块 `npu_fusion_attention` 展开相同的掩码做对照，`MASK_Q_BLOCKS` 控制一次处理的查询块数，默认 12。 |
| `auto` | 优先 BSA，设备、形状或库加载预检不通过时可回退。算子执行失败或显存不足时直接报错。 |

查看任务目录的 `result.wan21.x2.json` 或 `result.wan21.x4.json`。`stages[].attention_calls` 按阶段汇总所有卡成功调用 `bsa` 和 `dense` 的次数。×4 先生成 ×2 latent，再放大一次并解码，两个阶段独立计数。对照时请固定输入、种子和分块网格，并用不同输出目录。

使用仓库现有的 [libveda_spark128.so](../libexec/libveda_spark128.so) 和[原五份权重](WEIGHTS_zh.md#6-可选的-wan-21--flashvsr)。同一进程中 MAGI、Wan 和 LTX 复用已注册的算子。首次加载由 Wan 发起时，可用 `FLASHVSR_BSA_LIB` 指向 ABI 匹配的构建。超出 KV 块数上限时，可调低 `WAN21_TILE_AREA`（默认 3072）。更改分块网格可能改变输出纹理。

在一张空闲 NPU 上运行 `ASCEND_RT_VISIBLE_DEVICES=0 python -B sr/test_flash_bsa.py` 可比较 BSA、原算子与抽样 FP32 参考值，覆盖等长序列、KV 缓存、掩码空行和自定义缩放。检查日志中四项 `TestBSA` 均执行通过，未安装 torch_npu 或没有可用 NPU 时会跳过这组测试。

**历史单卡对照**

在 910B3 上使用已映射的 432 × 240 样例，25 帧、12.5 fps、seed 0。两次放大分别用 32 × 56 和 64 × 112 的单块网格，`WAN21_TILE_AREA=8192`。每档先用 BSA 预热，再分别跑 dense 和 BSA 各一次。计时取仓库 `run_flash` 的各阶段 `elapsed_s` 之和，包含分块读写和中间 latent 拼接，排除 MAGI、Mapper、模型激活与最终音视频封装。端到端耗时和多卡收益会随负载变化。

| 空间倍率 | dense | bsa | 阶段加速 | 编码前 RGB 平均绝对差（0–255） |
| --- | ---: | ---: | ---: | ---: |
| ×2 | 1.753 秒 | 1.053 秒 | 1.66× | 0.96 |
| 级联 ×4 | 18.163 秒 | 5.456 秒 | 3.33× | 2.31 |

BF16 舍入会影响后续动态选块，级联时差异可能累积。上表的 RGB 差值衡量两条路径的接近程度。

## 运行资源与计时

- 八卡 MAGI 使用 SP8 和 MoE 分片。默认示例使用 G64 W4A16，也可选原始 BF16 或动态 INT8。八卡常驻 LTX 采用 W8A8 TP8、20% 块稀疏注意力和两步联合细化。音频不加噪，参与联合前向且不更新，最终使用原始 PCM 编码 AAC。
- Wan 2.1 后端改编自 `magi_rr_flash_grid_20261229/code/grid.py`。复用常驻 UniLatent 的源编码路径，将 48 通道 Wan 2.2 映射到 16 通道 Wan 2.1。FlashVSR 使用固定 `posi_prompt.pth`、全局种子 0 的噪声裁片和重叠窗融合。原声直接封装，不进入 FlashVSR。首次使用时各卡载入模型，随后 DiT 参数在任务间保存在主机内存，LTX 保持常驻。八个进程按空间块分工，小图的分块数可能少于八。分块与映射窗口随形状调整，结果可能与原始脚本的固定网格有差别。
- Wan 2.1 可单独在 1、2、4、8 张空闲卡上运行，也可使用八卡常驻服务。大尺寸、长视频和四倍放大会增加临时磁盘占用。
- W8A8 常驻模式在启动阶段准备专家恢复所需的锁页内存，额外占用主机内存，按卡的常驻专家头数决定。可在启动前设置 `MAGI2_PREPIN_RESTORE=0` 回退。专家恢复与封装并行，`post.restore_max_s` 已包含在 `post.wall_s` 中。`post.after_mux_s` 包括等待与跨卡收尾。`generation.timings.moe_transfer_wait` 仅统计主卡计算流等待专家传输的事件。

INT4 使用[完整专家头卸载与恢复](INT4_zh.md)。W8A8 的大请求会检查所有卡的最小可用显存。以 1280×720、10 秒、12.5 fps 为例，生成前目标为 15.5 GiB，超过此序列长度时再按视频 token 数增加。余量不足时，部分专家切到已有的流式预取队列，保留已准备的主机缓冲区。若仍达不到目标，请求会提前返回错误。此保护不能保证所有组合都能运行。
