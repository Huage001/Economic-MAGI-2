# RedRoman G64 校准与转换

两种方式任选其一。已持有新版完整目录时，设置 `MAGI2_RR_DIR` 指向含 `magi2_int4.json` 的目录，直接执行 `bash run.sh --quant int4 --check`。运行前按[权重清单](../../docs/WEIGHTS_zh.md)准备文本编码器和音视频 VAE。以下命令均在仓库根目录执行。

## 下载校准好的权重

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_RR_DIR=/data/MAGI-2/ckpt/int4-g64
source env.sh
python prepare_base.py --aux
# 内置默认地址，可省略
export MAGI2_INT4_URL=hf://Huage001/Economic-MAGI-2/INT4-G64
MAGI2_DOWNLOAD_WORKERS=16 bash convert_int4.sh --download
bash run.sh --quant int4 --check
```

默认来源为 [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64)。`MAGI2_INT4_URL` 未设或为空时均使用此目录。`bash convert_int4.sh --download` 和 `python tools/redroman/download.py` 都调用 `python prepare_quant.py --quant int4 --source download`，需要 `huggingface_hub`。可用 `MAGI2_INT4_REVISION` 指定版本。首次解析仓库时锁定提交，断点恢复沿用该提交。先读取清单，要求 `rank=0`、`smooth=true`、`smooth_alpha=0.5`、`mse_fit=true` 和 72 个专家投影。校验分片布局、数据类型与完整性后才将临时目录改名为目标目录。若下载中断，重跑相同命令。已有成品清单时直接复用，运行 `bash run.sh --quant int4 --check` 核对本地权重。首次下载请使用空目录或尚不存在的目标目录，预留约 265 GiB 和临时空间。预检只读取权重结构。下载时默认核对 `SHA256.json` 的覆盖范围、两份索引和音频统计。设置 `MAGI2_VERIFY_HASHES=1` 可在下载完成后全量校验，会额外读取约 265 GiB 的数据。原来的 `RR_VERIFY_HASHES=1` 仍可用于 G64。

## 使用自己的语料重新校准

先用 `python prepare_base.py --all` 准备完整原始 BF16。按 [RedRoman 的量化策略](https://github.com/RedRoman/MAGI-2-INT4)，`bash example.sh --quant int4 --source quantize` 在缺少成品时会自动采集、转换并继续推理。仅准备权重可用 `python prepare_quant.py --quant int4 --source quantize`。要更换语料或重新校准，请指定新目标目录和新的 `RR_CALIBRATION` 路径，并按下文分步运行。

量化器源自 [RedRoman/MAGI-2-INT4](https://github.com/RedRoman/MAGI-2-INT4/tree/88c2559b1a4320e51fa6c5e2f0655c798dbc14ca)。先从原版 BF16 权重加载 [W8A8 模型](../../docs/W8A8_zh.md)，运行若干文本生成请求，采集路由专家输入的绝对值最大值。随后从原始 BF16 分片转换专家权重。已有符合下面格式的统计文件时，可直接进行转换。

### 1. 采集激活统计

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_CKPT_ROOT="$MAGI2_ASSETS/ckpt"
export MAGI2_BF16_DIR="$MAGI2_CKPT_ROOT/base"
export MAGI2_DEVICES=0,1,2,3
export RR_CALIBRATION="$PWD/output/magi2_redroman_calib_amax.safetensors"
bash opt/quant/calibrate.sh --output "$RR_CALIBRATION" \
  --resolution 448x256 --fps 12.5 --seconds 10 --steps 0,5,10,15
```

可选 1、2、4、8 张空闲卡，单卡和双卡流式加载 Qwen，多卡按专家头切分统计。支持显式 `--source /path/to/base`，默认使用 `MAGI2_BF16_DIR` 或 `$MAGI2_CKPT_ROOT/base`。需要 BF16 原始分片、索引、Qwen 以及足够主机内存。`MAGI2_W8A8_CACHE` 默认关闭，设置为高速可写目录可复用相同并行度下的专家缓存，约需额外 435 GiB 磁盘。

未给 `--prompts` 时会使用[内置语料](../../opt/quant/collect_calib_amax.py)的雪地狐狸、雨夜街道及人物对话三组提示词，种子依次为 42、202、303。每条都走 16 步视频和音频联合去噪，采用全注意力并关闭 TeaCache，跳过 VAE 解码和超分。默认采样第 1、6、11、16 步。`--steps` 采用从 0 开始的步号，可输入 0 到 15 的不重复子集。采集会排除序列填充，检查每个采样步都覆盖全部层和本卡所有专家头。

自定义语料时，准备 UTF-8 JSON 数组，每个元素含非空字符串 `prompt` 和整数 `seed`，可选 `name`。可混合运镜、景物、人物、照明、动作、说话和环境声等具有代表性的需求。下面示例使用 896×512 采集，改变语料、分辨率或帧率时可使用独立的输出文件进行对照。

```bash
mkdir -p output
cat > output/calibration.json <<'JSON'
[
  {"name":"tracking","prompt":"A tracking shot of a cyclist crossing a wet bridge. Wheels hiss on the pavement.","seed":108},
  {"name":"portrait","prompt":"A close-up of a woman speaking in a sunlit workshop with quiet room tone.","seed":209},
  {"name":"landscape","prompt":"Clouds move above a pine forest. A creek flows in the foreground.","seed":310}
]
JSON
export RR_CALIBRATION="$PWD/output/calibration-512.safetensors"
bash opt/quant/calibrate.sh --prompts output/calibration.json --output "$RR_CALIBRATION" \
  --resolution 896x512 --fps 12.5 --seconds 10 --steps 0,5,10,15
```

各进程暂存的统计文件和合并结果需同时存在，建议保留至少 3 GiB 空间。脚本按全局专家顺序合并，打印专家覆盖率。若大量专家未被路由选中，可增加语料、采样步或种子，重新采集。每次采集生成一份统计结果，不自动合并上次结果。

### 2. 确认统计格式

最终文件约 1.41 GiB，包含 36 层各两个 FP32 张量，数值应有限且非负。层号 `L` 为 2 到 37，每个路由头有 256 个专家，依次排列 16 个头。

| 张量名 | 形状 | 统计位置 |
| --- | --- | --- |
| `block.layers.L.mlp.moe_mlp.W_gate_up` | `[4096,512]` | 路由完成后、首个投影量化前 |
| `block.layers.L.mlp.moe_mlp.W_down` | `[4096,2048]` | SwiGLU 后、第二个投影量化前 |

### 3. 转换与检查

```bash
export MAGI2_RR_DIR=/data/converted/magi2-int4-g64
RR_DEVICE=cpu RR_THREADS=24 bash convert_int4.sh --calibrated
bash run.sh --quant int4 --check
```

- `--calibrated` 默认读取 `$MAGI2_HOME/output/magi2_redroman_calib_amax.safetensors`，可用 `RR_CALIBRATION` 覆盖。默认输出 `$MAGI2_CKPT_ROOT/int4-g64`。请使用全新目录，不要与源目录嵌套。
- 默认使用 CPU，也可指定当前 PyTorch 支持的 `RR_DEVICE=cuda:0` 或 `RR_DEVICE=npu:0`。转换使用单进程，`RR_SUB_BATCH` 默认 16，显存紧张时可减小。每个分片含 256 个专家。中断后保持源文件、统计文件、输出目录及设备参数相同，重新运行以复用已写分片。
- 每个专家和输入通道分别计算 `inv = clamp(sqrt(weight_absmax / activation_absmax), 1/32, 32)`，取 BF16 后将原始权重按通道除以 `inv`。未观测到或零权重的通道使用 1。组长 64，带符号取值范围为 −8 到 7，采用四个初始尺度做最小二乘拟合，保留均方误差最小的 BF16 尺度。推理时两次投影各自在输入上乘回对应的 `inv`。自选语料和不同设备的舍入可产生与发布版不同的权重和画面。
- 不传参数且未设置 `RR_CALIBRATION` 时，`bash convert_int4.sh` 仍提供旧版无校准的直接转换，默认输出 `$MAGI2_CKPT_ROOT/int4`。旧版散列清单仅适用于旧分片。
- CPU 小张量回归可用 `python tools/redroman/test_calibrated.py`。完整推理前，仍需使用目标设备验证路由、分块和显存。
