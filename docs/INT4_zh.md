# 校准版 RedRoman G64 W4A16

[English](INT4.md) · **中文**

`--quant int4` 选择 RedRoman 专家权重。每 64 个值共享一个缩放系数，专家激活使用 FP16，支持的稠密投影默认使用动态 W8A8。校准版为 `rank=0`、`smooth=true`、`smooth_alpha=0.5`、`mse_fit=true`。新旧两套权重的生成结果可能不同。

## 权重来源

先按[环境与权重](WEIGHTS_zh.md)准备 Qwen 和音视频辅助模型，然后在仓库根目录执行。三种方式任选其一。

- 已有校准权重时，直接指定本地目录 `MAGI2_RR_DIR`。
- 默认从 [INT4-G64](https://huggingface.co/Huage001/Economic-MAGI-2/tree/main/INT4-G64) 下载校准版 G64，可另设 `MAGI2_INT4_REVISION`。预留约 265 GiB 和临时空间，执行 `bash convert_int4.sh --download`。下载中断后重复相同命令。
- 自行校准时，执行 `python prepare_base.py --all` 准备完整官方 BF16 分片。先执行 `bash opt/quant/calibrate.sh --seconds 10`，再运行 `bash convert_int4.sh --calibrated`。脚本源自 [RedRoman/MAGI-2-INT4](https://github.com/RedRoman/MAGI-2-INT4)。语料、自定义设备、统计格式、MSE 拟合和断点恢复详见[校准说明](../tools/redroman/CALIBRATION.md)。

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_RR_DIR=/data/MAGI-2/ckpt/int4-g64
export MAGI2_QUANT=int4
export MAGI2_DEVICES=0,1
source env.sh
python prepare_base.py --aux
python prepare_quant.py --quant int4 --source download --url hf://Huage001/Economic-MAGI-2/INT4-G64
bash run.sh --quant int4 --check
```

`MAGI2_RR_DIR` 指向含 `magi2_int4.json` 和 `model.safetensors.index.json` 的目录。未指定时，先查找 `$MAGI2_CKPT_ROOT/int4-g64`，然后检查与 `MAGI2_ASSETS` 同级的新版目录，最后兼容旧的 `int4` 和 `MAGI-2-INT4-RedRoman/base`。多版本共存时建议显式指定路径，核对 `magi2_int4.json` 的 `smooth` 字段。预检会检查完整分片布局、辅助文件和卡数配置，运行 `python -m ascend_rr.check --root "$MAGI2_RR_DIR" --hashes` 可额外比对上游提供的哈希清单。

## 设备与加载策略

| 卡数 | MAGI2_DEVICES 示例 | 每卡每层 MoE 头数 | 校准版自动引擎 | 文本编码 |
| ---: | --- | ---: | --- | --- |
| 8 | `0,1,2,3,4,5,6,7` | 2 | `w4a16` | pp_w8a8 |
| 4 | `0,1,2,3` | 4 | `w4a16_nz` | pp_w8a8 |
| 2 | `0,1` | 8 | `w4a16_nz` | stream |
| 1 | `0` | 16 | `w4a16_nz` | stream |

- 八卡默认用打包的 INT4 权重直接计算。1、2、4 卡在 Qwen 卸载后按剩余显存创建专家池，保留一部分压缩权重在主机锁页内存，异步传输并用 Ascend C 解包到双缓冲的 FP16 FRACTAL_NZ 槽。首次请求包含这部分初始化耗时。进程组内 36 层共 576 个头，少卡模式需要数百 GiB 可用主机内存。
- 两次投影均按真实路由使用对应的逆缩放。逆缩放向量按层和专家头常驻显存，避免与临时槽位错配。Gate/Up 前保留 BF16 输入，Down 前保留 FP16 输入，乘法用 FP32，最后转成 FP16。
- `smooth=true` 时默认 `MAGI2_RR_INV=ascendc`。首次启动自动编译，共用一个代码目录时加文件锁。可按[算子说明](../opt/g64_invop/README.md)手动编译和校验。八卡 `w4a16` 可用 `MAGI2_RR_INV=torch` 做对照。旧 `rust_w4a16_nz` 没有逐专家输入缩放，只用于未校准且无旋转的旧权重。
- 自动分块的校准版默认上限为 32768 token，单卡和双卡为 16384。超过 65536 token 时用 `MAGI2_RR_CHUNK_MAX_720P=12288`。实际块长按块数均分。每个 token 还要分发给 8 个专家，增大上限会提高临时显存需求。长序列在局部投影、重排和注意力处也会分块。
- `MAGI2_RR_RESERVE_GIB` 用于给流式专家池之外的激活等预留显存。1、2、4 卡默认分别为 40、30、20 GiB。实际可行性还取决于可用 HBM、输入尺寸、时长和其他进程。

## 生成与超分

`bash example.sh` 或无参数 `bash run.sh` 默认使用 G64 W4A16 生成 512p、10 秒、12.5 fps 原片，再做 LTX 两步超分。`bash example.sh --source quantize` 可在权重缺失时先校准并转换。下列带参数的 `run.sh` 只生成原片，沿用上文的设备与路径。

```bash
bash run.sh --quant int4 --prompt "A fox in autumn woods." \
  --resolution 512p --fps 12.5 --seconds 10 --seed 42
```

常驻 API 可复用加载的权重并导出后处理输入。

```bash
export MAGI2_RESIDENT_SR=0
bash opt/serve_magi2.sh start
# 等待服务就绪
curl -fsS http://127.0.0.1:8088/health
python generate.py --quant int4 --prompt "A fox in autumn woods." \
  --resolution 512p --seconds 10 --fps 12.5 --sparse --teacache --export-latent
```

1、2、4、8 卡均可按[分阶段流程](../sr/COLD.md)在空闲设备上对同一份 `sample_000.wan.safetensors` 顺序运行 Wan 与 LTX。若复用原卡，确认服务没有进行中的请求后执行 `bash opt/serve_magi2.sh stop`。八卡也可启动 `MAGI2_RESIDENT_SR=1`，按[客户端说明](USAGE_zh.md)选择后端。切换权重、卡数或常驻方式需重启服务。客户端的 `--quant` 用于避免误用已加载的其他模型。
