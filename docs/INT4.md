# RedRoman INT4 八卡推理

选择 `--quant int4` 后，MAGI 的路由专家使用 W4A16，权重按有符号 4 bit 存储，每 64 个值共享一个缩放系数，激活默认 FP16。支持的其余大矩阵默认做动态 W8A8。Qwen、音视频编解码器和超分继续使用各自原有的精度。默认启动仍为 W8A8。

这套权重的格式为 `magi2-int4.s4-g64-v1`，`rank=0`，在本次样本中没有平滑和输入旋转。原有 [W4A8 ConvRot](WEIGHTS.md#3-可选的-magi-w4a8-convrot) 有独立的权重格式和加载器，两者不能混用。

## 有现成权重时

量化脚本参见 [RedRoman/MAGI-2-INT4](https://github.com/RedRoman/MAGI-2-INT4)。也可直接下载 [Huage001/MAGI-2-INT4-RedRoman-W4A8](https://huggingface.co/Huage001/MAGI-2-INT4-RedRoman-W4A8) 的完整权重。先按本分支 [README](../README.md) 安装依赖。在仓库根目录的 Bash 中执行，按实际位置替换路径。

```bash
export MAGI2_ASSETS=/data/MAGI-2
export MAGI2_RR_DIR=/data/MAGI-2-INT4-RedRoman/base
# 已有权重时跳过下一行。若上次下载被中断，重新执行同一命令。
HF_HUB_OFFLINE=0 hf download Huage001/MAGI-2-INT4-RedRoman-W4A8 --local-dir "$MAGI2_RR_DIR"
export MAGI2_DEVICES=0,1,2,3,4,5,6,7
source env.sh
bash run.sh --quant int4 --plan
bash run.sh --quant int4 --check
```

`MAGI2_RR_DIR` 直接指向含 `magi2_int4.json` 的目录。省略时先找 `$MAGI2_CKPT_ROOT/int4`，该目录不存在时再找与 `$MAGI2_ASSETS` 同级的 `MAGI-2-INT4-RedRoman/base`。默认的 `MAGI2_CKPT_ROOT` 是 `$MAGI2_ASSETS/ckpt`。

```text
$MAGI2_RR_DIR/
  magi2_int4.json
  model.safetensors.index.json
  audio_latent_stats.safetensors
  dense-*.safetensors
  experts-*.safetensors
$MAGI2_CKPT_ROOT/
  text_encoder/
  ear_vae/
  turbo_vae/
  vae/Wan2.2_VAE.pth
```

后四个目录沿用[权重说明第 2 节](WEIGHTS.md)。INT4 直接加载已转换的 DiT，无需安装原始 41 个 DiT 分片或生成 W8A8 专家缓存。`fetch.py --check` 对应原始清单。超分还需准备[第 4 至 6 节](WEIGHTS.md)对应文件。

`--plan` 不加载模型文件。`--check` 核对分片、张量元数据、八卡布局和默认 Qwen、EAR、Turbo VAE 文件大小，不会遍历全部权重字节。若要核对**本次验收的同一份权重**，可在 Linux 上执行以下可选步骤，完整读取约 264.3 GiB。重新转换后，序列化元数据或分片方式的变化也会导致哈希不同。

```bash
manifest="$PWD/tools/redroman/weights.sha256"
(cd "$MAGI2_RR_DIR" && sha256sum --quiet -c "$manifest")
```

## 独立生成

```bash
bash run.sh --quant int4 \
  --prompt "A red fox walks through fresh snow among pine trees." \
  --resolution 540p --fps 12.5 --seconds 10 --seed 42
```

将 `--quant int4` 放在首位，也可以导出 `MAGI2_QUANT=int4`。预设 `256p`、`540p`（同 `512p`）、`720p` 分别对应 448×256、896×512、1280×720。结果默认写入 `output/hybrid/`。用 `MAGI2_SAMPLE_DIR` 设置独立输出目录。单次任务退出会释放设备。

默认 16 步，TeaCache 阈值 0.25，最多连续复用 1 步。自动注意力在视频 token 数小于 14337 时走全注意力，达到阈值时前 4 步 Spark-H3、后 12 步 Block-Sparse。若要全注意力配 TeaCache，在上面的命令前加 `MAGI2_ATTN=full`。在服务模式也可以按请求切换。

## 常驻服务和超分

独立任务结束后再启动服务。只有基础权重时，先用下列方式验证。等待 `/health` 成功并确认 `quant` 为 `int4`。

```bash
export MAGI2_QUANT=int4
export MAGI2_API_PORT=8088
MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
bash opt/serve_magi2.sh logs
curl -fsS "http://127.0.0.1:$MAGI2_API_PORT/health"
python generate.py --quant int4 --prompt "A fox in snow." \
  --resolution 540p --seconds 10 --fps 12.5 --seed 42 --teacache --no-sr
```

如已准备超分权重，执行以下命令。切换前等待队列清空，重启后等待服务就绪。Wan 2.1 也依赖常驻服务的 UniLatent 和 LTX 初始化。

```bash
MAGI2_QUANT=int4 bash sr/run_sr.sh check
MAGI2_QUANT=int4 MAGI2_RESIDENT_SR=1 bash opt/serve_magi2.sh restart
# 等待 /health 就绪，确认 sr_backends
python generate.py --quant int4 --prompt "A fox in snow." --resolution 256p \
  --fps 12.5 --seconds 10 --sparse --teacache --sr-start 75% \
  --sr-backend ltx --ltx-noise 0.909375 --ltx-steps 3
python generate.py --quant int4 --prompt "A fox in snow." --resolution 256p \
  --fps 25 --seconds 2 --no-sparse --no-teacache --sr-backend wan21 --sr-scale 4
```

超分参数和提前预测 x0 的规则见[调用说明](USAGE.md)。客户端和服务使用同一代码目录与 `MAGI2_API_PORT`。客户端的 `--quant` 和 HTTP 请求中的 `"quant":"int4"` 用于核对已加载模型。省略时可跟随当前服务。直接请求与服务不符时返回 HTTP 409。更换模型需在对应权重已备好时重启，例如 `export MAGI2_QUANT=w8a8` 后执行 `bash opt/serve_magi2.sh restart`。用 `bash opt/serve_magi2.sh stop` 关闭。

## 显存和验证

当前布局要求单机八卡 SP8、EP8。36 层 MoE 每层 16 个专家头，每卡持有 2 个，共 72 个。参考权重每卡约 28.69 GiB 专家和 17.94 GiB 其他 DiT 权重，合计 **46.63 GiB 静态占用**。峰值还包括通信、工作区、激活、Qwen、VAE 和可选超分。可以用 `MAGI2_RR_CHUNK_MAX` 和 `MAGI2_RR_CHUNK_MAX_720P` 调小工作分块，默认分别为 32768 和 20480。后者按 token 数触发。

超分阶段按需要将完整的打包专家头移到主机内存，空闲后按显存余量恢复。未恢复的头在前向按需传入，避免反复读盘和重打包。查看 `/health` 的 `expert_pool` 与 `resident_sr.int4`，并给主机镜像预留内存。大分辨率或长视频仍可能超出显存。

CUDA 直接使用打包的 S4 分片。计算能力 8.0 及以上可用 Triton 完成分组矩阵乘。默认 `MAGI2_CUDA_TRITON=auto`，编译不可用时告警并切换到按活跃专家反量化的 PyTorch 路径。设为 `1` 强制快路径，设为 `0` 可作参考对照。此设置针对量化，稀疏注意力仍用[官方算子](SPARSE.md)。

```bash
# 在目标 GPU 上核对测试输出，确认 test_triton_vs_torch 实际执行
MAGI2_CUDA_TRITON=1 python -B -m unittest -v cuda_rr.test_int4
MAGI2_ATTN=full MAGI2_CUDA_TRITON=1 MAGI2_SAMPLE_DIR=output/rr-fast \
  bash run.sh --quant int4 --prompt "A fox in snow." --resolution 256p --fps 12.5 --seconds 2 --seed 42
MAGI2_ATTN=full MAGI2_CUDA_TRITON=0 MAGI2_SAMPLE_DIR=output/rr-reference \
  bash run.sh --quant int4 --prompt "A fox in snow." --resolution 256p --fps 12.5 --seconds 2 --seed 42
```

**验证边界**　已做 CPU 张量、权重布局、路由、稠密量化和主机卸载回归。当前未在 NVIDIA 真机完成 Triton 编译、NCCL 多卡推理或画质、峰值显存和速度测试。请先跑单卡算子对照，再测八卡原片与超分。验收数据见 [main 的昇腾记录](https://github.com/Huage001/Economic-MAGI-2/blob/main/docs/INT4.md)，CUDA 需独立实测。

## 从原始模型转换（可选）

仅在持有授权的原始 BF16 分片且没有目标权重时使用。输入是 `$MAGI2_CKPT_ROOT/base`，目标使用独立的新目录。预留至少约 265 GiB 并另留临时空间。中断后使用同一输入和参数重跑即可复用已写分片。

```bash
export MAGI2_RR_DIR=/data/converted/magi2-int4
bash convert_int4.sh
bash run.sh --quant int4 --check
```

参考 [RedRoman/MAGI-2-INT4 固定版本](https://github.com/RedRoman/MAGI-2-INT4/tree/88c2559b1a4320e51fa6c5e2f0655c798dbc14ca)。保留了[上游说明与本地改动](../opt/magi2_int4/MODIFICATIONS.md)、[许可](../opt/magi2_int4/LICENSE)和[声明](../opt/magi2_int4/NOTICE)。仓库仅包含代码和校验清单，不提供模型权重。
