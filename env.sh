# source this file in the ModelArts PyTorch 2.7.1 shell
export MAGI2_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Weights and the Python environment can be kept outside this directory.
export MAGI2_ASSETS="${MAGI2_ASSETS:-$MAGI2_HOME}"
export MAGI2_CKPT_ROOT="${MAGI2_CKPT_ROOT:-$MAGI2_ASSETS/ckpt}"
export MAGI2_VENV="${MAGI2_VENV:-$MAGI2_HOME/.venv}"
export MAGI2_SR_DEPS="${MAGI2_SR_DEPS:-$MAGI2_ASSETS/sr/deps}"
export LTX_ROOT="${LTX_ROOT:-$MAGI2_ASSETS/sr/ckpt/LTX-2.5}"
export UNI_ROOT="${UNI_ROOT:-$MAGI2_ASSETS/sr/ckpt/UniLatent}"
export WAN21_VAE="${WAN21_VAE:-$MAGI2_ASSETS/sr/ckpt/vae/Wan2.1_VAE.pth}"
export WAN22_VAE="${WAN22_VAE:-$MAGI2_CKPT_ROOT/vae/Wan2.2_VAE.pth}"
export TMPDIR="$MAGI2_HOME/tmp" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$MAGI2_HOME/output" "$MAGI2_HOME/logs"
export HF_HOME="$MAGI2_HOME/.cache/hf" HF_HUB_OFFLINE=1
export PYTHONPATH="$MAGI2_HOME/opt:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=2400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PATH="$MAGI2_VENV/bin:/usr/local/ffmpeg/bin:$PATH"
export PYTHONWARNINGS=ignore::UserWarning:torch_npu.utils.collect_env
export CANN_ROOT="${MAGI2_CANN:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
export ASCEND_HOME_PATH="$CANN_ROOT" ASCEND_TOOLKIT_HOME="$CANN_ROOT" ASCEND_OPP_PATH="$CANN_ROOT/opp" ASCEND_AICPU_PATH="$CANN_ROOT"
export LD_LIBRARY_PATH="$CANN_ROOT/aarch64-linux/lib64:$CANN_ROOT/opp/lib64:$CANN_ROOT/lib64/plugin/opskernel:$CANN_ROOT/lib64/plugin/nnengine:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$CANN_ROOT/python/site-packages:$CANN_ROOT/opp/built-in/op_impl/ai_core/tbe:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1
