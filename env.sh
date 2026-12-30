# Source from bash. Paths set by the caller take precedence over bundle defaults.
export MAGI2_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export MAGI2_ASSETS="${MAGI2_ASSETS:-$MAGI2_HOME}"
export MAGI2_CKPT_ROOT="${MAGI2_CKPT_ROOT:-$MAGI2_ASSETS/ckpt}"
export MAGI2_BF16_DIR="${MAGI2_BF16_DIR:-$MAGI2_CKPT_ROOT/base}"
# Empty = quantize at load time without making a persistent INT8 copy.
export MAGI2_W8A8_CACHE="${MAGI2_W8A8_CACHE:-}"
export MAGI2_MXFP4_SOURCE="${MAGI2_MXFP4_SOURCE:-auto}"
export MAGI2_MXFP4_URL="${MAGI2_MXFP4_URL:-}"
export MAGI2_MXFP4_CALIB="${MAGI2_MXFP4_CALIB:-$MAGI2_CKPT_ROOT/calib_amax.safetensors}"
export MAGI2_MXFP4_SMOOTH="${MAGI2_MXFP4_SMOOTH:-head025}"
export MAGI2_MXFP4_DIR="${MAGI2_MXFP4_DIR:-$MAGI2_CKPT_ROOT/mxfp4}"
export MAGI2_SR_CKPT_ROOT="${MAGI2_SR_CKPT_ROOT:-$MAGI2_ASSETS/sr/ckpt}"
export MAGI2_SR_DEPS="${MAGI2_SR_DEPS:-$MAGI2_ASSETS/sr/deps}"
export LTX_ROOT="${LTX_ROOT:-$MAGI2_SR_CKPT_ROOT/LTX-2.5}"
export UNI_ROOT="${UNI_ROOT:-$MAGI2_SR_CKPT_ROOT/UniLatent}"
export WAN21_VAE="${WAN21_VAE:-$MAGI2_SR_CKPT_ROOT/vae/Wan2.1_VAE.pth}"
export WAN22_VAE="${WAN22_VAE:-$MAGI2_CKPT_ROOT/vae/Wan2.2_VAE.pth}"
export MAGI2_VENV="${MAGI2_VENV:-$MAGI2_HOME/.venv}"
if [[ -x "$MAGI2_VENV/bin/python" ]]; then export PATH="$MAGI2_VENV/bin:$PATH"; fi
export TMPDIR="$MAGI2_HOME/tmp" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$MAGI2_HOME/output" "$MAGI2_HOME/logs"
export HF_HOME="${HF_HOME:-$MAGI2_HOME/.cache/hf}" HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=2400
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export PYTHONWARNINGS=ignore::UserWarning:torch_npu.utils.collect_env
export MAGI2_CANN="${MAGI2_CANN:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.1}}"
export CANN_ROOT="$MAGI2_CANN"
if [[ -r "$CANN_ROOT/set_env.sh" ]]; then source "$CANN_ROOT/set_env.sh" || return 1; fi
export ASCEND_HOME_PATH="$CANN_ROOT" ASCEND_TOOLKIT_HOME="$CANN_ROOT" ASCEND_OPP_PATH="$CANN_ROOT/opp"
export PYTHONPATH="$MAGI2_HOME/opt:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$MAGI2_HOME/libexec:$CANN_ROOT/lib64:${LD_LIBRARY_PATH:-}"
if command -v python >/dev/null; then
    _site=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
    export LD_LIBRARY_PATH="$_site/torch/lib:$_site/torch_npu/lib:$LD_LIBRARY_PATH"
    unset _site
fi
