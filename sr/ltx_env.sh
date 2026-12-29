# Source after MAGI-2/env.sh for the CUDA service or an independent LTX worker.
sr_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ltx_dir="$sr_dir/vendor/ltx/packages"
export PYTHONPATH="$sr_dir:$ltx_dir/ltx-core/src:$ltx_dir/ltx-pipelines/src:${MAGI2_SR_DEPS:-$sr_dir/deps}${LTX_DEPS:+:$LTX_DEPS}${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
