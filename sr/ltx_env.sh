# Source after MAGI-2/env.sh, only for the independent LTX subprocess.
sr_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ltx_dir="$sr_dir/vendor/ltx/packages"
ltx_deps="${LTX_DEPS:-${MAGI2_SR_DEPS:-$sr_dir/deps}}"
export PYTHONPATH="$sr_dir:$ltx_dir/ltx-core/src:$ltx_dir/ltx-pipelines/src:${MAGI2_SR_DEPS:-$sr_dir/deps}:$ltx_deps:$PYTHONPATH"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
