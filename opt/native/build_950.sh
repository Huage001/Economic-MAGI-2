#!/usr/bin/env bash
# Builds the native 950DT operators with the current torch/torch_npu pair.
# Usage: bash opt/native/build_950.sh [all|mxfp4|ascendc|magi2_mhc|spark_inverse|...]
set -e
root=$(cd "$(dirname "$0")/../.." && pwd)
target=${1:-all}
export MAGI2_CANN="${MAGI2_CANN:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.1}}"
if [[ "$target" == all || "$target" == mxfp4 ]]; then
    bash "$root/opt/native/build_mxfp4.sh"
    [[ "$target" != mxfp4 ]] || exit 0
fi
if [[ -r "$MAGI2_CANN/set_env.sh" ]]; then
    source "$MAGI2_CANN/set_env.sh"
fi
set -euo pipefail
export ASCEND_HOME_PATH="$MAGI2_CANN"
soc=ascend950dt_9572
build_root="${MAGI2_BUILD_DIR:-$root/build/$soc}"
mkdir -p "$build_root" "$root/libexec"
# CANN merges device objects in place. Reusing a completed build tree can
# feed an already merged ELF to ld.lld during a second build.
build_root=$(mktemp -d "$build_root/run.XXXXXXXX")
paths=()
while IFS= read -r path; do
    paths+=("$path")
done < <("${PYTHON:-python3}" - <<'PY'
from pathlib import Path
import torch
import torch_npu
print(Path(torch.__file__).parent)
print(Path(torch_npu.__file__).parent)
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
PY
)
[[ ${#paths[@]} == 3 ]] || {
    echo "Activate a Python environment with matching torch and torch_npu first" >&2
    exit 1
}
build_operator() {
    local name=$1 src=$2 output=$3
    local dir="$build_root/$name" dest="$root/libexec/lib$output.so"
    if [[ "$target" != all && "$target" != ascendc && "$target" != "$name" ]]; then
        return
    fi
    echo "Building $name for $soc"
    local args=()
    if grep -q '[$]{PT}' "$root/$src/CMakeLists.txt"; then
        args+=(-DPT="${paths[0]}" -DNPU="${paths[1]}" -DCXX11_ABI="${paths[2]}")
    else
        args+=(-DTORCH_PATH="${paths[0]}" -DTORCH_NPU_PATH="${paths[1]}" -DGLIBCXX_USE_CXX11_ABI="${paths[2]}")
    fi
    cmake -S "$root/$src" -B "$dir" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$root=. -ffile-prefix-map=${paths[0]}=torch -ffile-prefix-map=${paths[1]}=torch_npu" -DCMAKE_SKIP_RPATH=ON \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DSOC_VERSION="$soc" \
        -DASCEND_CANN_PACKAGE_PATH="$MAGI2_CANN" "${args[@]}"
    cmake --build "$dir" --parallel "${JOBS:-4}"
    install -m 755 "$dir/lib$name.so" "$dest.new.$$"
    mv -f "$dest.new.$$" "$dest"
    built=$((built + 1))
}
built=0
for op in mhc mhc_mix_post swiglu7_quant w8a8_ops; do
    build_operator "magi2_$op" "opt/native/$op" "magi2_${op}_950dt"
done
build_operator vedafast_magi2 opt/native/vedafast_magi2 vedafast_magi2_950dt
for op in inverse partition_fast permute preproc proxy_four small_split terminal; do
    build_operator "spark_$op" "spark_ops_src/ascendc_$op" "spark_$op"
done
for op in spark_joint_v4 veda_spark128; do
    build_operator "$op" "spark_ops_src/ascendc_$op" "$op"
done
if [[ "$built" == 0 ]]; then
    echo "Unknown build target: $target. Use all, mxfp4, ascendc or an operator like magi2_mhc." >&2
    exit 2
fi
echo "Installed $built Ascend C operators in $root/libexec"
