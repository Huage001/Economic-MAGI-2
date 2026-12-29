#!/usr/bin/env bash
set -eo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
if [[ -z "${MAGI2_HOME:-}" ]]; then source "$src/../../../env.sh"; fi
: "${CANN_ROOT:?source env.sh first}"
export ASCEND_HOME_PATH="$CANN_ROOT" ASCEND_TOOLKIT_HOME="$CANN_ROOT" ASCEND_INSTALL_PATH="$CANN_ROOT"
export PATH="$CANN_ROOT/bin:$CANN_ROOT/aarch64-linux/bin:$PATH"
dir="${MAGI2_W8A8_OPS_BUILD:-$MAGI2_HOME/tmp/ascend_w8a8_ops_910b3}"
rm -rf "$dir"
mapfile -t pt < <(python -c 'import torch,torch_npu,pathlib;print(pathlib.Path(torch.__file__).parent);print(pathlib.Path(torch_npu.__file__).parent);print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
[[ ${#pt[@]} == 3 ]]
cmake -S "$src" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B3 \
  -DASCEND_CANN_PACKAGE_PATH="$CANN_ROOT" -DPT="${pt[0]}" -DNPU="${pt[1]}" -DCXX11_ABI="${pt[2]}"
cmake --build "$dir" --parallel 4
test -s "$dir/libmagi2_w8a8_ops.so"
mkdir -p "$MAGI2_HOME/libexec"
file="$MAGI2_HOME/libexec/libmagi2_w8a8_ops_910b3.so"
install -m 700 "$dir/libmagi2_w8a8_ops.so" "$file.new.$$"
mv "$file.new.$$" "$file"
sha256sum "$file"
