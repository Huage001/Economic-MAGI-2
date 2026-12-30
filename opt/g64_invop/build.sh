#!/usr/bin/env bash
# Source the same CANN and Python environment as the inference server first.
set -eo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
: "${CANN_ROOT:=$ASCEND_HOME_PATH}"
: "${CANN_ROOT:?Source env.sh or set CANN_ROOT first}"
dir="${MAGI2_INV_BUILD:-$src/build-${CANN_ROOT##*/}}"
export ASCEND_HOME_PATH="$CANN_ROOT" ASCEND_TOOLKIT_HOME="$CANN_ROOT" ASCEND_INSTALL_PATH="$CANN_ROOT"
export PATH="$CANN_ROOT/bin:$CANN_ROOT/aarch64-linux/bin:$PATH"
mkdir -p "$dir"
mapfile -t pt < <(python -c 'import pathlib,torch,torch_npu; print(pathlib.Path(torch.__file__).parent); print(pathlib.Path(torch_npu.__file__).parent); print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
[[ ${#pt[@]} == 3 ]]
cmake -S "$src" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B3 \
  -DASCEND_CANN_PACKAGE_PATH="$CANN_ROOT" -DPT="${pt[0]}" -DNPU="${pt[1]}" -DCXX11_ABI="${pt[2]}"
cmake --build "$dir" --parallel 4
so=libmagi2_g64_inv.so
test -s "$dir/$so"
install -m 755 "$dir/$so" "$src/$so.new.$$"
mv "$src/$so.new.$$" "$src/$so"
sha256sum "$src/$so"
