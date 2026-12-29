#!/usr/bin/env bash
set -eo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
if [[ -z "${MAGI2_HOME:-}" ]]; then source "$src/../../../env.sh"; fi
: "${CANN_ROOT:?source env.sh first}"
unpack_build="${MAGI2_W4A8_UNPACK_BUILD:-$MAGI2_HOME/opt/native/w4a8_unpack/build}"
fused_build="${MAGI2_W4A8_FUSED_BUILD:-$MAGI2_HOME/opt/native/w4a8_fused/build}"
if [[ ! -f "$unpack_build/lib/libw4a8_aiv.a" ]]; then
    echo "Missing $unpack_build/lib/libw4a8_aiv.a — run opt/native/w4a8_unpack/build.sh first" >&2
    exit 1
fi
if [[ ! -f "$fused_build/lib/libw4a8_fused_aiv.a" ]]; then
    echo "Missing $fused_build/lib/libw4a8_fused_aiv.a — run opt/native/w4a8_fused/build.sh first" >&2
    exit 1
fi
mkdir -p "$MAGI2_HOME/libexec"
out="$MAGI2_HOME/libexec/libmagi2_ascendc_c.so"
g++ -O3 -std=c++17 -fPIC -shared \
  -I"$CANN_ROOT/include" \
  -I"$CANN_ROOT/include/aclnn" \
  -I"$CANN_ROOT/aarch64-linux/include" \
  -I"$unpack_build/include/w4a8_aiv" \
  -I"$fused_build/include/w4a8_fused_aiv" \
  "$src/magi2_c_api.cpp" \
  -L"$unpack_build/lib" \
  -L"$fused_build/lib" \
  -L"$CANN_ROOT/lib64" \
  -L"$CANN_ROOT/aarch64-linux/lib64" \
  -Wl,-rpath,'$ORIGIN' \
  -lw4a8_aiv -lw4a8_fused_aiv \
  -lascendcl -lopapi -lnnopbase -lregister -lplatform -lascendalog -ldl \
  -o "$out.new.$$"
chmod 700 "$out.new.$$"
mv "$out.new.$$" "$out"
echo "Built & installed $out"
nm -D "$out" | grep " T magi2_c_"
ldd "$out" | grep -E "torch|not found" || true
sha256sum "$out"
