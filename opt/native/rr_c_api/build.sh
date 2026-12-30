#!/usr/bin/env bash
set -eo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
if [[ -z "${MAGI2_HOME:-}" ]]; then source "$src/../../../env.sh"; fi
: "${CANN_ROOT:?source env.sh first}"
rr_build="${MAGI2_RR_UNPACK_BUILD:-$MAGI2_HOME/opt/native/rr_w4a16_unpack/build}"
if [[ ! -f "$rr_build/lib/librr_w4a16_aiv.a" ]]; then
    echo "Missing $rr_build/lib/librr_w4a16_aiv.a — run opt/native/rr_w4a16_unpack/build.sh first" >&2
    exit 1
fi
mkdir -p "$MAGI2_HOME/libexec"
out="$MAGI2_HOME/libexec/libmagi2_ascendc_c.so"
g++ -O3 -std=c++17 -fPIC -shared \
  -I"$CANN_ROOT/include" \
  -I"$CANN_ROOT/include/aclnn" \
  -I"$CANN_ROOT/aarch64-linux/include" \
  -I"$rr_build/include/rr_w4a16_aiv" \
  "$src/magi2_c_api.cpp" \
  -L"$rr_build/lib" \
  -L"$CANN_ROOT/lib64" \
  -L"$CANN_ROOT/aarch64-linux/lib64" \
  -Wl,-rpath,'$ORIGIN' \
  -lrr_w4a16_aiv \
  -lascendcl -lopapi -lnnopbase -lregister -lplatform -lascendalog -ldl \
  -o "$out.new.$$"
chmod 755 "$out.new.$$"
mv "$out.new.$$" "$out"
echo "Built & installed $out"
nm -D "$out" | grep " T magi2_c_"
ldd "$out" | grep -E "torch|not found" || true
sha256sum "$out"
