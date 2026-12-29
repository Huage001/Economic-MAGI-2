#!/usr/bin/env bash
# Build the complete W4A8-ConvRot Ascend C + pure-C++ ACL bridge + Rust 3-stream engine stack
# and install all shared libraries into $MAGI2_HOME/libexec/.
set -eo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
if [[ -z "${MAGI2_HOME:-}" ]]; then source "$src/../../env.sh"; fi

echo "=== [1/4] Building Ascend C W4A8 direct-FRACTAL_NZ unpack kernel ==="
bash "$MAGI2_HOME/opt/native/w4a8_unpack/build.sh"

echo "=== [2/4] Building Ascend C Fused SwiGLU7 + FWHT256 + DynamicQuant kernel ==="
bash "$MAGI2_HOME/opt/native/w4a8_fused/build.sh"

echo "=== [3/4] Building zero-PyTorch C++ ACL/AscendC bridge (libmagi2_ascendc_c.so) ==="
bash "$MAGI2_HOME/opt/native/w4a8_c_api/build.sh"

echo "=== [4/4] Building Pure-Rust 1/2/4/8-card NUMA 3-Stream Engine ==="
if ! command -v cargo >/dev/null 2>&1; then
    echo "cargo not found in PATH. Install Rust (rustc/cargo) or export PATH before building Rust engine." >&2
    exit 1
fi
(
    cd "$MAGI2_HOME/rust/magi2-engine"
    MAGI2_LIBEXEC="$MAGI2_HOME/libexec" cargo build --release
)
mkdir -p "$MAGI2_HOME/libexec"
install -m 700 "$MAGI2_HOME/rust/magi2-engine/target/release/libmagi2_rust_engine.so" "$MAGI2_HOME/libexec/libmagi2_rust_engine.so.new.$$"
mv "$MAGI2_HOME/libexec/libmagi2_rust_engine.so.new.$$" "$MAGI2_HOME/libexec/libmagi2_rust_engine.so"
install -m 700 "$MAGI2_HOME/rust/magi2-engine/target/release/magi2-bench" "$MAGI2_HOME/libexec/magi2-bench.new.$$"
mv "$MAGI2_HOME/libexec/magi2-bench.new.$$" "$MAGI2_HOME/libexec/magi2-bench"

echo "=== Installed W4A8 + Rust artifacts in $MAGI2_HOME/libexec ==="
sha256sum \
    "$MAGI2_HOME/libexec/libw4a8_unpack_910b3.so" \
    "$MAGI2_HOME/libexec/libw4a8_fused_910b3.so" \
    "$MAGI2_HOME/libexec/libmagi2_ascendc_c.so" \
    "$MAGI2_HOME/libexec/libmagi2_rust_engine.so" \
    "$MAGI2_HOME/libexec/magi2-bench"
