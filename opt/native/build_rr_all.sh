#!/usr/bin/env bash
# Build all Ascend C + C-ABI + Pure-Rust artifacts for RedRoman INT4 (W4A16) on Ascend 910B3
# and install them into $MAGI2_HOME/libexec with relocatable $ORIGIN RPATH.
set -eo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
source env.sh

echo "=== [1/4] Building Ascend C RedRoman direct FP16 FRACTAL_NZ unpack kernel ==="
bash opt/native/rr_w4a16_unpack/build.sh

echo "=== [2/4] Building Ascend C LTX-2.5 fused ConvRot-256 + DynamicRowQuant kernel ==="
bash opt/native/ltx_convrot_quant/build.sh

echo "=== [3/4] Building Zero-PyTorch C++ ACL/Ascend C C-ABI bridge ==="
bash opt/native/rr_c_api/build.sh

echo "=== [4/4] Building Pure-Rust 1/2/4/8-card RedRoman NUMA 3-stream engine ==="
if ! command -v cargo >/dev/null 2>&1; then
    echo "cargo not found in PATH; install Rust toolchain or add cargo/bin to PATH." >&2
    exit 1
fi
export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C link-arg=-Wl,-rpath,\$ORIGIN"
(cd rust/magi2-engine && cargo build --release)
cp -f rust/magi2-engine/target/release/libmagi2_rust_engine.so "$MAGI2_HOME/libexec/libmagi2_rust_engine.so.new.$$"
chmod 755 "$MAGI2_HOME/libexec/libmagi2_rust_engine.so.new.$$"
mv "$MAGI2_HOME/libexec/libmagi2_rust_engine.so.new.$$" "$MAGI2_HOME/libexec/libmagi2_rust_engine.so"

echo "=== Installed Ascend C & Rust artifacts in $MAGI2_HOME/libexec ==="
ls -lh "$MAGI2_HOME/libexec/librr_w4a16_unpack_910b3.so" \
       "$MAGI2_HOME/libexec/libltx_convrot256_quant_910b3.so" \
       "$MAGI2_HOME/libexec/libmagi2_ascendc_c.so" \
       "$MAGI2_HOME/libexec/libmagi2_rust_engine.so"
