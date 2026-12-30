#!/usr/bin/env bash
# Build and install the torch-free ACLNN bridge, Rust MoE library and microbenchmark.
set -e
root=$(cd "$(dirname "$0")/../.." && pwd)
crate="$root/rust/magi2-mxfp4-engine"
export MAGI2_CANN="${MAGI2_CANN:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.1}}"
if [[ -r "$MAGI2_CANN/set_env.sh" ]]; then
    source "$MAGI2_CANN/set_env.sh"
fi
set -euo pipefail
[[ -f "$MAGI2_CANN/include/aclnnop/aclnn_rotate_quant.h" ]] || {
    echo "Set MAGI2_CANN to the CANN 9.2.1 toolkit directory (missing aclnn_rotate_quant.h)" >&2
    exit 1
}
command -v cargo >/dev/null || { echo "Rust / Cargo 1.90 required" >&2; exit 1; }
mkdir -p "$root/libexec"
stage=$(mktemp -d "$root/libexec/.mxfp4.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
export MAGI2_LIBEXEC="$stage"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$crate/target}"
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$root=."
"${CXX:-g++}" -std=c++17 -fPIC -shared -O3 -ffile-prefix-map="$root"=. \
    -I"$MAGI2_CANN/include" -L"$MAGI2_CANN/lib64" \
    "$root/opt/native/mxfp4_c_api/magi2_mxfp4_c_api.cpp" \
    -lascendcl -lopapi -lnnopbase -o "$stage/libmagi2_mxfp4_c.so"
cargo build --offline --locked --release --manifest-path "$crate/Cargo.toml"
for name in libmagi2_rust_mxfp4.so magi2-mxfp4-bench; do
    install -m 755 "$CARGO_TARGET_DIR/release/$name" "$stage/$name"
done
for name in libmagi2_mxfp4_c.so libmagi2_rust_mxfp4.so magi2-mxfp4-bench; do
    mv -f "$stage/$name" "$root/libexec/$name"
done
echo "MXFP4 bridge, Rust library and benchmark installed in $root/libexec"
