#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
tmp="build/librr_reader.so.$$"
trap 'rm -f "$tmp"' EXIT
rustc --edition 2021 -O --crate-type cdylib rust/rr_reader.rs -o "$tmp"
mv "$tmp" build/librr_reader.so
