#!/usr/bin/env bash
# Optional fast CPU repacker for Ascend. Run once before starting torchrun.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="$here/librepack_int4.so"
tmp="$(mktemp "$dest.XXXXXXXX")"
trap 'rm -f -- "$tmp"' EXIT
"${CXX:-g++}" -O3 -std=c++17 -fPIC -shared -fopenmp "$here/repack_int4.cpp" -o "$tmp"
chmod 755 "$tmp"
mv -f -- "$tmp" "$dest"
