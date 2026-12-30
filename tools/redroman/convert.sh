#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>convert.lock
flock -n 9 || { echo 'Conversion is already running'; exit 2; }
echo $$ > convert.pid
echo running > convert.rc
trap 'rc=$?; echo "$rc" > convert.rc; date' EXIT
date
source ../../env.sh

export PYTHONPATH="$PWD:$MAGI2_HOME/opt:$PYTHONPATH"
export OMP_NUM_THREADS="${RR_THREADS:-24}" MKL_NUM_THREADS=1
if [[ ! -e "${MAGI2_RR_DIR:-$PWD/base}/magi2_int4.json" && -z "${RR_CALIBRATION:-}" && $(uname -m) = aarch64 && ${RR_FAST:-1} = 1 ]] && command -v g++ >/dev/null; then
    g++ -O3 -std=c++17 -fopenmp -fPIC -fno-fast-math -shared pack.cpp -o pack64.tmp.so
    mv pack64.tmp.so pack64.so
fi
nice -n 10 python -B -u convert_rr.py
