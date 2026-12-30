#!/usr/bin/env bash
# One local request, including a temporary service and automatic teardown.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
source env.sh
exec python -B example.py "$@"
