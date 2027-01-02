#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${MINDBENCH_MS_PACKAGE:-/home/ma-user/work/mindspore/build/package}:${PYTHONPATH:-}"
mkdir -p runs
log=$(mktemp runs/log.XXXXXXXX)
echo "$log"
python -u probe.py "$@" >"$log" 2>&1 || { tail -22 "$log"; exit 1; }
if grep -q '^\[ERROR\] PI' "$log"; then
    echo "Output checks completed with a PI compiler error. Inspect $log before interpreting capture."
    exit 2
fi
tail -2 "$log"
