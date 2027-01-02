#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="${MINDBENCH_MS_PACKAGE:-/home/ma-user/work/mindspore/build/package}:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
python -B paired.py "$@"
