#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ${1:-} == train ]]; then
    shift
    exec .venv/bin/python scripts/train.py "$@"
fi
exec .venv/bin/python scripts/play.py "$@"
