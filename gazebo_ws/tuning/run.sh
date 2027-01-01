#!/bin/bash
set -e
source "$(dirname "$0")/local.sh"
exec "${GO2_PYTHON:-../.venv/bin/python}" -u tuning/rounds.py "$@"
