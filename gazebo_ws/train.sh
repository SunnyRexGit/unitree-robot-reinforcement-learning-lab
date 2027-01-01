#!/usr/bin/env bash
set -e
source "$(dirname "$0")/tuning/local.sh"
export ROS_DOMAIN_ID=96 GZ_PARTITION=go2_training_96
exec ../.venv/bin/python -u src/go2_route_gz/scripts/train_gz.py "$@"
