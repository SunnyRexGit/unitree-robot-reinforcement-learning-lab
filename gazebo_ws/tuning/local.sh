#!/bin/bash
# Keep every runtime's working files under the project.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
runtime="$PWD/../runs/gz_runtime"
mkdir -p "$runtime"/{home,tmp,logs,cache,run}
export HOME="$runtime/home" TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$HOME/.config" XDG_DATA_HOME="$HOME/.local/share"
export XDG_STATE_HOME="$HOME/.local/state" ROS_HOME="$HOME/.ros" ROS_LOG_DIR="$runtime/logs"
export GZ_HOMEDIR="$HOME" GZ_LOG_PATH="$runtime/logs" GZ_FUEL_CACHE_PATH="$HOME/.gz/fuel"
mkdir -p "$GZ_FUEL_CACHE_PATH"
export MPLCONFIGDIR="$runtime/cache/matplotlib" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 GZ_IP=127.0.0.1
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo"/></Interfaces><AllowMulticast>false</AllowMulticast></General><Discovery><Peers><Peer Address="127.0.0.1"/></Peers><ParticipantIndex>auto</ParticipantIndex></Discovery></Domain></CycloneDDS>'
unset ROS_LOCALHOST_ONLY GO2_ACTOR_SNAPSHOT GO2_GZ_TRAIN
source /opt/ros/jazzy/setup.bash
source install/local_setup.bash
export GZ_SIM_SYSTEM_PLUGIN_PATH="$PWD/install/go2_route_gz/lib:$GZ_SIM_SYSTEM_PLUGIN_PATH"
export GZ_SIM_RESOURCE_PATH="$PWD/install/go2_route_gz/share:$GZ_SIM_RESOURCE_PATH"
export PYTHONPATH="$PWD/src/go2_route_gz/scripts:$PYTHONPATH"
