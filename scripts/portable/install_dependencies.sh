#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
BACKEND=cpu
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND=${2:?Missing cpu or gpu}; shift 2 ;;
    -h|--help) echo 'Usage: bash scripts/portable/install_dependencies.sh [--backend cpu|gpu]'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ $BACKEND == cpu || $BACKEND == gpu ]] || { echo 'backend must be cpu or gpu' >&2; exit 2; }
source /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 22.04 && $(uname -m) == x86_64 ]] || {
  echo 'This migration package targets Ubuntu 22.04 x86_64 / ROS 2 Humble / Python 3.10.' >&2; exit 2;
}
[[ -f /opt/ros/humble/setup.bash ]] || { echo 'Install ROS 2 Humble and configure its apt repository first.' >&2; exit 2; }
if [[ $EUID == 0 ]]; then SUDO=(); else SUDO=(sudo); fi
PACKAGES=(python3.10 python3.10-dev python3.10-venv python3-pip libgl1 libegl1 libx11-6 libglib2.0-0 libgomp1 ca-certificates
  ros-humble-ros-base ros-humble-rosbag2-storage-mcap ros-humble-rosbag2-storage-default-plugins
  ros-humble-sensor-msgs-py ros-humble-nmea-msgs ros-humble-rosidl-runtime-py)
if [[ $BACKEND == gpu ]]; then
  PACKAGES+=(build-essential gcc-11 g++-11 cmake ninja-build pkg-config binutils nasm
    libeigen3-dev libgl1-mesa-dev libglu1-mesa-dev libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev)
fi
"${SUDO[@]}" apt-get update
"${SUDO[@]}" apt-get install -y --no-install-recommends "${PACKAGES[@]}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
if [[ -e $PROJECT/.venv ]]; then
  "$PROJECT/.venv/bin/python" -c 'import sys; assert sys.version_info[:2] == (3,10), "Existing .venv is not Python 3.10"'
else
  /usr/bin/python3.10 -m venv --system-site-packages "$PROJECT/.venv"
fi
"$PROJECT/.venv/bin/python" -m pip install 'pip==24.3.1'
"$PROJECT/.venv/bin/python" -m pip install --only-binary=:all: -r "$PROJECT/requirements-humble.txt"
mkdir -p "$PROJECT/build"
"$PROJECT/.venv/bin/python" -m pip freeze > "$PROJECT/build/python_freeze.txt"
echo 'Python/ROS dependencies installed. GPU additionally needs CUDA Toolkit 12.8 and a compatible NVIDIA driver.'
echo 'No CUDA toolkit/driver was changed and no mapping task was started.'
