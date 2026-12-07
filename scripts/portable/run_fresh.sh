#!/usr/bin/env bash
# Portable, explicit-backend fresh build followed by GNSS joint ENU fusion.
set -euo pipefail
FRESH_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
FRESH_PYTHON=${PYTHON_EXECUTABLE:-$FRESH_PROJECT/.venv/bin/python}

# Help works before dependency installation and does not source ROS or write files.
for FRESH_ARGUMENT in "$@"; do
  if [[ $FRESH_ARGUMENT == --help || $FRESH_ARGUMENT == -h ]]; then
    if [[ ! -x $FRESH_PYTHON ]]; then FRESH_PYTHON=$(command -v python3); fi
    exec "$FRESH_PYTHON" -B "$FRESH_PROJECT/scripts/portable/run_fresh.py" --help
  fi
done
if [[ ! -x $FRESH_PYTHON ]]; then
  echo "Python environment missing: $FRESH_PYTHON. Complete MIGRATION_HUMBLE.md installation first." >&2
  exit 2
fi
if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "ROS 2 Humble is required: /opt/ros/humble/setup.bash is missing." >&2
  exit 2
fi
# Clear other ROS/Conda overlays before selecting the target Humble environment.
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH ROS_PACKAGE_PATH
unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION PYTHONHOME PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
export PATH="$FRESH_PROJECT/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
set +u
source /opt/ros/humble/setup.bash
set -u
export PYTHONDONTWRITEBYTECODE=1 PYTHON_EXECUTABLE="$FRESH_PYTHON"
exec "$FRESH_PYTHON" -B -u "$FRESH_PROJECT/scripts/portable/run_fresh.py" "$@"
