#!/usr/bin/env bash
# Recover a completed registration failure, optionally waiting for an existing unit.
set -euo pipefail
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 FAILED_OR_RUNNING_OUTPUT_DIRECTORY [EXISTING_SYSTEMD_UNIT]" >&2
  exit 2
fi
COMMAND=(/usr/bin/python3 -B -u "$PROJECT/apps/auto_station_recovery/supervisor.py"
  --project "$PROJECT" --output-dir "$1" --resume)
if [[ $# == 2 ]]; then COMMAND+=(--wait-unit "$2"); fi
set +u
source /opt/ros/humble/setup.bash
set -u
exec "${COMMAND[@]}"
