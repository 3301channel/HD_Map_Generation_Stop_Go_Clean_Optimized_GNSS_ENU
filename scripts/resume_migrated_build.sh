#!/usr/bin/env bash
# Verify a prepared package, replay every original builder parameter, keep all remaining stages.
set -euo pipefail
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PRINT_ONLY=0
if [[ ${1:-} == --print-command ]]; then PRINT_ONLY=1; shift; fi
if [[ $# != 2 ]]; then
  echo "Usage: $0 [--print-command] /absolute/package/manifest.json /absolute/NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
PACKAGE=$1
OUTPUT=$2
AUTO_EXCLUDE_FAILED_STATIONS=${AUTO_EXCLUDE_FAILED_STATIONS:-1}
if [[ ! $AUTO_EXCLUDE_FAILED_STATIONS =~ ^[01]$ ]]; then
  echo "AUTO_EXCLUDE_FAILED_STATIONS must be 0 or 1" >&2; exit 2
fi
if [[ ! -f $PACKAGE ]]; then echo "Migration package manifest is missing: $PACKAGE" >&2; exit 2; fi
if [[ -e $OUTPUT ]]; then echo "Choose a new output directory: $OUTPUT" >&2; exit 2; fi
COMMAND=(/usr/bin/python3 -B -u "$PROJECT/tools/stop_go/resume_migrated_build.py"
  --cache-migration "$PACKAGE" --output-dir "$OUTPUT")
if [[ $PRINT_ONLY == 1 ]]; then
  echo "Automatic isolated-station exclusion: $AUTO_EXCLUDE_FAILED_STATIONS" >&2
  exec "${COMMAND[@]}" --print-command
fi
if [[ $AUTO_EXCLUDE_FAILED_STATIONS == 1 ]]; then
  COMMAND=(/usr/bin/python3 -B -u "$PROJECT/apps/auto_station_recovery/supervisor.py"
    --project "$PROJECT" --output-dir "$OUTPUT" -- "${COMMAND[@]}")
fi
set +u
source /opt/ros/humble/setup.bash
set -u
exec "${COMMAND[@]}"
