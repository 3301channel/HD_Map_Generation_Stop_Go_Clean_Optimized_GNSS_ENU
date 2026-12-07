#!/usr/bin/env bash
# Display one explicitly selected geographic map. Never starts a map build.
set -euo pipefail
APP=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd -- "$APP/../.." && pwd)
PYTHON=/usr/bin/python3
TARGET=
NO_RVIZ=0
CHECK_ONLY=0
MAXIMUM_MAP_POINTS=2000000
NODE_ARGS=()

usage() {
  cat <<'EOF'
Usage: bash start.sh [options] RESULT_DIRECTORY_OR_GEOREFERENCE_JSON
  --check-only                 Validate the map and display settings; start no ROS processes
  --no-rviz                    Start map/GNSS publishers without opening RViz
  --maximum-map-points N        Display sampling limit (default 2000000); PCD stays unchanged
  --stale-seconds N             Fixed-position timeout (default 3)
  --maximum-trail-points N      Bounded trajectory size (default 10000)
  --minimum-spacing-m N         Minimum trajectory sampling distance (default 0.2)
  --jump-threshold-m N          Break trajectory at larger jumps (default 20)
  --trail-hz N                  Trajectory publication rate (default 2)
  --input-datum DATUM          WGS84 or CGCS2000 (default: selected map datum)
  --input-reference-epoch YEAR  Declared input reference epoch; must match map
  --fix-topic TOPIC             Input NavSatFix topic (default /gnss/fix)
  --quality-topic TOPIC         Input quality JSON topic (default /gnss/quality)
EOF
}

while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --no-rviz) NO_RVIZ=1; shift ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --maximum-map-points)
      if (($# < 2)); then echo 'Missing --maximum-map-points value' >&2; exit 2; fi
      MAXIMUM_MAP_POINTS=$2; shift 2 ;;
    --stale-seconds|--maximum-trail-points|--minimum-spacing-m|--jump-threshold-m|--trail-hz|--fix-topic|--quality-topic|--input-datum|--input-reference-epoch)
      if (($# < 2)); then echo "Missing $1 value" >&2; exit 2; fi
      NODE_ARGS+=("$1" "$2"); shift 2 ;;
    --*) echo "Unknown display option: $1" >&2; usage >&2; exit 2 ;;
    *)
      if [[ -n $TARGET ]]; then echo 'Select exactly one result directory or georeference file' >&2; exit 2; fi
      TARGET=$1; shift ;;
  esac
done
if [[ -z $TARGET ]]; then usage >&2; exit 2; fi
if [[ ! $MAXIMUM_MAP_POINTS =~ ^[1-9][0-9]*$ ]]; then
  echo '--maximum-map-points must be a positive integer' >&2; exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
TEMP_DIR=$(mktemp -d -t gnss-live-launch.XXXXXXXX)
PIDS=()
NAMES=()

cleanup() {
  local pid attempt active
  trap - EXIT INT TERM
  for pid in "${PIDS[@]}"; do kill -INT -- "-$pid" 2>/dev/null || true; done
  for attempt in {1..20}; do
    active=0
    for pid in "${PIDS[@]}"; do
      if kill -0 -- "-$pid" 2>/dev/null; then active=1; fi
    done
    if ((active == 0)); then break; fi
    sleep .1
  done
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  if ((${#PIDS[@]})); then sleep .2; fi
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
  for pid in "${PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  rm -rf -- "$TEMP_DIR"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$PYTHON" -B "$APP/resolve_display.py" --format nul "$TARGET" > "$TEMP_DIR/resolved.paths"
mapfile -d '' -t RESOLVED < "$TEMP_DIR/resolved.paths"
if ((${#RESOLVED[@]} != 2)); then echo 'Invalid resolved display paths' >&2; exit 2; fi
GEOREFERENCE=${RESOLVED[0]}
MAP_FILE=${RESOLVED[1]}
printf 'Verified geographic association: %s\nVerified map: %s\n' "$GEOREFERENCE" "$MAP_FILE"
# The node's check path validates the same numeric/topic options without ROS.
"$PYTHON" -B "$APP/node.py" --georeference "$GEOREFERENCE" "${NODE_ARGS[@]}" --check-only
if ((CHECK_ONLY)); then
  printf 'Check complete; no ROS processes started. Map display limit: %s points.\n' "$MAXIMUM_MAP_POINTS"
  exit 0
fi

set +u
source /opt/ros/humble/setup.bash
set -u
if ! command -v setsid >/dev/null; then echo 'setsid is required for owned process cleanup' >&2; exit 2; fi
if ((NO_RVIZ == 0)) && ! command -v rviz2 >/dev/null; then echo 'rviz2 is unavailable in the Humble environment' >&2; exit 2; fi
launch() {
  local name=$1
  shift
  setsid "$@" &
  PIDS+=("$!"); NAMES+=("$name")
}
launch map "$PYTHON" -B -u "$PROJECT/tools/stop_go/publish_pcd_map.py" \
  --map "$MAP_FILE" --frame map --topic /campus_map --maximum-points "$MAXIMUM_MAP_POINTS"
launch gnss "$PYTHON" -B -u "$APP/node.py" --georeference "$GEOREFERENCE" "${NODE_ARGS[@]}"
if ((NO_RVIZ == 0)); then launch rviz rviz2 -d "$APP/gnss_live.rviz"; fi
printf 'GNSS display started. Ctrl+C stops only these display processes.\n'
FINISHED_PID=
EXIT_STATUS=0
# Poll our own children so an immediate failure before supervision begins is
# still observed; wait -n may ignore a child that has already been reaped.
while [[ -z $FINISHED_PID ]]; do
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      FINISHED_PID=$pid
      wait "$pid" || EXIT_STATUS=$?
      break
    fi
  done
  if [[ -z $FINISHED_PID ]]; then sleep .2; fi
done
FINISHED_NAME=unknown
for index in "${!PIDS[@]}"; do
  if [[ ${PIDS[$index]} == "$FINISHED_PID" ]]; then FINISHED_NAME=${NAMES[$index]}; fi
done
if [[ $FINISHED_NAME == rviz && $EXIT_STATUS == 0 ]]; then
  echo 'RViz closed; stopping this display session.'
  exit 0
fi
printf 'Display process %s (PID %s) exited with status %s; stopping this session.\n' \
  "$FINISHED_NAME" "$FINISHED_PID" "$EXIT_STATUS" >&2
if ((EXIT_STATUS == 0)); then EXIT_STATUS=1; fi
exit "$EXIT_STATUS"
