#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
RELEASE="$PROJECT"
MANIFEST="$PROJECT/config/campus_698_20261120.json"
PRINT_ONLY=0
if [[ ${1:-} == --print-command ]]; then PRINT_ONLY=1; shift; fi
if [[ $# != 1 ]]; then
  echo "Usage: $0 [--print-command] /data/HD_Map_Generation_Stop_Go_Results/NEW_DIRECTORY" >&2
  exit 2
fi
OUTPUT=$1
BACKEND=${BACKEND:-cpu}
GPU_CACHE_TARGETS=${GPU_CACHE_TARGETS:-4}
IMPORT_WORKERS=${IMPORT_WORKERS:-2}
COARSE_WORKERS=${COARSE_WORKERS:-0}
AUTO_CONNECTIVITY=${AUTO_CONNECTIVITY:-1}
AUTO_STATIONARY_CROP=${AUTO_STATIONARY_CROP:-1}
AUTO_CONNECTIVITY_MAX_PAIRS=${AUTO_CONNECTIVITY_MAX_PAIRS:-64}
AUTO_CONNECTIVITY_ROUNDS=${AUTO_CONNECTIVITY_ROUNDS:-2}
if [[ ! $AUTO_CONNECTIVITY =~ ^[01]$ || ! $AUTO_STATIONARY_CROP =~ ^[01]$ ]]; then
  echo "AUTO_CONNECTIVITY and AUTO_STATIONARY_CROP must be 0 or 1" >&2; exit 2
fi
AUTO_CONNECTIVITY_FLAG=--auto-connectivity
AUTO_STATIONARY_FLAG=--auto-stationary-crop
if [[ $AUTO_CONNECTIVITY == 0 ]]; then AUTO_CONNECTIVITY_FLAG=--no-auto-connectivity; fi
if [[ $AUTO_STATIONARY_CROP == 0 ]]; then AUTO_STATIONARY_FLAG=--no-auto-stationary-crop; fi
if [[ ! $COARSE_WORKERS =~ ^[0-9]+$ ]] || [[ $COARSE_WORKERS != 0 && $BACKEND != gpu ]]; then
  echo "COARSE_WORKERS must be nonnegative; positive values require BACKEND=gpu" >&2; exit 2
fi
if [[ ! $IMPORT_WORKERS =~ ^[1-9][0-9]*$ ]]; then
  echo "IMPORT_WORKERS must be a positive integer" >&2; exit 2
fi
case "$BACKEND" in
  cpu) REGISTRATION_WORKERS=${REGISTRATION_WORKERS:-16} ;;
  gpu) REGISTRATION_WORKERS=${REGISTRATION_WORKERS:-1} ;;
  *) echo "BACKEND must be cpu or gpu" >&2; exit 2 ;;
esac
if [[ ! $GPU_CACHE_TARGETS =~ ^[1-9][0-9]*$ || ! $REGISTRATION_WORKERS =~ ^[1-9][0-9]*$ ]]; then
  echo "GPU_CACHE_TARGETS and REGISTRATION_WORKERS must be positive integers" >&2; exit 2
fi
if [[ $BACKEND == gpu && $REGISTRATION_WORKERS != 1 ]]; then
  echo "BACKEND=gpu requires REGISTRATION_WORKERS=1" >&2; exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
/usr/bin/python3 - "$RELEASE" "$MANIFEST" <<'PYVERIFY'
import hashlib,json,sys
from pathlib import Path
r=Path(sys.argv[1]);manifest=Path(sys.argv[2]);s=json.loads((r/'source_snapshot.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(manifest)==s['manifest_sha256'],'Capture profile changed; prepare a new version for new data'
assert all(sha(r/n)==h for n,h in s['source_sha256'].items()),'Pinned mapping code changed'
assert all(Path(x['bag']).is_dir() for x in json.loads(manifest.read_text())['bags']),'A selected bag is missing'
PYVERIFY
COMMAND=(/usr/bin/python3 -B -u "$RELEASE/tools/stop_go/build_vehicle_map.py"
  --manifest "$MANIFEST" --output-dir "$OUTPUT" --lidar-topic /rslidar_points
  --require-extended-fields --graph-selection joint --global-search height-yaw --ray-consistency
  --no-stable-structure-constraints --registration-workers "$REGISTRATION_WORKERS"
  --backend "$BACKEND" --gpu-cache-targets "$GPU_CACHE_TARGETS"
  --import-workers "$IMPORT_WORKERS"
  --coarse-workers "$COARSE_WORKERS"
  "$AUTO_CONNECTIVITY_FLAG" "$AUTO_STATIONARY_FLAG"
  --auto-connectivity-max-pairs "$AUTO_CONNECTIVITY_MAX_PAIRS"
  --auto-connectivity-rounds "$AUTO_CONNECTIVITY_ROUNDS"
  --cache-size 80 --joint-maximum-models 4096
  --minimum-sessions 2 --minimum-physical-stations 2 --minimum-viewpoint-baseline 1
  --voxel-size 0.05 --minimum-range 1.5 --maximum-range 100
  --temporal-window 0.5 --minimum-temporal-windows 3 --minimum-temporal-fraction 0.5
  --trim-start 0 --trim-end 0 --maximum-duration 0
  --maximum-static-spread 0.05 --support-radius 0.12 --support-normal-angle-deg 30
  --conflict-radius 0.30 --maximum-conflict-fraction 0.05 --minimum-station-coverage 0.20
  --archive-voxel 0.05 --static-voxel 0.10 --ndt-point-leaf 0.15)
if [[ $PRINT_ONLY == 1 ]]; then printf '%q ' "${COMMAND[@]}"; printf '\n'; exit 0; fi
if [[ -e $OUTPUT ]]; then echo "Choose a new output directory: $OUTPUT" >&2; exit 2; fi
set +u
source /opt/ros/humble/setup.bash
set -u
exec "${COMMAND[@]}"
