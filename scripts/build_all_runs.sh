#!/usr/bin/env bash
# Select config/build_runs.json; optional space-separated RUNS overrides it; fresh build.
set -euo pipefail
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
RELEASE="$PROJECT"
PRINT_ONLY=0
if [[ ${1:-} == --print-command ]]; then PRINT_ONLY=1; shift; fi
if [[ $# != 1 ]]; then
  echo "Usage: $0 [--print-command] /absolute/path/to/NEW_DIRECTORY" >&2
  exit 2
fi
OUTPUT=$1
if [[ -e $OUTPUT ]]; then echo "Choose a new output directory: $OUTPUT" >&2; exit 2; fi
export DATA_ROOT=${DATA_ROOT:-/data/HD_Map_Generation_Stop_Go_Data}
PYTHON_EXECUTABLE=${PYTHON_EXECUTABLE:-/usr/bin/python3}
BACKEND=${BACKEND:-gpu}
GPU_CACHE_TARGETS=${GPU_CACHE_TARGETS:-4}
IMPORT_WORKERS=${IMPORT_WORKERS:-4}
COARSE_WORKERS=${COARSE_WORKERS:-0}
AUTO_CONNECTIVITY=${AUTO_CONNECTIVITY:-1}
AUTO_EXCLUDE_FAILED_STATIONS=${AUTO_EXCLUDE_FAILED_STATIONS:-1}
AUTO_STATIONARY_CROP=${AUTO_STATIONARY_CROP:-1}
AUTO_CONNECTIVITY_MAX_PAIRS=${AUTO_CONNECTIVITY_MAX_PAIRS:-64}
AUTO_CONNECTIVITY_ROUNDS=${AUTO_CONNECTIVITY_ROUNDS:-2}
if [[ ! $AUTO_CONNECTIVITY =~ ^[01]$ || ! $AUTO_STATIONARY_CROP =~ ^[01]$ || ! $AUTO_EXCLUDE_FAILED_STATIONS =~ ^[01]$ ]]; then
  echo "AUTO_CONNECTIVITY, AUTO_STATIONARY_CROP and AUTO_EXCLUDE_FAILED_STATIONS must be 0 or 1" >&2; exit 2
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
MANIFEST=$("$PYTHON_EXECUTABLE" -B - "$PROJECT" <<'PYINPUT'
import hashlib, json, os, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

project=Path(sys.argv[1])
snapshot=json.loads((project/'source_snapshot.json').read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
for relative,expected in snapshot['source_sha256'].items():
    if sha(project/relative)!=expected:
        raise SystemExit(f'Pinned mapping code changed: {relative}')
sys.path.insert(0,str(project/'tools/stop_go'))
from capture_run_selection import discover_selected_runs, resolve_runs_text

base=Path(os.environ['DATA_ROOT']).expanduser().resolve()
try:
    override=os.environ.get('RUNS')
    runs_text=resolve_runs_text(project/'config/build_runs.json',override=override)
    records,selected_runs=discover_selected_runs(base,runs_text,lidar_topic='/rslidar_points')
except Exception as error:
    raise SystemExit(f'Capture selection failed: {error}') from error
entries=[];counts={}
for record in records:
    session=record['session'];station=record['station_id']
    counts[session]=counts.get(session,0)+1
    entries.append(dict(bag=record['bag'],session=session,station_id=station,
        physical_station_id=record['physical_station_id'],lidar_topic=record['lidar_topic']))
data=dict(schema_version=1,description='Fresh build from selected indexed bags; GNSS position association; no old results or pair cache',
    selection=dict(mode='all' if selected_runs is None else 'explicit_runs',runs=selected_runs,input_root=str(base),
        source='RUNS environment' if override is not None else str(project/'config/build_runs.json')),
    created_utc=datetime.now(timezone.utc).isoformat(),sessions=counts,
    session_roles={'run04':'supplemental capture; not assumed closed','run05_rtk':'pure GNSS antenna positions; no reliable heading; not assumed closed'},bags=entries)
# The input record is outside OUTPUT because the builder requires a new output directory.
folder=project/'config/selected_runs'
folder.mkdir(parents=True,exist_ok=True)
with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',prefix='all_runs_gnss_',suffix='.json',dir=folder,delete=False) as stream:
    json.dump(data,stream,ensure_ascii=False,indent=2);stream.write('\n');manifest=Path(stream.name)
binding=dict(manifest=str(manifest),manifest_sha256=sha(manifest),
    source_snapshot_sha256=sha(project/'source_snapshot.json'),source_sha256=snapshot['source_sha256'],
    sessions=counts,stations=len(entries),selection=data['selection'],raw_pointcloud_frames_read=False)
manifest.with_suffix('.binding.json').write_text(json.dumps(binding,ensure_ascii=False,indent=2)+'\n')
print(f'Capture selection: {selected_runs if selected_runs is not None else "all runs"}',file=sys.stderr)
print(f'Selected bags: {counts}; total={len(entries)}',file=sys.stderr)
print(f'Capture manifest: {manifest}',file=sys.stderr)
print(str(manifest))
PYINPUT
)
COMMAND=("$PYTHON_EXECUTABLE" -B -u "$RELEASE/tools/stop_go/build_vehicle_map.py"
  --manifest "$MANIFEST" --output-dir "$OUTPUT" --lidar-topic /rslidar_points
  --gnss-config "${GNSS_CONFIG:-$PROJECT/config/gnss_run05.json}"
  --require-extended-fields --auto-capture-segments --graph-selection joint --global-search height-yaw --ray-consistency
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
if [[ $AUTO_EXCLUDE_FAILED_STATIONS == 1 ]]; then
  COMMAND=("$PYTHON_EXECUTABLE" -B -u "$PROJECT/apps/auto_station_recovery/supervisor.py"
    --project "$PROJECT" --output-dir "$OUTPUT" -- "${COMMAND[@]}")
fi
if [[ $PRINT_ONLY == 1 ]]; then printf '%q ' "${COMMAND[@]}"; printf '\n'; exit 0; fi
set +u
source /opt/ros/humble/setup.bash
set -u
exec "${COMMAND[@]}"
