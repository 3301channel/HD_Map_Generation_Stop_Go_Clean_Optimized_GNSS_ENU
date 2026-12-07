#!/usr/bin/env bash
# Four selected LiDAR runs plus run05_rtk; pure-position GNSS georeference after geometric fusion.
set -euo pipefail
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
RELEASE="$PROJECT"
PRINT_ONLY=0
if [[ ${1:-} == --print-command ]]; then PRINT_ONLY=1; shift; fi
if [[ $# != 1 ]]; then
  echo "Usage: $0 [--print-command] /data/HD_Map_Generation_Stop_Go_Results/NEW_DIRECTORY" >&2
  exit 2
fi
OUTPUT=$1
if [[ -e $OUTPUT ]]; then echo "Choose a new output directory: $OUTPUT" >&2; exit 2; fi
BACKEND=${BACKEND:-gpu}
GPU_CACHE_TARGETS=${GPU_CACHE_TARGETS:-4}
IMPORT_WORKERS=${IMPORT_WORKERS:-4}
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
MANIFEST=$(/usr/bin/python3 -B - "$PROJECT" <<'PYINPUT'
import hashlib, json, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

project=Path(sys.argv[1])
snapshot=json.loads((project/'source_snapshot.json').read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
for relative,expected in snapshot['source_sha256'].items():
    if sha(project/relative)!=expected:
        raise SystemExit(f'Pinned mapping code changed: {relative}')
sys.path.insert(0,str(project/'tools/stop_go'))
from import_vehicle_bags import discover_bags

base=Path('/data/HD_Map_Generation_Stop_Go_Data')
sessions=('run01_01','run02_01','run03_01','run04','run05_rtk')
entries=[];counts={};seen=set()
for session in sessions:
    root=base/session
    if not root.is_dir():raise SystemExit(f'Missing session directory: {root}')
    # Give a useful error for the known empty metadata instead of a TypeError.
    for metadata in root.rglob('metadata.yaml'):
        if not metadata.read_text().strip():
            raise SystemExit(f'Empty metadata: {metadata}. Run ros2 bag reindex -s mcap on that bag directory first.')
    try:records=discover_bags(root,lidar_topic='/rslidar_points')
    except Exception as error:raise SystemExit(f'{session}: {error}') from error
    # Explicit order across any nested directory layout; names do not imply poses.
    records.sort(key=lambda item:(item['start_time_ns'],item['bag']))
    counts[session]=len(records)
    for index,record in enumerate(records):
        bag=record['bag']
        if bag in seen:raise SystemExit(f'Duplicate selected bag: {bag}')
        seen.add(bag)
        station=f'S{index:04d}'
        entries.append(dict(bag=bag,session=session,station_id=station,
            physical_station_id=f'{session}/{station}',lidar_topic='/rslidar_points'))
data=dict(schema_version=1,description='Fresh five-run build including fixed-position GNSS run05_rtk; no old results or pair cache',
    created_utc=datetime.now(timezone.utc).isoformat(),sessions=counts,
    session_roles={'run04':'supplemental capture; not assumed closed','run05_rtk':'pure GNSS antenna positions; no reliable heading; not assumed closed'},bags=entries)
# The input record is outside OUTPUT because the builder requires a new output directory.
folder=project/'config/selected_runs'
folder.mkdir(parents=True,exist_ok=True)
with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',prefix='gnss_five_runs_',suffix='.json',dir=folder,delete=False) as stream:
    json.dump(data,stream,ensure_ascii=False,indent=2);stream.write('\n');manifest=Path(stream.name)
binding=dict(manifest=str(manifest),manifest_sha256=sha(manifest),
    source_snapshot_sha256=sha(project/'source_snapshot.json'),source_sha256=snapshot['source_sha256'],
    sessions=counts,stations=len(entries),raw_pointcloud_frames_read=False)
manifest.with_suffix('.binding.json').write_text(json.dumps(binding,ensure_ascii=False,indent=2)+'\n')
print(f'Selected bags: {counts}; total={len(entries)}',file=sys.stderr)
print(f'Capture manifest: {manifest}',file=sys.stderr)
print(str(manifest))
PYINPUT
)
COMMAND=(/usr/bin/python3 -B -u "$RELEASE/tools/stop_go/build_vehicle_map.py"
  --manifest "$MANIFEST" --output-dir "$OUTPUT" --lidar-topic /rslidar_points
  --gnss-config "${GNSS_CONFIG:-$PROJECT/config/gnss_run05.json}"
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
set +u
source /opt/ros/humble/setup.bash
set -u
exec "${COMMAND[@]}"
