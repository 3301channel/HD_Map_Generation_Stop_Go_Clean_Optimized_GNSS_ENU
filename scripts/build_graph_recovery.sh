#!/usr/bin/env bash
# New result only: verified exact pairs, graph/fusion/geographic gates rerun.
set -eo pipefail
source /opt/ros/humble/setup.bash
set -u
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
exec /usr/bin/python3 -B -u "$PROJECT/tools/stop_go/build_graph_recovery.py" "$@"
