"""Tiny, explicitly synthetic display fixture; never a real navigation map."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def make_display_fixture(output, datum='WGS84'):
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    cloud = root / 'static_map.pcd'
    cloud.write_text('''# .PCD v0.7 - Synthetic display test only
VERSION 0.7
FIELDS x y z
SIZE 4 4 4
TYPE F F F
COUNT 1 1 1
WIDTH 4
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS 4
DATA ascii
0 0 0
1 0 0
0 1 0.2
1 1 0.2
''')
    poses = root / 'station_poses.csv'
    poses.write_text('session,station_id,x,y,z,roll,pitch,yaw\nsynthetic,S0000,0,0,0,0,0,0\n')
    anchors = root / 'anchors.json'
    anchors.write_text('{"synthetic_fixture":true,"stations":[]}\n')
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    bind = lambda path: dict(path=str(path), sha256=sha(path))
    identity = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
    artifact = root / 'georeference_attempts' / 'synthetic_correction' / 'georeference.json'
    artifact.parent.mkdir(parents=True)
    artifact.write_text(json.dumps(dict(synthetic_fixture=True, do_not_use_for_real_navigation=True,
        accepted=True, status='accepted', mode='rigid3d', datum=datum, datum_confirmed=True,
        datum_reference_epoch=2000.0 if datum == 'CGCS2000' else None,
        datum_source={'provider': 'synthetic CGCS2000 input'} if datum == 'CGCS2000' else None,
        lever_arm_confirmed=True, lever_arm_lidar_m=[0., 0., .5], map_frame='map',
        origin_lla=[30., 114., 60.], scale=1., height_reference='ellipsoidal',
        T_enu_from_map=identity, T_map_from_enu=identity,
        bindings=dict(station_poses=bind(poses), static_map=bind(cloud), anchors=bind(anchors))), indent=2))
    report = dict(synthetic_fixture=True, status='georeferenced_candidate_map_complete', stage='complete',
        georeference=dict(path=str(artifact.relative_to(root)), sha256=sha(artifact), accepted=True, status='accepted'),
        files={'static_map': str(cloud)}, station_poses=str(poses), gnss={'anchors': str(anchors)})
    (root / 'build_report.json').write_text(json.dumps(report, indent=2))
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_directory', type=Path)
    args = parser.parse_args()
    print(make_display_fixture(args.new_directory))
