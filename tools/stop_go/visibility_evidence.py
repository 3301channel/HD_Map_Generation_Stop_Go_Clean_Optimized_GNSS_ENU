#!/usr/bin/env python3
"""Raw-frame temporal visibility evidence, separate from station geometry.

Angular neighborhoods still interpolate between measured directions: thin
structures and visibility boundaries can refute a correct pose. Temporal
persistence does not remove that limitation and never certifies accuracy.
Missing returns / unsupported directions are unknown, never free space.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdmap_common.pcd_io import read_pcd, xyz  # noqa: E402
from ray_consistency import RayEvidence, _finite_points, _sample  # noqa: E402

SCHEMA = 'stop_go_raw_visibility_v1'
DEFAULT_FRAMES = 5


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for piece in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(piece)
    return digest.hexdigest()


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _resolve(path, base):
    value = Path(path).expanduser()
    return (value if value.is_absolute() else Path(base) / value).resolve()


def _frame_masks(evidence, q):
    """Exact original RayEvidence neighborhood mathematics, retaining row masks."""
    count = len(q)
    support = np.zeros(count, dtype=bool)
    contradiction = np.zeros(count, dtype=bool)
    excess = np.zeros(count, dtype=float)
    if evidence.tree is None or evidence.radius <= 0 or not count:
        return support, contradiction, excess
    ranges = np.linalg.norm(q, axis=1)
    directions = q / ranges[:, None]
    distances, indices = evidence.tree.query(
        directions, k=evidence.neighbors, workers=1,
        distance_upper_bound=np.nextafter(evidence.radius, np.inf))
    eligible = np.isfinite(distances[:, -1]) & (distances[:, -1] <= evidence.radius)
    if not eligible.any():
        return support, contradiction, excess
    ids = np.flatnonzero(eligible)
    distances, indices = distances[eligible], indices[eligible]
    directions, ranges = directions[eligible], ranges[eligible]
    neighbors = evidence.directions[indices]
    azimuth = np.arctan2(directions[:, 1], directions[:, 0])
    elevation = np.arcsin(np.clip(directions[:, 2], -1., 1.))
    da = (np.arctan2(neighbors[:, :, 1], neighbors[:, :, 0]) - azimuth[:, None] + np.pi) % (2 * np.pi) - np.pi
    de = np.arcsin(np.clip(neighbors[:, :, 2], -1., 1.)) - elevation[:, None]
    angles = np.sort(np.arctan2(de, da), axis=1)
    gaps = np.diff(np.column_stack((angles, angles[:, 0] + 2 * np.pi)), axis=1)
    enclosing = np.max(gaps, axis=1) < np.pi - 1e-6
    minimum = np.min(evidence.ranges[indices], axis=1)
    margin = evidence.radial_margin + minimum * distances[:, -1]
    support[ids] = enclosing
    excess[ids] = minimum - ranges - margin
    contradiction[ids] = enclosing & (excess[ids] > 0.)
    return support, contradiction, excess


class TemporalRayEvidence:
    """RayEvidence-compatible target evidence with a fixed geometry source cloud.

    ``points`` is always geometry_points, never a concatenation of raw frames.
    All frame votes use exactly the same source sample and source transform.
    Windows and frame identities must be unique; insufficient inputs fail closed.
    """
    def __init__(self, geometry_points, raw_frames, *, frame_windows, frame_digests,
                 minimum_windows=3, minimum_fraction=.6, frame_metadata=None,
                 maximum_source_points=20000, audit=None, mask_provider=None):
        if int(minimum_windows) != minimum_windows or minimum_windows < 3:
            raise ValueError('temporal visibility requires at least three distinct windows')
        if not np.isfinite(minimum_fraction) or not .5 < minimum_fraction <= 1:
            raise ValueError('temporal visibility fraction must be a strict majority')
        if int(maximum_source_points) != maximum_source_points or maximum_source_points < 1:
            raise ValueError('invalid source sample limit')
        frames, windows, digests = list(raw_frames), list(frame_windows), list(frame_digests)
        if not (len(frames) == len(windows) == len(digests)) or len(frames) < minimum_windows:
            raise ValueError('insufficient distinct visibility frames/windows')
        if len(set(windows)) != len(windows) or len(set(digests)) != len(digests):
            raise ValueError('duplicate visibility frame or receipt window')
        if any(not _sha(value) for value in digests):
            raise ValueError('invalid raw frame digest')
        self.points = _finite_points(geometry_points)
        self.raw_frames = [_finite_points(frame) for frame in frames]
        self.frame_windows = windows
        self.frame_digests = digests
        self.minimum_windows = int(minimum_windows)
        self.minimum_fraction = float(minimum_fraction)
        self.required_votes = max(self.minimum_windows, math.ceil(self.minimum_fraction * len(frames)))
        self.maximum_source_points = int(maximum_source_points)
        self.frame_metadata = list(frame_metadata or [{} for _ in frames])
        if len(self.frame_metadata) != len(frames):
            raise ValueError('visibility frame metadata count differs')
        self.audit = dict(audit or {}, method='temporal_raw_frame_ray_evidence',
                          frame_count=len(frames), required_distinct_window_votes=self.required_votes,
                          minimum_windows=self.minimum_windows, minimum_fraction=self.minimum_fraction,
                          source_points='filtered geometry station cloud',
                          angular_interpolation_assumption=True,
                          geometric_accuracy_certified=False)
        self._rays = [RayEvidence(frame, maximum_source_points=self.maximum_source_points)
                      for frame in self.raw_frames]
        self.set_mask_provider(mask_provider)

    def set_mask_provider(self, provider):
        """Explicitly attach an optional mask backend; None preserves CPU logic."""
        if provider is not None and not callable(getattr(provider, 'frame_masks', None)):
            raise TypeError('mask provider must expose frame_masks(evidence, q)')
        self._mask_provider = provider
        return self

    def frame_masks(self, evidence, q):
        """Shared by temporal votes and final-surface angular visibility checks."""
        provider = getattr(self, '_mask_provider', None)
        return (_frame_masks(evidence, q) if provider is None
                else provider.frame_masks(evidence, q))

    def check(self, sourcepoints, transform, *, maximum_fraction=.05,
              minimum_support=200, minimum_contradictions=20):
        # Original implementation validates all arguments and the rigid transform.
        options = dict(maximum_fraction=maximum_fraction, minimum_support=minimum_support,
                       minimum_contradictions=minimum_contradictions)
        source = _finite_points(sourcepoints)
        source = _sample(source, self.maximum_source_points) if len(source) else source
        transform = np.asarray(transform, dtype=float)
        provider = getattr(self, '_mask_provider', None)
        # GPU mode retains the original options/SE(3) checks without a redundant
        # full CPU nearest-neighbor pass. The default CPU path is unchanged.
        first_result = self._rays[0].check(
            source if provider is None else np.empty((0, 3)), transform, **options)
        q = _finite_points(source @ transform[:3, :3].T + transform[:3, 3])
        support_votes = np.zeros(len(q), dtype=np.uint16)
        conflict_votes = np.zeros(len(q), dtype=np.uint16)
        excess_samples = []
        frame_results = []
        for index, evidence in enumerate(self._rays):
            support, conflict, excess = self.frame_masks(evidence, q)
            # First-frame assertion covers validation and exact sampling semantics;
            # tests compare every mask against the unchanged original implementation.
            if index == 0 and provider is None:
                assert int(support.sum()) == first_result['supported']
                assert int(conflict.sum()) == first_result['contradictions']
            support_votes += support
            conflict_votes += conflict
            excess_samples.append(np.where(conflict, excess, 0.))
            count, contradictions = int(support.sum()), int(conflict.sum())
            frame_results.append({**self.frame_metadata[index],
                'receipt_window': self.frame_windows[index], 'raw_frame_digest': self.frame_digests[index],
                'points': len(q), 'target_points': len(evidence.points), 'supported': count,
                'contradictions': contradictions, 'unknown_points': len(q) - count,
                'fraction': contradictions / count if count else None,
                'radius_deg': float(np.degrees(2 * np.arcsin(min(1., evidence.radius / 2)))),
                'status': 'unknown' if count < minimum_support else 'observed_neighborhoods',
                'excess_p95_m': float(np.quantile(excess[conflict], .95)) if contradictions else None})
        supported = support_votes >= self.required_votes
        conflicting = supported & (conflict_votes >= self.required_votes)
        count, contradictions = int(supported.sum()), int(conflicting.sum())
        fraction = contradictions / count if count else None
        rejected = count >= minimum_support and contradictions >= minimum_contradictions and fraction > maximum_fraction
        # Summarize only frame excesses belonging to persistent contradictions.
        values = [excess[(excess > 0) & conflicting] for excess in excess_samples]
        values = np.concatenate(values) if values else np.empty(0)
        result = {
            'method': 'temporal_raw_frame_ray_evidence', 'points': len(q),
            'target_points': len(self.points), 'supported': count, 'contradictions': contradictions,
            'coverage': count / len(q) if len(q) else 0., 'fraction': fraction,
            'all_point_fraction': contradictions / len(q) if len(q) else 0.,
            'excess_p95_m': float(np.quantile(values, .95)) if len(values) else None,
            'status': 'unknown' if count < minimum_support else ('contradicted' if rejected else 'no_contradiction_detected'),
            'rejected': bool(rejected), 'minimum_support': minimum_support,
            'minimum_contradictions': minimum_contradictions, 'maximum_fraction': maximum_fraction,
            'frame_count': len(self._rays), 'required_distinct_window_votes': self.required_votes,
            'minimum_windows': self.minimum_windows, 'minimum_fraction': self.minimum_fraction,
            'uses_unobserved_free_space': False, 'angular_interpolation_assumption': True,
            'geometric_accuracy_certified': False, 'frames': frame_results,
            'audit': self.audit,
            'limitations': 'Temporal persistence does not eliminate thin-structure or visibility-boundary angular interpolation errors.',
        }
        if count < minimum_support:
            result['unknown_reason'] = 'insufficient_persistent_angular_support'
        return result


def load_station_visibility(station, *, session, base_dir=None):
    """Load and validate a hardware station's raw sidecar. Never legacy-fallback."""
    base_dir = Path(base_dir or '.')
    reference = station.get('visibility')
    if not isinstance(reference, dict) or not _sha(reference.get('sha256')):
        raise ValueError('missing verified station visibility sidecar')
    path = _resolve(reference['manifest'], base_dir)
    if sha256_file(path) != reference['sha256']:
        raise ValueError('visibility manifest SHA mismatch')
    data = json.loads(path.read_text())
    identity = {'session': session, 'station_id': station['station_id'],
                'physical_station_id': station['physical_station_id']}
    if data.get('schema') != SCHEMA or data.get('identity') != identity:
        raise ValueError('visibility schema or station identity mismatch')
    cloud = _resolve(station['cloud'], base_dir)
    if not _sha(station.get('cloud_sha256')) or sha256_file(cloud) != station['cloud_sha256']:
        raise ValueError('station geometry SHA mismatch')
    if data.get('geometry_sha256') != station['cloud_sha256']:
        raise ValueError('visibility belongs to different geometry')
    provenance = station['source_provenance']
    if not _sha(provenance.get('bag_content_sha256')):
        raise ValueError('missing source bag content digest')
    if data.get('source_provenance_sha256') != object_sha256(provenance):
        raise ValueError('visibility source provenance mismatch')
    if data.get('bag_content_sha256') != provenance.get('bag_content_sha256'):
        raise ValueError('visibility source bag mismatch')
    frames = data.get('frames', [])
    if data.get('frame_count') != DEFAULT_FRAMES or len(frames) != DEFAULT_FRAMES:
        raise ValueError('visibility requires five distributed raw frames')
    window_ns = data.get('receipt_window_ns')
    if not isinstance(window_ns, int) or isinstance(window_ns, bool) or window_ns < 1:
        raise ValueError('invalid visibility receipt window')
    first, last = data['selected_receipt_interval_ns']
    if not all(isinstance(value, int) for value in (first, last)) or last < first:
        raise ValueError('invalid visibility receipt interval')
    lower, upper = data['range_filter_m']
    if not np.isfinite([lower, upper]).all() or not 0 <= lower < upper:
        raise ValueError('invalid visibility range filter')
    raw_frames, windows, digests, receipts, paths = [], [], [], [], set()
    allowed_digests = set(provenance['pointcloud_frame_sha256'])
    for frame in frames:
        receipt = frame['receipt_ns']
        if not isinstance(receipt, int) or not first <= receipt <= last:
            raise ValueError('invalid visibility frame receipt time')
        window = (receipt - first) // window_ns
        if frame.get('receipt_window') != window:
            raise ValueError('visibility receipt window mismatch')
        if frame.get('raw_frame_digest') not in allowed_digests or not _sha(frame.get('serialized_payload_sha256')):
            raise ValueError('visibility raw frame provenance mismatch')
        if (not isinstance(data.get('frame_id'), str) or not data['frame_id'] or
                frame.get('frame_id') != data['frame_id'] or
                not isinstance(frame.get('header_stamp_ns'), int)):
            raise ValueError('visibility frame identity/header mismatch')
        frame_path = (path.parent / frame['file']).resolve()
        if not frame_path.is_relative_to(path.parent) or frame_path in paths:
            raise ValueError('unsafe or duplicate visibility frame file')
        paths.add(frame_path)
        if not _sha(frame.get('sha256')) or sha256_file(frame_path) != frame['sha256']:
            raise ValueError('visibility raw frame file SHA mismatch')
        points = np.load(frame_path, allow_pickle=False)
        if points.dtype.kind != 'f' or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('invalid unvoxelized visibility XYZ array')
        distance = np.linalg.norm(points, axis=1)
        if len(points) != frame.get('valid_xyz_points') or np.any((distance <= 1e-6) | (distance < lower) | (distance > upper)):
            raise ValueError('visibility point range/count mismatch')
        raw_frames.append(points)
        windows.append(window); digests.append(frame['raw_frame_digest']); receipts.append(receipt)
    if receipts != sorted(receipts) or len(set(receipts)) != len(receipts):
        raise ValueError('duplicate or unordered visibility receipt timestamps')
    _, geometry = read_pcd(cloud, mmap=True)
    return TemporalRayEvidence(xyz(geometry), raw_frames, frame_windows=windows, frame_digests=digests,
        frame_metadata=frames, audit={'manifest': str(path), 'sha256': reference['sha256'],
                                     'identity': identity, 'geometry_sha256': station['cloud_sha256'],
                                     'source_provenance_sha256': data['source_provenance_sha256']})


@contextmanager
def _reader_uri(record):
    from bag_reader_compat import reader_uri
    with reader_uri(record) as uri:
        yield uri


def export_station_visibility(record, station, output_dir, *, session=None,
                              window_seconds=.5, minimum_range=1.5, maximum_range=100.):
    """Extract five verified, unvoxelized frames without rebuilding geometry.

    ``record`` is a completed import-report bag row (processing+provenance).
    Selection uses nearest receipt times to five evenly spaced targets within
    the geometry import's actual retained interval. Duplicate windows fail closed.
    """
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from import_vehicle_bags import pointcloud_array, pointcloud_frame_digest, verify_source_unchanged

    session = session or record['session']
    if (record['station_id'] != station['station_id'] or record['session'] != session or
            record['physical_station_id'] != station['physical_station_id'] or
            object_sha256(record['source_provenance']) != object_sha256(station['source_provenance'])):
        raise ValueError('station and import source identity/provenance differ')
    if sha256_file(station['cloud']) != station['cloud_sha256']:
        raise ValueError('cannot attach visibility to changed geometry')
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError('invalid visibility receipt window')
    window_ns = round(window_seconds * 1e9)
    if window_ns < 1:
        raise ValueError('invalid visibility receipt window')
    if not np.isfinite([minimum_range, maximum_range]).all() or not 0 <= minimum_range < maximum_range:
        raise ValueError('invalid visibility range limits')
    detail = record['processing']
    first, last = int(detail['first_kept_time_ns']), int(detail['last_kept_time_ns'])
    if (last - first) // window_ns + 1 < DEFAULT_FRAMES:
        raise ValueError('visibility requires five distinct receipt time windows')
    verify_source_unchanged(record)
    for entry in record['source_provenance']['storage_files_sha256']:
        if sha256_file(Path(record['bag']) / entry['name']) != entry['sha256']:
            raise ValueError('visibility source bag SHA mismatch')
    targets = [first + (last - first) * index // (DEFAULT_FRAMES - 1) for index in range(DEFAULT_FRAMES)]
    selected = [None] * DEFAULT_FRAMES
    best = [None] * DEFAULT_FRAMES
    allowed = set(record['source_provenance']['pointcloud_frame_sha256'])
    with _reader_uri(record) as uri:
        reader = rosbag2_py.SequentialCompressionReader() if record.get('compression_format') else rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id=record['storage_id']),
                    rosbag2_py.ConverterOptions('cdr', 'cdr'))
        previous = None
        while reader.has_next():
            topic, payload, receipt = reader.read_next()
            if topic != record['lidar_topic']:
                continue
            if previous is not None and receipt < previous:
                raise ValueError('visibility receipt timestamps regress')
            previous = receipt
            if not first <= receipt <= last:
                continue
            wins = [index for index, target in enumerate(targets)
                    if best[index] is None or abs(receipt - target) < best[index]]
            if not wins:
                continue
            message = deserialize_message(payload, PointCloud2)
            if message.header.frame_id != detail['frame_id']:
                raise ValueError('visibility sensor frame differs from geometry import')
            digest = pointcloud_frame_digest(message)
            if digest not in allowed:
                raise ValueError('visibility frame digest differs from original import')
            array = pointcloud_array(message)
            points = np.column_stack([array[name] for name in ('x', 'y', 'z')]).astype(np.float64)
            distance = np.linalg.norm(points, axis=1)
            valid = np.isfinite(points).all(axis=1) & np.isfinite(distance)
            valid &= (distance > 1e-6) & (distance >= minimum_range) & (distance <= maximum_range)
            points = points[valid]
            metadata = {'receipt_ns': int(receipt), 'receipt_window': (receipt - first) // window_ns,
                        'header_stamp_ns': int(message.header.stamp.sec) * 10**9 + int(message.header.stamp.nanosec),
                        'frame_id': message.header.frame_id, 'raw_frame_digest': digest,
                        'serialized_payload_sha256': hashlib.sha256(payload).hexdigest(),
                        'raw_points': len(array), 'valid_xyz_points': len(points)}
            for index in wins:
                selected[index] = (points, metadata)
                best[index] = abs(receipt - targets[index])
        del reader
    verify_source_unchanged(record)
    if any(value is None for value in selected):
        raise ValueError('missing selected raw visibility frame')
    if (len({value[1]['receipt_window'] for value in selected}) != DEFAULT_FRAMES or
            len({value[1]['raw_frame_digest'] for value in selected}) != DEFAULT_FRAMES):
        raise ValueError('duplicate selected visibility frame/window')
    output = Path(output_dir).resolve()
    if output.is_relative_to(Path(record['bag']).resolve()):
        raise ValueError('visibility output must be outside source bag')
    output.mkdir(parents=True, exist_ok=False)
    frames = []
    for index, (points, metadata) in enumerate(selected):
        path = output / f'frame_{index:02d}.npy'
        np.save(path, points, allow_pickle=False)
        frames.append(dict(metadata, file=path.name, sha256=sha256_file(path)))
    manifest = {'schema': SCHEMA, 'identity': {'session': session, 'station_id': station['station_id'],
                  'physical_station_id': station['physical_station_id']},
                'geometry_sha256': station['cloud_sha256'],
                'source_provenance_sha256': object_sha256(station['source_provenance']),
                'bag_content_sha256': station['source_provenance']['bag_content_sha256'],
                'frame_count': DEFAULT_FRAMES, 'receipt_window_ns': window_ns,
                'frame_id': detail['frame_id'],
                'selected_receipt_interval_ns': [first, last],
                'range_filter_m': [minimum_range, maximum_range],
                'coordinate_frame': 'unvoxelized raw XYZ in native station LiDAR frame',
                'selection': 'nearest receipt to five uniformly spaced targets in retained interval',
                'frames': frames, 'uses_unobserved_free_space': False,
                'limitations': 'Raw returns still use angular neighborhood interpolation; not exact beam free space.'}
    path = output / 'visibility.json'
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    reference = {'manifest': str(path), 'sha256': sha256_file(path)}
    # Self-validate written bytes before publishing the station reference.
    load_station_visibility(dict(station, visibility=reference), session=session)
    return reference


def augment_station_manifest(station_manifest, import_report, output_dir, *, window_seconds=.5,
                             minimum_range=1.5, maximum_range=100.):
    """Write a new visibility-bound station manifest, leaving geometry untouched."""
    source = Path(station_manifest).resolve()
    report_path = Path(import_report).resolve()
    data, report = json.loads(source.read_text()), json.loads(report_path.read_text())
    if report.get('status') != 'complete':
        raise ValueError('visibility augmentation requires a completed import report')
    session = data['session']
    records = {(row['session'], row['station_id']): row for row in report['bags']}
    output = Path(output_dir).resolve()
    if any(output.is_relative_to(Path(row['bag']).resolve()) for row in records.values()):
        raise ValueError('visibility output must be outside input bags')
    output.mkdir(parents=True, exist_ok=False)
    for station in data['stations']:
        station['cloud'] = str(_resolve(station['cloud'], source.parent))
        record = records[(session, station['station_id'])]
        station['visibility'] = export_station_visibility(record, station,
            output / 'visibility' / station['station_id'], session=session,
            window_seconds=window_seconds, minimum_range=minimum_range, maximum_range=maximum_range)
    data['visibility_required'] = True
    data['visibility_augmentation'] = {'source_manifest': str(source), 'source_manifest_sha256': sha256_file(source),
        'import_report': str(report_path), 'import_report_sha256': sha256_file(report_path),
        'geometry_rebuilt': False, 'registration_cache_reused': False}
    destination = output / 'station_clouds.json'
    destination.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description='Attach verified raw visibility to existing station geometry; no registration or cache reuse.')
    parser.add_argument('--station-manifest', type=Path, required=True)
    parser.add_argument('--import-report', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--window-seconds', type=float, default=.5)
    parser.add_argument('--minimum-range', type=float, default=1.5)
    parser.add_argument('--maximum-range', type=float, default=100.)
    args = parser.parse_args(argv)
    try:
        path = augment_station_manifest(args.station_manifest, args.import_report, args.output_dir,
            window_seconds=args.window_seconds, minimum_range=args.minimum_range, maximum_range=args.maximum_range)
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.exit(1, f'Visibility augmentation failed: {error}\n')
    print(path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
