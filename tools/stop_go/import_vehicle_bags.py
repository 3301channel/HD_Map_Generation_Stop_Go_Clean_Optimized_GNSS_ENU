#!/usr/bin/env python3
"""Import one stationary, fixed-heading ROS 2 bag per vehicle stop.

No motion, pan-axis or simulated calibration is inferred. Voxel centroids retain
geometry provenance; separately verified raw XYZ frames retain visibility
evidence. Raw ring/timestamp/feature stay in the source bags.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import closing
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdmap_common.pcd_io import make_structured, write_pcd  # noqa: E402
from road_network import load_network, validate_assignment  # noqa: E402


def natural_key(text):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', str(text))]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def pointcloud_frame_digest(message):
    """Identity of recorded payload, excluding mutable ROS header/time stamps.

    Point timestamps inside the payload remain part of its identity. Repacking
    the same messages into another bag or editing the ROS header does not make
    independently acquired validation evidence.
    """
    layout = {'width': message.width, 'height': message.height,
              'point_step': message.point_step, 'row_step': message.row_step,
              'is_bigendian': message.is_bigendian,
              'fields': [(f.name, f.offset, f.datatype, f.count) for f in message.fields]}
    digest = hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(',', ':')).encode())
    digest.update(message.data)
    return digest.hexdigest()


def safe_name(value, label):
    value = str(value)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError(f'{label} must use ASCII letters, digits, _, - or .: {value!r}')
    return value


def read_metadata(path):
    path = Path(path).expanduser().resolve()
    metadata_path = path / 'metadata.yaml'
    if not metadata_path.is_file():
        raise ValueError(f'{path}: not a ROS 2 bag directory (missing metadata.yaml)')
    metadata = yaml.safe_load(metadata_path.read_text())
    info = metadata['rosbag2_bagfile_information']
    storage = info.get('storage_identifier')
    if storage not in {'sqlite3', 'mcap'}:
        raise ValueError(f'{path}: unsupported storage_identifier {storage!r}')
    files = info.get('relative_file_paths') or []
    if not files:
        raise ValueError(f'{path}: bag metadata lists no storage files')
    for name in files:
        file_path = (path / name).resolve()
        if not file_path.is_relative_to(path) or not file_path.is_file():
            raise ValueError(f'{path}: missing or out-of-directory storage file {name!r}')
    snapshot = {}
    for name in ['metadata.yaml', *files]:
        stat = (path / name).stat()
        snapshot[name] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    return {'bag': str(path), 'storage_id': storage,
            'source_file_snapshot': snapshot,
            'compression_format': info.get('compression_format') or '',
            'compression_mode': info.get('compression_mode') or '',
            'start_time_ns': int(info['starting_time']['nanoseconds_since_epoch']),
            'duration_ns': int(info['duration']['nanoseconds']),
            'storage_files': files,
            'metadata_message_count': int(info.get('message_count', 0)),
            'metadata_topics': info.get('topics_with_message_count', [])}


def read_capture_manifest(path):
    """Bind metadata labels to the exact bytes used to discover the capture."""
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: capture manifest must be an object')
    return payload, {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


def _resolve_road_network(manifest, source, road_network):
    bindings = []
    network = audit = None
    if source is not None and 'road_network' in source:
        reference = source['road_network']
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError('manifest road_network must be a nonempty file path')
        path = Path(reference).expanduser()
        if not path.is_absolute():
            path = Path(manifest).expanduser().resolve().parent / path
        network, audit = load_network(path)
        bindings.append(audit)
    if road_network is not None:
        if not str(road_network).strip():
            raise ValueError('--road-network must be a nonempty file path')
        explicit_network, explicit_audit = load_network(road_network)
        if audit is not None and audit['sha256'] != explicit_audit['sha256']:
            raise ValueError('manifest road_network and --road-network must have identical content')
        network, audit = explicit_network, explicit_audit
        bindings.append(audit)
    return network, audit, bindings


def resolve_road_network(manifest=None, road_network=None):
    """Resolve optional capture/CLI networks; an explicit frozen copy takes precedence.

    If both references are present they must contain exactly the same bytes.
    Returned SHA-256 identifies bytes consumed by ``load_network``, not a later read.
    """
    source = read_capture_manifest(manifest)[0] if manifest is not None else None
    network, audit, _ = _resolve_road_network(manifest, source, road_network)
    return network, audit


def verify_capture_inputs(context):
    """Reject changed capture labels or network requirements before claiming success."""
    bindings = [context['manifest']] if context.get('manifest') else []
    bindings.extend(context.get('network_bindings', []))
    for binding in bindings:
        if sha256_file(binding['path']) != binding['sha256']:
            raise ValueError(f'capture metadata changed during processing: {binding["path"]}')


def discover_bags(bag_root=None, manifest=None, lidar_topic='/rslidar_points',
                  road_network=None, *, with_context=False):
    """Return ordered, validated station records, without opening point clouds.

    Coverage assignments are operator declarations, never inferred from names.
    Completeness is a separate audit so partial inventories remain inspectable.
    ``with_context`` also returns exact-byte source bindings for pipeline callers.
    """
    records = []
    source = manifest_audit = None
    if manifest is not None:
        manifest = Path(manifest).expanduser().resolve()
        source, manifest_audit = read_capture_manifest(manifest)
    network, network_audit, network_bindings = _resolve_road_network(manifest, source, road_network)
    context = {'manifest': manifest_audit, 'road_network': network_audit,
               'network': network, 'network_bindings': network_bindings}
    if source is not None:
        entries = source.get('bags')
        if not isinstance(entries, list) or not entries:
            raise ValueError(f'{manifest}: expected a nonempty "bags" list')
        for entry in entries:
            path = Path(entry['bag']).expanduser()
            if not path.is_absolute():
                path = manifest.parent / path
            record = read_metadata(path)
            record.update({key: entry[key] for key in (
                'session', 'station_id', 'physical_station_id', 'lidar_topic', 'coverage') if key in entry})
            record.setdefault('session', 'run01')
            if 'station_id' not in record:
                raise ValueError(f'{manifest}: every entry requires station_id')
            records.append(record)
    else:
        if bag_root is None:
            raise ValueError('provide bag_root or --manifest')
        root = Path(bag_root).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f'{root}: bag root does not exist')
        if (root / 'metadata.yaml').is_file():
            candidates = [root]
        else:
            candidates = sorted({p.parent.resolve() for p in root.rglob('metadata.yaml')},
                                key=lambda path: natural_key(str(path)))
        if not candidates:
            raise ValueError(f'{root}: no ROS 2 bags (metadata.yaml) found')
        # A split bag is a single directory regardless of how many files it contains.
        for path in candidates:
            if any(parent in candidates for parent in path.parents):
                raise ValueError(f'{path}: nested bag directories are ambiguous')
            record = read_metadata(path)
            relative = path.relative_to(root)
            record['session'] = relative.parts[0] if len(relative.parts) >= 2 else 'run01'
            records.append(record)
        grouped = OrderedDict()
        for record in records:
            grouped.setdefault(record['session'], []).append(record)
        records = []
        for session in sorted(grouped, key=natural_key):
            ordered = sorted(grouped[session], key=lambda item: (
                item['start_time_ns'], natural_key(item['bag'])))
            for index, record in enumerate(ordered):
                record['station_id'] = f'S{index:04d}'
                records.append(record)
    seen_paths = set()
    seen_stations = set()
    for record in records:
        record['session'] = safe_name(record['session'], 'session')
        record['station_id'] = safe_name(record['station_id'], 'station_id')
        key = (record['session'], record['station_id'])
        if record['bag'] in seen_paths:
            raise ValueError(f'duplicate bag: {record["bag"]}')
        if key in seen_stations:
            raise ValueError(f'duplicate station within session: {key}')
        seen_paths.add(record['bag']); seen_stations.add(key)
        record.setdefault('physical_station_id', '/'.join(key))
        if not isinstance(record['physical_station_id'], str) or not record['physical_station_id']:
            raise ValueError(f'{key}: physical_station_id must be a nonempty string')
        record.setdefault('lidar_topic', lidar_topic)
        matching = [item for item in record['metadata_topics']
                    if item['topic_metadata']['name'] == record['lidar_topic']]
        if len(matching) != 1 or matching[0]['topic_metadata']['type'] != 'sensor_msgs/msg/PointCloud2':
            raise ValueError(f'{record["bag"]}: missing PointCloud2 topic {record["lidar_topic"]!r}')
        if int(matching[0]['message_count']) <= 0:
            raise ValueError(f'{record["bag"]}: LiDAR topic contains no messages')
        if network is not None:
            try:
                validate_assignment(network, record.get('coverage'))
            except ValueError as error:
                raise ValueError(f'{"/".join(key)}: {error}') from error
        elif 'coverage' in record:
            raise ValueError(f'{"/".join(key)}: coverage requires a declared road_network')
    verify_capture_inputs(context)
    return (records, context) if with_context else records


def verify_source_unchanged(record):
    for name, expected in record['source_file_snapshot'].items():
        stat = (Path(record['bag']) / name).stat()
        if {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns} != expected:
            raise ValueError(f'{record["bag"]}: source file changed during import: {name}; '
                             'finish recording before building the map')


def pointcloud_array(message):
    """Read offsets, byte order and padded organized rows without repacking fields."""
    scalar_types = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4',
                    7: 'f4', 8: 'f8'}
    names, formats, offsets = [], [], []
    endian = '>' if message.is_bigendian else '<'
    for field in message.fields:
        if field.name in names or field.datatype not in scalar_types or field.count < 1:
            raise ValueError(f'invalid/duplicate PointField {field.name!r}')
        scalar = np.dtype(endian + scalar_types[field.datatype])
        if field.offset < 0 or field.offset + scalar.itemsize * field.count > message.point_step:
            raise ValueError(f'PointField {field.name!r} exceeds point_step')
        names.append(field.name); offsets.append(field.offset)
        formats.append(scalar if field.count == 1 else (scalar, (field.count,)))
    if not {'x', 'y', 'z'}.issubset(names):
        raise ValueError('PointCloud2 lacks x/y/z fields')
    for field in message.fields:
        if field.name in {'x', 'y', 'z', 'intensity', 'ring', 'timestamp', 'feature'} and field.count != 1:
            raise ValueError(f'{field.name}: only scalar fields are supported')
    if message.point_step <= 0 or message.row_step < message.width * message.point_step:
        raise ValueError('invalid PointCloud2 point_step/row_step')
    if len(message.data) < message.height * message.row_step:
        raise ValueError('PointCloud2 data is shorter than height * row_step')
    dtype = np.dtype({'names': names, 'formats': formats, 'offsets': offsets,
                      'itemsize': message.point_step})
    return np.ndarray((message.height, message.width), dtype=dtype, buffer=message.data,
                      strides=(message.row_step, message.point_step)).reshape(-1)


def packed_keys(points, voxel):
    keys = np.floor(points / voxel).astype(np.int64) + (1 << 20)
    if np.any(keys < 0) or np.any(keys >= (1 << 21)):
        raise ValueError('voxel coordinate exceeds supported range')
    keys = keys.astype(np.uint64)
    return (keys[:, 0] << np.uint64(42)) | (keys[:, 1] << np.uint64(21)) | keys[:, 2]


def reduce_sums(keys, sums, counts):
    if not len(keys):
        return keys, sums, counts
    order = np.argsort(keys)
    keys = keys[order]
    starts = np.r_[0, 1 + np.flatnonzero(keys[1:] != keys[:-1])]
    return (keys[starts], np.add.reduceat(sums[order], starts, axis=0),
            np.add.reduceat(counts[order], starts))


def merge_aggregates(pieces):
    return reduce_sums(np.concatenate([part[0] for part in pieces]),
                       np.concatenate([part[1] for part in pieces]),
                       np.concatenate([part[2] for part in pieces]))


def import_bag(record, args):
    from bag_reader_compat import reader_uri
    with reader_uri(record) as uri:
        from stationary_import import import_with_stationary_audit
        return import_with_stationary_audit(record, args, uri, _import_bag)


def _import_bag(record, args, reader_uri):
    # Delay ROS imports so inventory/discovery and unit-level parsing work offline.
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    verify_source_unchanged(record)
    storage_hashes = [{'name': name, 'sha256': sha256_file(Path(record['bag']) / name)}
                      for name in record['storage_files']]
    provenance = {
        'schema_version': 1, 'bag': record['bag'],
        'storage_files_sha256': storage_hashes,
        'bag_content_sha256': hashlib.sha256(
            '\n'.join(sorted(item['sha256'] for item in storage_hashes)).encode()).hexdigest(),
        'frame_hash_scope': 'all_lidar_messages_before_trimming',
        'pointcloud_frame_sha256': [], 'lidar_message_count': 0,
    }
    frame_hashes = set()
    if record.get('compression_format'):
        reader = rosbag2_py.SequentialCompressionReader()
    else:
        reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=reader_uri, storage_id=record['storage_id']),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {item.name: item.type for item in reader.get_all_topics_and_types()}
    if types.get(record['lidar_topic']) != 'sensor_msgs/msg/PointCloud2':
        raise ValueError(f'{record["bag"]}: requested topic is not PointCloud2')
    start = record['start_time_ns'] + round(args.trim_start * 1e9)
    end = record['start_time_ns'] + record['duration_ns'] - round(args.trim_end * 1e9)
    if args.maximum_duration > 0:
        end = min(end, start + round(args.maximum_duration * 1e9))
    interval = round(args.temporal_window * 1e9)
    if end < start:
        raise ValueError(f'{record["bag"]}: trim interval removes the entire bag')
    all_fine = None
    window_pieces, window_support = [], []
    support_keys = np.empty(0, dtype=np.uint64)
    support_counts = np.empty(0, dtype=np.uint32)
    previous_time = first_time = last_time = None
    active_window = None
    fields_report = None
    frame_id = None
    messages = total_messages = raw_points = usable_points = 0
    invalid_points = zero_points = out_of_range_points = nonfinite_intensity = 0
    timestamp_nonfinite = timestamp_count = 0
    timestamp_min = timestamp_max = None
    rings, features = Counter(), Counter()

    def flush_window():
        nonlocal all_fine, support_keys, support_counts
        if window_pieces:
            current = merge_aggregates(window_pieces)
            all_fine = current if all_fine is None else merge_aggregates([all_fine, current])
            window_pieces.clear()
        if window_support:
            current = np.unique(np.concatenate(window_support))
            combined = np.concatenate([support_keys, current])
            counts = np.concatenate([support_counts, np.ones(len(current), dtype=np.uint32)])
            order = np.argsort(combined)
            combined = combined[order]
            begins = np.r_[0, 1 + np.flatnonzero(combined[1:] != combined[:-1])]
            support_keys = combined[begins]
            support_counts = np.add.reduceat(counts[order], begins)
            window_support.clear()

    while reader.has_next():
        topic, serialized, bag_time = reader.read_next()
        if topic != record['lidar_topic']:
            continue
        total_messages += 1
        if previous_time is not None and bag_time < previous_time:
            raise ValueError(f'{record["bag"]}: bag receipt timestamps regress')
        previous_time = bag_time
        message = deserialize_message(serialized, PointCloud2)
        frame_hashes.add(pointcloud_frame_digest(message))
        if bag_time < start or bag_time > end:
            continue
        layout = {'point_step': message.point_step,
                  'is_bigendian': message.is_bigendian,
                  'fields': [{'name': f.name, 'offset': f.offset, 'datatype': f.datatype,
                              'count': f.count} for f in message.fields]}
        if fields_report is None:
            fields_report = layout
            frame_id = message.header.frame_id
        if fields_report != layout or message.header.frame_id != frame_id:
            raise ValueError(f'{record["bag"]}: field layout or frame_id changes within a station')
        names = {field.name: field for field in message.fields}
        if args.require_extended_fields:
            for name, datatype in [('ring', 4), ('timestamp', 8), ('feature', 2)]:
                if name not in names or names[name].datatype != datatype or names[name].count != 1:
                    raise ValueError(f'{record["bag"]}: expected {name} with PointField datatype {datatype}')
        points = pointcloud_array(message)
        raw_points += len(points); messages += 1
        for name, counter in [('ring', rings), ('feature', features)]:
            if name in points.dtype.names:
                values = np.asarray(points[name])
                if values.dtype.kind not in 'iu':
                    raise ValueError(f'{record["bag"]}: {name} must be an integer field')
                values, counts = np.unique(values, return_counts=True)
                counter.update({int(v): int(n) for v, n in zip(values, counts)})
        if 'timestamp' in points.dtype.names:
            values = np.asarray(points['timestamp'], dtype=np.float64)
            finite_time = values[np.isfinite(values)]
            timestamp_nonfinite += len(values) - len(finite_time)
            timestamp_count += len(values)
            if len(finite_time):
                lo, hi = float(finite_time.min()), float(finite_time.max())
                timestamp_min = lo if timestamp_min is None else min(lo, timestamp_min)
                timestamp_max = hi if timestamp_max is None else max(hi, timestamp_max)
        if first_time is None:
            first_time = bag_time
        last_time = bag_time
        window = (bag_time - first_time) // interval
        if active_window is not None and window != active_window:
            flush_window()
        active_window = window
        coordinates = np.column_stack([points[name] for name in ('x', 'y', 'z')]).astype(np.float64)
        intensity = (np.array(points['intensity'], dtype=np.float64, copy=True)
                     if 'intensity' in points.dtype.names else np.zeros(len(points)))
        bad_intensity = ~np.isfinite(intensity)
        nonfinite_intensity += int(np.count_nonzero(bad_intensity))
        intensity[bad_intensity] = 0.0
        finite = np.all(np.isfinite(coordinates), axis=1)
        invalid_points += int(np.count_nonzero(~finite))
        coordinates = coordinates[finite]; intensity = intensity[finite]
        distance = np.linalg.norm(coordinates, axis=1)
        zero = distance <= 1e-6
        zero_points += int(np.count_nonzero(zero))
        valid = (~zero) & (distance >= args.minimum_range) & (distance <= args.maximum_range)
        out_of_range_points += int(np.count_nonzero((~zero) & (~valid)))
        coordinates = coordinates[valid]; intensity = intensity[valid]
        usable_points += len(coordinates)
        if not len(coordinates):
            continue
        keys = packed_keys(coordinates, args.voxel_size)
        sums = np.column_stack([coordinates, intensity])
        window_pieces.append(reduce_sums(keys, sums, np.ones(len(keys), dtype=np.uint64)))
        # Every fine voxel must earn its own independent temporal votes. A
        # persistent neighbour in a larger support cell cannot lend its votes.
        window_support.append(np.unique(keys))
        # Also bound intermediate memory if many frames share a receipt timestamp.
        if len(window_pieces) >= 8:
            window_pieces[:] = [merge_aggregates(window_pieces)]
            window_support[:] = [np.unique(np.concatenate(window_support))]
    del reader
    verify_source_unchanged(record)
    flush_window()
    if all_fine is None or first_time is None:
        raise ValueError(f'{record["bag"]}: no usable LiDAR points after trimming/filtering')
    windows = int((last_time - first_time) // interval) + 1
    required = max(args.minimum_temporal_windows,
                   math.ceil(args.minimum_temporal_fraction * windows))
    if windows < args.minimum_temporal_windows:
        raise ValueError(f'{record["bag"]}: only {windows} temporal windows; '
                         f'requires {args.minimum_temporal_windows}')
    keys, sums, observations = all_fine
    values = sums / observations[:, None]
    indices = np.searchsorted(support_keys, keys)
    found = indices < len(support_keys)
    found[found] &= support_keys[indices[found]] == keys[found]
    support = np.zeros(len(keys), dtype=np.uint32)
    support[found] = support_counts[indices[found]]
    keep = support >= required
    if not np.any(keep):
        raise ValueError(f'{record["bag"]}: temporal support gate rejected every voxel '
                         f'(required {required}/{windows} windows)')
    cloud = make_structured({
        'x': values[keep, 0].astype('<f4'), 'y': values[keep, 1].astype('<f4'),
        'z': values[keep, 2].astype('<f4'), 'intensity': values[keep, 3].astype('<f4'),
        'observations': np.minimum(observations[keep], np.iinfo(np.uint32).max).astype('<u4'),
        'temporal_windows': support[keep].astype('<u4'),
    })
    provenance['pointcloud_frame_sha256'] = sorted(frame_hashes)
    provenance['lidar_message_count'] = total_messages
    return cloud, {
        'messages': messages, 'total_lidar_messages': total_messages,
        'raw_points': raw_points, 'usable_raw_points': usable_points,
        'invalid_xyz_points': invalid_points, 'zero_origin_points': zero_points,
        'out_of_range_points': out_of_range_points,
        'nonfinite_intensity_replaced_with_zero': nonfinite_intensity,
        'frame_id': frame_id, 'pointcloud_layout': fields_report,
        'has_extended_fields': {'ring', 'timestamp', 'feature'}.issubset(names),
        'point_timestamp': {'count': timestamp_count, 'nonfinite': timestamp_nonfinite,
                            'minimum': timestamp_min, 'maximum': timestamp_max},
        'ring_histogram': dict(sorted(rings.items())), 'feature_histogram': dict(sorted(features.items())),
        'time_basis': 'ROS 2 bag receipt time (nanoseconds), not per-point timestamp',
        'first_kept_time_ns': first_time, 'last_kept_time_ns': last_time,
        'temporal_windows': windows, 'required_temporal_windows': required,
        'temporal_support_method': 'distinct receipt-time windows per exact fine voxel',
        'effective_temporal_support_voxel_m': args.voxel_size,
        'source_provenance': provenance,
        'candidate_voxels': len(keys), 'temporal_rejected_voxels': int(np.count_nonzero(~keep)),
        'points': len(cloud),
    }


class ImportStationError(RuntimeError):
    def __init__(self, bag, error):
        self.bag = str(bag)
        super().__init__(f'{bag}: {error}')


def import_station(task):
    """One independent bag and its five-frame evidence; never return arrays."""
    index, original, args, session_output = task
    record = dict(original)
    print(f'Importing {record["session"]}/{record["station_id"]}: {record["bag"]}', flush=True)
    session_output = Path(session_output)
    session_output.mkdir(parents=True, exist_ok=True)
    cloud, detail = import_bag(record, args)
    cloud_path = write_pcd(session_output / f'{record["station_id"]}.pcd', cloud)
    points = len(cloud)
    del cloud
    record['processing'] = detail
    record['source_provenance'] = detail['source_provenance']
    station = {'station_id': record['station_id'],
               'physical_station_id': record['physical_station_id'],
               'cloud': str(cloud_path), 'points': points,
               'cloud_sha256': sha256_file(cloud_path),
               'source_provenance': detail['source_provenance'],
               'views': [{'view_id': 'V00', 'bag': record['bag'], **detail}]}
    if 'coverage' in record:
        station['coverage'] = dict(record['coverage'])
    from visibility_evidence import export_station_visibility
    station['visibility'] = export_station_visibility(
        record, station, session_output / 'visibility' / record['station_id'],
        session=record['session'], window_seconds=args.temporal_window,
        minimum_range=args.minimum_range, maximum_range=args.maximum_range)
    verify_source_unchanged(record)
    return index, record, station


def iter_imported_stations(tasks, workers):
    """Bound queued/running bags to workers, join children before propagating failure."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError('import-workers must be a positive integer')
    if workers == 1:
        for task in tasks:
            try:
                yield import_station(task)
            except Exception as error:
                raise ImportStationError(task[1]['bag'], error) from error
        return
    # Set before spawn imports NumPy/ROS; no inherited OpenMP state or CUDA.
    keys = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
    previous = {key: os.environ.get(key) for key in keys}
    pending = {}
    executor = None
    try:
        for key in keys:
            os.environ[key] = '1'
        executor = ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'))
        remaining = iter(tasks)
        def fill():
            while len(pending) < workers:
                task = next(remaining, None)
                if task is None:
                    break
                pending[executor.submit(import_station, task)] = task
        fill()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            results = []
            # Check every completed future before scheduling more work.
            for future in done:
                task = pending.pop(future)
                try:
                    results.append(future.result())
                except Exception as error:
                    raise ImportStationError(task[1]['bag'], error) from error
            for result in results:
                yield result
            fill()
    finally:
        for future in pending:
            future.cancel()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def validate_args(args):
    workers = getattr(args, 'import_workers', 1)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError('import-workers must be a positive integer')
    for name in ('voxel_size', 'maximum_range', 'temporal_support_voxel', 'temporal_window'):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if not 0 <= args.minimum_range < args.maximum_range:
        raise ValueError('require 0 <= minimum-range < maximum-range')
    if args.minimum_temporal_windows < 1 or not 0 <= args.minimum_temporal_fraction <= 1:
        raise ValueError('require minimum-temporal-windows >= 1 and temporal fraction in [0, 1]')
    if (not np.isfinite([args.trim_start, args.trim_end, args.maximum_duration]).all() or
            min(args.trim_start, args.trim_end, args.maximum_duration) < 0):
        raise ValueError('trim durations must be finite and nonnegative')
    if round(args.temporal_window * 1e9) < 1:
        raise ValueError('temporal-window must be at least one nanosecond')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag_root', nargs='?', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--road-network', type=Path,
                        help='declared directional road network; must match manifest reference if present')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--import-workers', type=int, default=1,
                        help='independent bag import processes; 1 retains serial execution')
    parser.add_argument('--lidar-topic', default='/rslidar_points')
    parser.add_argument('--voxel-size', type=float, default=0.05)
    parser.add_argument('--minimum-range', type=float, default=1.5)
    parser.add_argument('--maximum-range', type=float, default=100.0)
    parser.add_argument('--temporal-support-voxel', type=float, default=0.10,
                        help='deprecated compatibility option; temporal votes always use --voxel-size')
    parser.add_argument('--temporal-window', type=float, default=0.5)
    parser.add_argument('--minimum-temporal-windows', type=int, default=3)
    parser.add_argument('--minimum-temporal-fraction', type=float, default=0.5)
    parser.add_argument('--trim-start', type=float, default=0.0)
    parser.add_argument('--trim-end', type=float, default=0.0)
    parser.add_argument('--maximum-duration', type=float, default=0.0,
                        help='maximum selected seconds after trim-start; zero keeps the full selected interval')
    parser.add_argument('--auto-stationary-crop', action=argparse.BooleanOptionalAction, default=True,
                        help='conservatively audit very low-persistence bags and crop only a proven stable prefix')
    parser.add_argument('--require-extended-fields', action='store_true')
    parser.add_argument('--discover-only', action='store_true')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    report = report_path = None
    try:
        validate_args(args)
        if args.manifest and args.bag_root:
            raise ValueError('choose bag_root or --manifest, not both')
        records, context = discover_bags(args.bag_root, args.manifest, args.lidar_topic,
                                        road_network=args.road_network, with_context=True)
        output = args.output_dir.expanduser().resolve()
        if any(output == Path(r['bag']) or output.is_relative_to(Path(r['bag'])) for r in records):
            raise ValueError('output directory must not be inside an input bag')
        output.mkdir(parents=True, exist_ok=False)
        report = {'schema_version': 1, 'status': 'discovered',
                  'collection_backend': 'fixed vehicle LiDAR; one stationary bag per stop',
                  'discovery_order': ('explicit manifest order within each session' if args.manifest else
                                      'session natural name, then bag metadata start time, then path'),
                  'bag_root': str(args.bag_root.resolve()) if args.bag_root else None,
                  'manifest': str(args.manifest.resolve()) if args.manifest else None,
                  'capture_manifest': context['manifest'],
                  'road_network': context['road_network'],
                  'assumptions': ['vehicle stationary for every selected message',
                                  'LiDAR remains rigidly mounted; no rotating station panorama'],
                  'import_workers': args.import_workers,
                  'bags': records, 'sessions': []}
        report_path = output / 'import_report.json'
        _write_json(report_path, report)
        if args.discover_only:
            verify_capture_inputs(context)
            print(f'Discovered {len(records)} stationary bags: {report_path}')
            return 0
        grouped = OrderedDict()
        for record in records:
            grouped.setdefault(record['session'], []).append(record)
        tasks = []
        for index, record in enumerate(records):
            session_output = output / 'sessions' / record['session']
            session_output.mkdir(parents=True, exist_ok=True)
            tasks.append((index, record, args, session_output))
        station_results = {}
        started = time.monotonic()
        print(f'Import workers={args.import_workers}; bags={len(tasks)}', flush=True)
        with closing(iter_imported_stations(tasks, args.import_workers)) as completed:
            for index, updated, station in completed:
                verify_capture_inputs(context)
                records[index].update(updated)
                key = (updated['session'], updated['station_id'])
                if key in station_results:
                    raise ValueError('duplicate completed station')
                station_results[key] = station
                detail = updated['processing']
                print(f'  {updated["session"]}/{updated["station_id"]}: '
                      f'{detail["messages"]} frames -> {station["points"]} points; '
                      f'extended_fields={detail["has_extended_fields"]}; '
                      f'import progress={len(station_results)}/{len(tasks)} '
                      f'elapsed_s={time.monotonic()-started:.1f}', flush=True)
                _write_json(report_path, report)
        if len(station_results) != len(records):
            raise ValueError('import returned an incomplete station sequence')
        verify_capture_inputs(context)
        for session, session_records in grouped.items():
            session_output = output / 'sessions' / session
            stations = [station_results[(session, record['station_id'])] for record in session_records]
            manifest_path = session_output / 'station_clouds.json'
            manifest = {'schema_version': 2, 'session': session,
                        'visibility_required': True,
                        'capture_manifest': context['manifest'],
                        'road_network': context['road_network'],
                        'coordinate_frame': 'station-local native LiDAR frame',
                        'collection_backend': report['collection_backend'],
                        'uses_imu': False, 'uses_gnss': False, 'uses_vehicle_odometry': False,
                        'calibration_status': 'native driver coordinates; no added calibration',
                        'voxel_size_m': args.voxel_size,
                        'temporal_filter': {'support_voxel_m': args.voxel_size,
                                            'method': 'distinct windows per fine voxel',
                                            'deprecated_requested_support_voxel_m': args.temporal_support_voxel,
                                            'window_seconds': args.temporal_window,
                                            'minimum_windows': args.minimum_temporal_windows,
                                            'minimum_fraction': args.minimum_temporal_fraction},
                        'station_order': [item['station_id'] for item in stations], 'stations': stations}
            _write_json(manifest_path, manifest)
            report['sessions'].append({'session': session, 'manifest': str(manifest_path),
                                       'stations': len(stations)})
        verify_capture_inputs(context)
        report['status'] = 'complete'
        _write_json(report_path, report)
        print(report_path)
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        if report_path is not None and report is not None:
            report.update(status='failed', error=str(error))
            if isinstance(error, ImportStationError):
                report['failed_bag'] = error.bag
            _write_json(report_path, report)
        parser.exit(1, f'Import failed: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
