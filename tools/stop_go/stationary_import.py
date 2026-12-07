"""Apply conservative raw-frame interval evidence before freezing a station.

The trigger is low temporal persistence, not failed registration fitness. The
selected interval is applied to geometry and its raw-visibility export alike.
"""
import copy
from contextlib import closing

import numpy as np


def raw_frames(record, args, uri):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from import_vehicle_bags import pointcloud_array, verify_source_unchanged
    verify_source_unchanged(record)
    reader = (rosbag2_py.SequentialCompressionReader() if record.get('compression_format')
              else rosbag2_py.SequentialReader())
    reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id=record['storage_id']),
                rosbag2_py.ConverterOptions('cdr','cdr'))
    start = record['start_time_ns'] + round(args.trim_start*1e9)
    end = record['start_time_ns'] + record['duration_ns'] - round(args.trim_end*1e9)
    if args.maximum_duration > 0:
        end = min(end, start+round(args.maximum_duration*1e9))
    try:
        while reader.has_next():
            topic, serialized, receipt = reader.read_next()
            if topic != record['lidar_topic'] or not start <= receipt <= end:
                continue
            points = pointcloud_array(deserialize_message(serialized,PointCloud2))
            xyz = np.column_stack([points[n] for n in ('x','y','z')]).astype(np.float64)
            finite = np.isfinite(xyz).all(axis=1)
            distance = np.linalg.norm(xyz,axis=1)
            valid = finite & (distance > 1e-6) & (distance >= args.minimum_range) & (distance <= args.maximum_range)
            yield (receipt-record['start_time_ns'])/1e9, xyz[valid]
    finally:
        del reader
        verify_source_unchanged(record)


def import_with_stationary_audit(record, args, uri, importer):
    from stationary_interval import analyze_stationary_interval
    original_error = None
    try:
        cloud, detail = importer(record,args,uri)
    except ValueError as error:
        if 'temporal support gate rejected every voxel' not in str(error):
            raise
        original_error = error
        cloud, detail = None, {}
    if not getattr(args,'auto_stationary_crop',False):
        if original_error: raise original_error
        return cloud,detail
    total = detail.get('candidate_voxels',0)
    kept = detail.get('points',0)
    if original_error is None and (not total or kept/total >= .10 or detail.get('temporal_windows',0) < 5):
        return cloud,detail
    with closing(raw_frames(record,args,uri)) as frames:
        decision = analyze_stationary_interval(frames,window_seconds=args.temporal_window,
                                               minimum_windows=max(5,args.minimum_temporal_windows))
    audit = dict(trigger='less_than_10_percent_temporal_voxel_persistence',
        original_candidate_voxels=total, original_kept_points=kept,
        original_temporal_error=str(original_error) if original_error else None,
        original_selected_interval_ns=[detail.get('first_kept_time_ns'),detail.get('last_kept_time_ns')],
        decision=decision, applied=False, independent_new_station=False,
        original_quality_gates_unchanged=True)
    print(f'stationary audit {record["session"]}/{record["station_id"]}: '
          f'{decision["decision"]}; {decision["reason"]}',flush=True)
    if decision['decision'] != 'trim':
        if original_error:
            raise ValueError(f'{original_error}; automatic stationary audit: {decision["reason"]}') from original_error
        return cloud,dict(detail,automatic_stationary_selection=audit)
    interval = decision['interval']
    start,end = interval['start_s'],interval['end_s']
    old_end = record['duration_ns']/1e9-args.trim_end
    if args.maximum_duration > 0:
        old_end = min(old_end,args.trim_start+args.maximum_duration)
    if not np.isfinite([start,end]).all() or not args.trim_start <= start < end <= old_end:
        raise ValueError('automatic stationary interval escapes the requested crop')
    revised_args = copy.copy(args)
    revised_args.trim_start = start
    revised_args.maximum_duration = end-start
    revised, revised_detail = importer(record,revised_args,uri)
    if detail and revised_detail['source_provenance'] != detail['source_provenance']:
        raise ValueError('stationary reimport changed source identity')
    if revised_detail['temporal_windows'] < max(5,args.minimum_temporal_windows):
        raise ValueError('stationary reimport lacks independent visibility windows')
    expected_start = record['start_time_ns']+round(start*1e9)
    expected_end = expected_start+round((end-start)*1e9)
    if not expected_start <= revised_detail['first_kept_time_ns'] <= revised_detail['last_kept_time_ns'] <= expected_end:
        raise ValueError('stationary reimport selected frames outside the proven interval')
    if detail and len(revised) <= len(cloud):
        audit['not_applied_reason'] = 'proven prefix did not restore temporal geometry'
        return cloud,dict(detail,automatic_stationary_selection=audit)
    audit.update(applied=True,selected_interval_ns=[revised_detail['first_kept_time_ns'],revised_detail['last_kept_time_ns']],
                 reimport_parameters=dict(trim_start=start,trim_end=args.trim_end,maximum_duration=end-start))
    return revised,dict(revised_detail,automatic_stationary_selection=audit)
