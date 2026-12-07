"""Conservative, identity-frame evidence for retaining a stationary bag prefix.

This screen never registers clouds or assumes a flat road.  It cannot establish
vehicle motion: an incompatible tail can also reflect scene changes/occlusion.
Only a fully checked prefix is proposed; insufficient evidence leaves the input
unchanged.  Import and registration quality gates remain the caller's job.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class StationaryPolicy:
    query_points: int = 3000
    nn_distance_m: float = .10
    minimum_nn_fraction: float = .95
    plane_cell_m: float = 1.5
    plane_minimum_range_m: float = 3.0
    plane_maximum_range_m: float = 45.0
    plane_minimum_points: int = 50
    plane_maximum_rms_m: float = .05
    plane_minimum_second_eigenvalue: float = .01
    plane_maximum_eigenvalue_fraction: float = .02
    minimum_matched_fraction: float = .70
    minimum_horizontal_cells: int = 10
    minimum_vertical_cells: int = 10
    maximum_plane_offset_p90_m: float = .03
    maximum_plane_angle_p90_deg: float = 3.0
    maximum_frame_gap_s: float = .25
    minimum_frames_per_window: int = 2
    end_guard_s: float = .05
    maximum_window_representatives: int = 256


def _policy(value):
    value = StationaryPolicy() if value is None else value
    if isinstance(value, dict):
        value = StationaryPolicy(**value)
    if not isinstance(value, StationaryPolicy):
        raise TypeError('policy must be StationaryPolicy or a parameter mapping')
    for key, number in asdict(value).items():
        if not isinstance(number, (int, float)) or not math.isfinite(number) or number <= 0:
            raise ValueError(f'invalid stationary policy: {key}')
    for key in ('query_points', 'plane_minimum_points', 'minimum_horizontal_cells',
                'minimum_vertical_cells', 'minimum_frames_per_window',
                'maximum_window_representatives'):
        if not isinstance(getattr(value, key), int):
            raise ValueError(f'{key} must be an integer')
    for key in ('minimum_nn_fraction', 'minimum_matched_fraction',
                'plane_maximum_eigenvalue_fraction'):
        if getattr(value, key) > 1:
            raise ValueError(f'{key} must be at most one')
    if value.plane_minimum_range_m >= value.plane_maximum_range_m:
        raise ValueError('invalid plane range')
    return value


def _planes(points, p):
    ranges = np.linalg.norm(points, axis=1)
    xyz = points[(ranges >= p.plane_minimum_range_m) & (ranges <= p.plane_maximum_range_m)]
    if not len(xyz):
        return {}
    cells = np.floor(xyz / p.plane_cell_m).astype(np.int64)
    keys, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind='stable')
    local = xyz[order] - cells[order] * p.plane_cell_m
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    means = np.add.reduceat(local, starts, axis=0) / counts[:, None]
    second = np.add.reduceat(local[:, :, None] * local[:, None, :], starts, axis=0)
    covariance = second / counts[:, None, None] - means[:, :, None] * means[:, None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0)
    selected = ((counts >= p.plane_minimum_points) &
                (eigenvalues[:, 0] <= p.plane_maximum_rms_m ** 2) &
                (eigenvalues[:, 1] >= p.plane_minimum_second_eigenvalue) &
                (eigenvalues[:, 0] <= p.plane_maximum_eigenvalue_fraction * eigenvalues.sum(axis=1)))
    centers = means + keys * p.plane_cell_m
    return {tuple(keys[i]): (centers[i], eigenvectors[i, :, 0]) for i in np.flatnonzero(selected)}


class _Frame:
    def __init__(self, index, time_s, points, policy):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('raw frame must be an Nx3 point array')
        # Own all arrays: callers may reuse a ROS decode buffer after yielding.
        self.points = np.array(points, dtype=np.float64, order='C', copy=True)
        self.finite = bool(np.isfinite(self.points).all())
        self.index, self.time_s = index, time_s
        self.tree = cKDTree(self.points) if self.finite and len(points) else None
        self.planes = _planes(self.points, policy) if self.tree is not None else {}
        indices = np.linspace(0, len(points) - 1, min(len(points), policy.query_points), dtype=int)
        self.queries = self.points[indices]


def _direction(source, target, p):
    if source.tree is None or target.tree is None:
        return {'points': len(source.queries), 'fraction': 0.0, 'p90_m': None}
    distance, _ = target.tree.query(source.queries, k=1, workers=1)
    return {'points': len(distance), 'fraction': float(np.mean(distance <= p.nn_distance_m)),
            'p90_m': float(np.quantile(distance, .9))}


def _compare(a, b, p):
    forward, reverse = _direction(a, b, p), _direction(b, a, p)
    keys = sorted(a.planes.keys() & b.planes.keys())
    overlap = len(keys) / max(1, min(len(a.planes), len(b.planes)))
    classes = {'horizontal': [], 'vertical': []}
    for key in keys:
        ac, an = a.planes[key]
        bc, bn = b.planes[key]
        angle = math.degrees(math.acos(float(np.clip(abs(an @ bn), 0, 1))))
        # Both normal projections: swapping source and target cannot hide offset.
        offset = max(abs(float(an @ (bc - ac))), abs(float(bn @ (bc - ac))))
        if abs(an[2]) >= .85 and abs(bn[2]) >= .85:
            classes['horizontal'].append((offset, angle))
        if abs(an[2]) <= .35 and abs(bn[2]) <= .35:
            classes['vertical'].append((offset, angle))
    summary = {}
    adequate = overlap >= p.minimum_matched_fraction
    reasons = []
    if not adequate:
        reasons.append('insufficient_common_planar_cells')
    for name, values in classes.items():
        minimum = getattr(p, f'minimum_{name}_cells')
        item = {'cells': len(values), 'offset_p90_m': None, 'angle_p90_deg': None}
        if values:
            item['offset_p90_m'], item['angle_p90_deg'] = map(float, np.quantile(values, .9, axis=0))
        if len(values) < minimum:
            adequate = False
            reasons.append(f'insufficient_{name}_cells')
        else:
            if item['offset_p90_m'] > p.maximum_plane_offset_p90_m:
                reasons.append(f'{name}_plane_offset')
            if item['angle_p90_deg'] > p.maximum_plane_angle_p90_deg:
                reasons.append(f'{name}_plane_angle')
        summary[name] = item
    for name, item in [('forward', forward), ('reverse', reverse)]:
        if item['fraction'] < p.minimum_nn_fraction:
            reasons.append(f'{name}_nn_incompatible')
    return {'compatible': not reasons, 'structure_adequate': adequate, 'reasons': reasons,
            'forward': forward, 'reverse': reverse, 'matched_planar_cells': len(keys),
            'matched_fraction': overlap, **summary}


def analyze_stationary_interval(frames, *, window_seconds=.5, minimum_windows=5, policy=None):
    """Consume ``(time_s, raw_filtered_xyz)`` frames and return a JSON-safe screen.

    Times are receipt times relative to an origin chosen by the caller; returned
    interval times use that same origin. Points must already have the original
    importer range/finite filter, without temporal fusion/downsampling/transform.
    ``trim`` proposes only a prefix. ``full``/``uncertain`` keep the input intact.
    Every frame is inspected, even after the first inconsistency. No GPU is used.
    """
    p = _policy(policy)
    if not math.isfinite(window_seconds) or window_seconds <= p.end_guard_s:
        raise ValueError('window_seconds must exceed the positive end guard')
    if not isinstance(minimum_windows, int) or minimum_windows < 5:
        raise ValueError('at least five independent windows are required')
    report = {'schema_version': 1, 'decision': 'uncertain', 'reason': 'no_frames', 'interval': None,
              'policy': dict(asdict(p), window_seconds=window_seconds, minimum_windows=minimum_windows),
              'frames': [], 'windows': [], 'pair_checks': [],
              'limits': ['Identity-frame compatibility is not a geometric accuracy certificate.',
                         'Tail incompatibility does not identify vehicle motion versus scene change.',
                         'No equal-height prior; planes are compared in identical local sensor cells.',
                         'Only a prefix is eligible; registration and import gates remain unchanged.']}
    anchor = previous_time = None
    representatives, windows = {}, {}
    overflow = False
    for index, (time_s, xyz) in enumerate(frames):
        time_s = float(time_s)
        if not math.isfinite(time_s) or (previous_time is not None and time_s <= previous_time):
            raise ValueError('frame receipt times must be finite and strictly increasing')
        current = _Frame(index, time_s, xyz, p)
        if anchor is None:
            anchor = current
        window = math.floor((time_s - anchor.time_s) / window_seconds + 1e-12)
        gap = previous_time is not None and time_s - previous_time > p.maximum_frame_gap_s
        if window not in windows:
            windows[window] = {'window': window, 'indices': [], 'compatible': True}
            if len(representatives) < p.maximum_window_representatives:
                representatives[window] = current
            else:
                overflow = True
        to_anchor = _compare(anchor, current, p)
        representative = representatives.get(window)
        to_window = (_compare(representative, current, p) if representative is not None
                     else {'compatible': False, 'structure_adequate': False,
                           'reasons': ['representative_limit']})
        okay = to_anchor['compatible'] and to_window['compatible'] and not gap
        row = {'index': index, 'time_s': time_s, 'window': window, 'points': len(current.points),
               'finite': current.finite, 'gap_before': bool(gap), 'compatible': bool(okay),
               'to_anchor': to_anchor, 'to_window': to_window}
        report['frames'].append(row)
        windows[window]['indices'].append(index)
        windows[window]['compatible'] &= bool(okay)
        previous_time = time_s
    if anchor is None:
        return report
    report['windows'] = list(windows.values())
    if overflow:
        report['reason'] = 'representative_limit_exceeded'
        return report
    # A disconnected timestamp sequence is not evidence of continuous stability.
    if any(row['gap_before'] for row in report['frames']):
        report['reason'] = 'receipt_gap_requires_review'
        return report
    if any(not row['finite'] for row in report['frames']):
        report['reason'] = 'nonfinite_raw_input_requires_review'
        return report
    full = all(row['compatible'] for row in report['frames'])
    prefix_windows = []
    for number, item in windows.items():
        if number != len(prefix_windows) or not item['compatible']:
            break
        prefix_windows.append(number)
    if not full:
        # Require actual disagreement with adequate structure, rather than merely
        # dropping an occluded/empty frame until a cleaner prefix seems to pass.
        disagreements = [row for row in report['frames'] if not row['compatible'] and
                         row['to_anchor']['structure_adequate'] and
                         not row['to_anchor']['compatible']]
        if len(disagreements) < 2:
            report['reason'] = 'insufficient_evidence_for_automatic_trim'
            return report
    selected_windows = list(windows) if full else prefix_windows
    if len(selected_windows) < minimum_windows:
        report['reason'] = 'insufficient_contiguous_stable_windows'
        return report
    end = (report['frames'][-1]['time_s'] if full else
           anchor.time_s + len(selected_windows) * window_seconds - p.end_guard_s)
    selected = [row for row in report['frames'] if row['time_s'] <= end]
    counts = {w: sum(row['window'] == w for row in selected) for w in selected_windows}
    mature = [w for w, count in counts.items() if count >= p.minimum_frames_per_window]
    if len(mature) < minimum_windows or (not full and len(mature) != len(selected_windows)):
        report['reason'] = 'insufficient_frames_in_guarded_windows'
        return report
    for position, first in enumerate(selected_windows):
        for second in selected_windows[position + 1:]:
            comparison = _compare(representatives[first], representatives[second], p)
            report['pair_checks'].append({'first_window': first, 'second_window': second, **comparison})
            if not comparison['compatible']:
                report['reason'] = 'window_representative_disagreement'
                return report
    report['decision'] = 'full' if full else 'trim'
    report['reason'] = 'all_frames_compatible' if full else 'verified_prefix_incompatible_tail'
    if not full:
        report['interval'] = {'start_s': anchor.time_s, 'end_s': float(end),
                              'frame_indices': [row['index'] for row in selected],
                              'distinct_windows': len(counts)}
    report['selected_frame_count'] = len(selected)
    report['selected_window_count'] = len(counts)
    return report
