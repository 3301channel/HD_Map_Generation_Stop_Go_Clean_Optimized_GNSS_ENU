"""Bounded raw-ray checks of suspicious finite surfaces, never a free-space map.

Geometry proposes candidates; only actual measured rays crossing an interior
patch can contradict them. Occlusion, missing coverage, unreliable boundaries,
and resource limits remain unknown. This is not independent map validation.
"""
from __future__ import annotations

from pathlib import Path
import threading
import time

import numpy as np
from scipy.spatial import cKDTree


class CandidateSpool:
    """Thread-safe append-only uint32 query indices, one file per observer.

    The directory must be dedicated to this invocation. No all-pairs array is
    retained in memory. Call cleanup after verification, also on exceptions.
    """
    def __init__(self, directory, node_count):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.node_count = int(node_count)
        if self.node_count < 0:
            raise ValueError('negative visibility observer count')
        self._locks = [threading.Lock() for _ in range(self.node_count)]
        self.counts = np.zeros(self.node_count, dtype=np.uint64)
        self._closed = False
        if any(self.directory.glob('observer_*.u32')):
            raise ValueError('visibility candidate spool is not empty')

    def path(self, observer_index):
        index = int(observer_index)
        if not 0 <= index < self.node_count:
            raise IndexError('visibility observer index outside pieces')
        return self.directory / f'observer_{index:06d}.u32'

    def append(self, observer_index, global_query_indices):
        index = int(observer_index)
        path = self.path(index)
        values = np.asarray(global_query_indices)
        if values.ndim != 1 or values.dtype.kind not in 'ui':
            raise ValueError('visibility query indices must be a one-dimensional integer array')
        if len(values) and (np.any(values < 0) or np.any(values > np.iinfo(np.uint32).max)):
            raise ValueError('visibility query index does not fit uint32')
        if not len(values):
            return
        with self._locks[index]:
            if self._closed:
                raise ValueError('visibility candidate spool is closed')
            with path.open('ab') as stream:
                np.asarray(values, dtype='<u4').tofile(stream)
            self.counts[index] += len(values)

    def close(self):
        self._closed = True

    def indices(self, observer_index):
        """Deduplicate just one observer, never concatenate all source pairs."""
        path = self.path(observer_index)
        if not path.exists() or path.stat().st_size == 0:
            return np.empty(0, dtype=np.uint32)
        if path.stat().st_size % 4:
            raise ValueError('truncated visibility candidate spool')
        mapped = np.memmap(path, mode='r', dtype='<u4')
        result = np.unique(mapped)
        del mapped
        return result

    def cleanup(self):
        self.close()
        for index in range(self.node_count):
            self.path(index).unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cleanup()


def _unit_normals(normals):
    normals = np.asarray(normals, dtype=float)
    lengths = np.linalg.norm(normals, axis=1)
    valid = np.isfinite(normals).all(axis=1) & (lengths > 1e-8)
    result = np.zeros_like(normals)
    result[valid] = normals[valid] / lengths[valid, None]
    return result, valid


def _tangent_basis(normals):
    axes = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
    first = np.cross(normals, axes)
    first /= np.maximum(np.linalg.norm(first, axis=1)[:, None], 1e-15)
    return first, np.cross(normals, first)


def patch_interior_radii(query_points, query_normals, source_piece, source_tree,
                         *, radius=.12, plane_tolerance=.025, normal_angle_deg=30.):
    """An eroded inscribed circle of a finite measured-neighbor star polygon.

    The center must be surrounded in two tangent dimensions by nearby points
    belonging to its own source and surface. No edge extrapolation, infinite
    plane, distant hull, or neighboring parallel layer supplies a footprint.
    A returned zero radius means unknown.
    """
    query = np.asarray(query_points, dtype=float)
    normals, usable = _unit_normals(query_normals)
    output = np.zeros(len(query), dtype=float)
    target = np.asarray(source_piece['points'])
    if not len(query) or len(target) < 4:
        return output
    distances, indices = source_tree.query(query, k=min(16, len(target)),
                                          distance_upper_bound=radius, workers=1)
    distances = np.asarray(distances).reshape(len(query), -1)
    indices = np.asarray(indices).reshape(len(query), -1)
    finite = np.isfinite(distances)
    indices = np.minimum(indices, len(target) - 1)
    delta = target[indices] - query[:, None, :]
    neighbor_normals = np.asarray(source_piece['_normals'])[indices]
    normal_lengths = np.linalg.norm(neighbor_normals, axis=2)
    neighbor_known = np.isfinite(neighbor_normals).all(axis=2) & (normal_lengths > 1e-8)
    neighbor_normals = np.nan_to_num(neighbor_normals) / np.maximum(normal_lengths[:, :, None], 1e-15)
    agreement = np.abs(np.sum(neighbor_normals * normals[:, None, :], axis=2))
    plane_error = np.maximum(np.abs(np.sum(delta * normals[:, None, :], axis=2)),
                             np.abs(np.sum(delta * neighbor_normals, axis=2)))
    valid = finite & neighbor_known & (agreement >= np.cos(np.radians(normal_angle_deg)))
    valid &= (plane_error <= plane_tolerance) & usable[:, None]
    first, second = _tangent_basis(normals)
    xy = np.stack((np.sum(delta * first[:, None, :], axis=2),
                   np.sum(delta * second[:, None, :], axis=2)), axis=2)
    radial = np.linalg.norm(xy, axis=2)
    valid &= radial > 1e-5
    angles = np.where(valid, np.arctan2(xy[:, :, 1], xy[:, :, 0]), np.inf)
    order = np.argsort(angles, axis=1)
    angles = np.take_along_axis(angles, order, axis=1)
    xy = np.take_along_axis(xy, order[:, :, None], axis=1)
    counts = valid.sum(axis=1)
    slots = np.arange(angles.shape[1])[None, :]
    following = np.where(slots + 1 < counts[:, None], slots + 1, 0)
    next_angles = np.take_along_axis(angles, following, axis=1)
    next_xy = np.take_along_axis(xy, following[:, :, None], axis=1)
    with np.errstate(invalid='ignore'):
        gaps = np.where(slots + 1 < counts[:, None], next_angles - angles,
                        next_angles + 2 * np.pi - angles)
    edge_valid = (slots < counts[:, None]) & (gaps > 1e-5)
    enclosing = (counts >= 3) & (np.max(np.where(edge_valid, gaps, 0.), axis=1) < np.pi - 1e-4)
    edge_lengths = np.linalg.norm(next_xy - xy, axis=2)
    cross = np.abs(xy[:, :, 0] * next_xy[:, :, 1] - xy[:, :, 1] * next_xy[:, :, 0])
    clearance = np.min(np.where(edge_valid, cross / np.maximum(edge_lengths, 1e-15), np.inf), axis=1)
    # Erosion prevents a ray exactly on an observed sampling boundary from
    # creating evidence. Duplicate radial points do not create angular area.
    interior = np.minimum(radius, .8 * clearance) - .002
    good = usable & enclosing & np.isfinite(interior) & (interior > .002)
    output[good] = interior[good]
    return output


class MeasuredRayFrame:
    """Minimal exact raw-ray index, also useful for small synthetic checks."""
    def __init__(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('raw measured rays must be finite XYZ')
        self.ranges = np.linalg.norm(points, axis=1)
        if np.any(self.ranges <= 1e-6):
            raise ValueError('zero-length raw ray')
        self.directions = points / self.ranges[:, None]
        self.tree = cKDTree(self.directions) if len(points) else None


def frame_patch_masks(evidence, centers, normals, radii, *, radial_margin=.05,
                      minimum_incidence=.2, maximum_rays_per_patch=2048):
    """Actual ray/finite-disc intersections, with complete bounded neighborhoods.

    A foreground return anywhere in this tiny patch vetoes the frame vote.
    The neighborhood includes every ray that could intersect the disc; if it
    exceeds the memory/work bound the point remains unknown, never subsampled.
    """
    centers = np.asarray(centers, dtype=float)
    normals, normal_ok = _unit_normals(normals)
    radii = np.asarray(radii, dtype=float)
    count = len(centers)
    conflict = np.zeros(count, dtype=bool)
    occluded = np.zeros(count, dtype=bool)
    observed = np.zeros(count, dtype=bool)
    limited = np.zeros(count, dtype=bool)
    if evidence.tree is None or not count:
        return conflict, occluded, observed, limited
    distance = np.linalg.norm(centers, axis=1)
    valid = normal_ok & np.isfinite(centers).all(axis=1) & np.isfinite(radii)
    valid &= (radii > 0) & (distance > 2 * radii) & (distance > 1e-6)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return conflict, occluded, observed, limited
    directions = centers[ids] / distance[ids, None]
    # The finite disc lies inside this bounding sphere. Its angular silhouette
    # has half-angle asin(radius/range); chord distance is the tree metric.
    angular_radius = 2 * np.sin(.5 * np.arcsin(np.clip(radii[ids] / distance[ids], 0., 1.)))
    angular_radius = np.nextafter(angular_radius, np.inf)
    lengths = evidence.tree.query_ball_point(directions, angular_radius, return_length=True, workers=1)
    limited[ids[lengths > maximum_rays_per_patch]] = True
    eligible = np.flatnonzero((lengths > 0) & (lengths <= maximum_rays_per_patch))
    # List storage is bounded by 128 * maximum_rays_per_patch indices.
    for start in range(0, len(eligible), 128):
        selected = eligible[start:start + 128]
        neighbors = evidence.tree.query_ball_point(directions[selected], angular_radius[selected], workers=1)
        for position, raw_indices in zip(selected, neighbors):
            row = ids[position]
            raw_indices = np.asarray(raw_indices, dtype=np.intp)
            rays = evidence.directions[raw_indices]
            incidence = rays @ normals[row]
            nongrazing = np.abs(incidence) >= minimum_incidence
            if not np.any(nongrazing):
                continue
            raw_indices = raw_indices[nongrazing]
            rays = rays[nongrazing]
            hit_range = float(centers[row] @ normals[row]) / incidence[nongrazing]
            intersections = hit_range[:, None] * rays
            inside = (hit_range > 0) & (np.linalg.norm(intersections - centers[row], axis=1) < radii[row])
            if not np.any(inside):
                continue
            observed[row] = True
            excess = evidence.ranges[raw_indices[inside]] - hit_range[inside]
            occluded[row] = np.any(excess < -radial_margin)
            # A same-surface return also vetoes rejection: mixed foreground,
            # surface and background rays can come from a real edge or hole.
            conflict[row] = np.all(excess > radial_margin)
    return conflict, occluded, observed, limited


def verify_patch_frames(frames, points_world, normals_world, radii, *, origin,
                        rotation, radial_margin=.05, required_frames=3):
    """Low-level temporal check; callers bind identities and distinct windows."""
    points_world = np.asarray(points_world, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    origin = np.asarray(origin, dtype=float)
    if (rotation.shape != (3, 3) or origin.shape != (3,) or
            not np.isfinite(rotation).all() or not np.isfinite(origin).all() or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
        raise ValueError('visibility requires the actual rigid acquisition pose')
    if not np.isfinite(radial_margin) or radial_margin <= 0 or required_frames < 3:
        raise ValueError('invalid conservative surface ray thresholds')
    centers = (points_world - origin) @ rotation
    normals = np.asarray(normals_world, dtype=float) @ rotation
    votes = np.zeros(len(centers), dtype=np.uint8)
    observed_votes = np.zeros(len(centers), dtype=np.uint8)
    occluded = np.zeros(len(centers), dtype=bool)
    limited = np.zeros(len(centers), dtype=bool)
    for frame in frames:
        evidence = frame if hasattr(frame, 'directions') else MeasuredRayFrame(frame)
        conflict, blocked, observed, capped = frame_patch_masks(
            evidence, centers, normals, radii, radial_margin=radial_margin)
        votes += conflict
        observed_votes += observed
        occluded |= blocked
        limited |= capped
    return {'contradicted': votes >= required_frames, 'frame_votes': votes,
            'observed': observed_votes >= required_frames, 'occluded': occluded,
            'resource_limited': limited}


def verify_candidates(spool, points, normals, nodes, pieces, trees, args):
    """Stream each observing station once and require independent confirmations.

    Only the first temporally confirming observer is retained per query. A later
    observer must differ in BOTH physical station and session and have >=1m
    baseline from that first observer. This conservative memory bound can miss
    another qualifying later pair; it cannot manufacture independent evidence.
    """
    from visibility_evidence import load_station_visibility

    count = len(points)
    conflict = np.zeros(count, dtype=bool)
    source_counts = np.zeros(count, dtype=np.uint16)
    diagnostic = {'method': 'measured_ray_finite_patch_temporal_independent_sources',
        'tested': 0, 'confirmed': 0, 'occluded': 0, 'unknown': 0,
        'tested_unit': 'unique observer/query pairs excluding same physical station',
        'confirmed_unit': 'query points with independent temporal confirmations',
        'temporal_confirmed_pairs': 0, 'unconfirmed_temporal_points': 0,
        'resource_limited_pairs': 0, 'invalid_patch_pairs': 0,
        'required_distinct_frame_votes': 3, 'frames_per_observer': 5,
        'required_distinct_physical_stations': 2, 'required_distinct_sessions': 2,
        'minimum_observer_baseline_m': max(1., float(getattr(args, 'minimum_viewpoint_baseline', 1.))),
        'surface_ray_margin_m': float(getattr(args, 'surface_ray_margin', .05)),
        'surface_patch_radius_m': float(getattr(args, 'surface_patch_radius', .12)),
        'maximum_patch_plane_residual_m': .025,
        'ray_source_candidate_count': source_counts,
        'observers': [], 'examples': [], 'complete': False, 'independent_map_validation': False,
        'uses_unobserved_free_space': False, 'moves_measurement_geometry': False,
        'limitations': [
            'Missing, occluded, grazing, boundary, or overly dense ray evidence is unknown.',
            'Finite patch continuity is a local surface assumption, not semantic object identity.',
            'Only the first confirming observer is retained; another later qualifying pair can be missed.',
            'This fusion rejection evidence is not independent map or localization acceptance.']}
    if len(pieces) != spool.node_count or len(trees) != len(pieces):
        raise ValueError('visibility candidate observer indexing differs from pieces')
    boundaries = np.cumsum([len(piece['points']) for piece in pieces], dtype=np.int64)
    if not len(boundaries) or boundaries[-1] != count or len(nodes) != count or len(normals) != count:
        raise ValueError('visibility query arrays differ from source concatenation')
    if not np.any(spool.counts):
        diagnostic['complete'] = True
        return conflict, diagnostic
    for name in ('surface_ray_margin_m', 'surface_patch_radius_m', 'minimum_observer_baseline_m'):
        if not np.isfinite(diagnostic[name]) or diagnostic[name] <= 0:
            raise ValueError('invalid finite-patch visibility threshold')
    spool.close()
    source_dtype = np.uint16 if len(pieces) < np.iinfo(np.uint16).max else np.uint32
    missing = np.iinfo(source_dtype).max
    first_source = np.full(count, missing, dtype=source_dtype)
    physical = np.asarray([piece['physical_code'] for piece in pieces])
    sessions = np.asarray([piece['session_code'] for piece in pieces])
    origins = np.asarray([piece['origin'] if 'origin' in piece else piece.get('sensor_origin', [np.nan] * 3)
                          for piece in pieces], dtype=float)
    started = time.monotonic()
    last_progress = started
    for observer_index, piece in enumerate(pieces):
        candidate_indices = spool.indices(observer_index)
        if not len(candidate_indices):
            continue
        if candidate_indices[-1] >= count:
            raise ValueError('visibility candidate index outside global point array')
        ownership = np.searchsorted(boundaries, candidate_indices, side='right')
        eligible = physical[ownership] != piece['physical_code']
        candidate_indices = candidate_indices[eligible]
        ownership = ownership[eligible]
        if not len(candidate_indices):
            continue
        source_counts[candidate_indices] = np.minimum(
            source_counts[candidate_indices].astype(np.uint32) + 1, np.iinfo(np.uint16).max)
        required = ('station_visibility_station', 'visibility_session', 'visibility_base_dir',
                    'sensor_origin', 'rotation')
        if any(key not in piece for key in required):
            raise ValueError(f'observer {observer_index} is missing verified raw visibility binding')
        evidence = load_station_visibility(piece['station_visibility_station'],
            session=piece['visibility_session'], base_dir=piece['visibility_base_dir'])
        if (len(evidence.raw_frames) != 5 or len(set(evidence.frame_windows)) != 5 or
                len(set(evidence.frame_digests)) != 5):
            raise ValueError('surface visibility requires five distinct verified raw frames')
        record = {'observer_index': observer_index, 'node_id': int(piece['node_code']),
            'session': piece['visibility_session'],
            'station_id': piece['station_visibility_station']['station_id'],
            'physical_code': int(piece['physical_code']), 'tested': len(candidate_indices),
            'temporal_confirmed': 0, 'occluded': 0, 'unknown': 0,
            'invalid_patch': 0, 'resource_limited': 0,
            'raw_frame_points': [len(frame) for frame in evidence.raw_frames],
            'visibility_binding': evidence.audit}
        for start in range(0, len(candidate_indices), 4096):
            indices = candidate_indices[start:start + 4096]
            owners = ownership[start:start + 4096]
            query = points[indices]
            query_normals = normals[indices]
            radii = np.zeros(len(indices), dtype=float)
            for owner in np.unique(owners):
                selected = np.flatnonzero(owners == owner)
                radii[selected] = patch_interior_radii(query[selected], query_normals[selected],
                    pieces[owner], trees[owner], radius=diagnostic['surface_patch_radius_m'],
                    plane_tolerance=.025,
                    normal_angle_deg=float(getattr(args, 'support_normal_angle_deg', 30.)))
            checked = verify_patch_frames(evidence._rays, query, query_normals, radii,
                origin=piece['sensor_origin'], rotation=piece['rotation'],
                radial_margin=diagnostic['surface_ray_margin_m'])
            confirmed = indices[checked['contradicted']]
            record['temporal_confirmed'] += len(confirmed)
            record['occluded'] += int(np.count_nonzero(checked['occluded']))
            record['unknown'] += int(np.count_nonzero(~checked['contradicted']))
            record['invalid_patch'] += int(np.count_nonzero(radii <= 0))
            record['resource_limited'] += int(np.count_nonzero(checked['resource_limited']))
            previous = first_source[confirmed]
            fresh = previous == missing
            first_source[confirmed[fresh]] = observer_index
            repeated = confirmed[~fresh]
            prior = previous[~fresh].astype(np.intp)
            independent = (physical[prior] != physical[observer_index]) & (sessions[prior] != sessions[observer_index])
            independent &= np.linalg.norm(origins[prior] - origins[observer_index], axis=1) >= diagnostic['minimum_observer_baseline_m']
            accepted = repeated[independent]
            new_conflicts = accepted[~conflict[accepted]]
            conflict[accepted] = True
            for index in new_conflicts[:max(0, 12 - len(diagnostic['examples']))]:
                diagnostic['examples'].append({'query_index': int(index), 'point': points[index].tolist(),
                    'first_observer_index': int(first_source[index]),
                    'confirming_observer_index': observer_index})
        diagnostic['tested'] += record['tested']
        diagnostic['temporal_confirmed_pairs'] += record['temporal_confirmed']
        diagnostic['occluded'] += record['occluded']
        diagnostic['unknown'] += record['unknown']
        diagnostic['invalid_patch_pairs'] += record['invalid_patch']
        diagnostic['resource_limited_pairs'] += record['resource_limited']
        diagnostic['observers'].append(record)
        del evidence, candidate_indices, ownership
        if time.monotonic() - last_progress >= 30.:
            print(f'fusion raw visibility: observer={observer_index + 1}/{len(pieces)} '
                  f'tested_pairs={diagnostic["tested"]} elapsed_s={time.monotonic() - started:.1f}', flush=True)
            last_progress = time.monotonic()
    diagnostic['confirmed'] = int(np.count_nonzero(conflict))
    diagnostic['unconfirmed_temporal_points'] = int(np.count_nonzero(first_source != missing)) - diagnostic['confirmed']
    diagnostic['elapsed_s'] = time.monotonic() - started
    diagnostic['complete'] = True
    return conflict, diagnostic
