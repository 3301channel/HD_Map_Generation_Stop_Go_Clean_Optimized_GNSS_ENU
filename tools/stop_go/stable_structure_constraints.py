"""Conditional, directional surface constraints inside an existing pose graph.

The caller must first establish connectivity and choose a geometric graph mode.
These factors cannot establish connectivity, resolve graph ambiguity, or count as
independent loop closures.  They contain fixed point-to-plane correspondences,
never a replacement six-degree-of-freedom registration measurement.

Raw middle frames supply training points. First/last source frames are reserved
for conditional replication; candidate ranking never consults their residuals.
Target first/middle/last frames select repeatable planar patches. The graph seed
and target selection reuse acquisition data: this is not independent map truth.
"""
from collections import defaultdict
from itertools import combinations
from validation_backend import ValidationBackendError

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree


def _value(args, name, default):
    return getattr(args, name, default)


def _config(args):
    return {
        'maximum_pairs': int(_value(args, 'maximum_structure_pairs', 12)),
        'maximum_pairs_per_station': int(_value(args, 'maximum_structure_pairs_per_station', 2)),
        'minimum_order_separation': int(_value(args, 'minimum_structure_order_separation', 6)),
        'voxel_m': float(_value(args, 'structure_voxel', .12)),
        'patch_size_m': float(_value(args, 'structure_patch_size', 3.)),
        'checkerboard_m': float(_value(args, 'structure_checkerboard', 6.)),
        'minimum_target_points': int(_value(args, 'minimum_structure_target_points', 40)),
        'minimum_endpoint_target_points': int(_value(args, 'minimum_structure_endpoint_target_points', 25)),
        'minimum_source_patch_points': int(_value(args, 'minimum_structure_source_patch_points', 30)),
        'minimum_patches': int(_value(args, 'minimum_structure_patches', 3)),
        'minimum_patch_separation_m': float(_value(args, 'minimum_structure_patch_separation', 2.5)),
        'minimum_extent_m': float(_value(args, 'minimum_structure_extent', 8.)),
        'maximum_plane_rms_m': float(_value(args, 'maximum_structure_plane_rms', .045)),
        'maximum_endpoint_plane_rms_m': float(_value(args, 'maximum_structure_endpoint_plane_rms', .06)),
        'maximum_plane_ratio': float(_value(args, 'maximum_structure_plane_ratio', .015)),
        'minimum_second_eigenvalue': float(_value(args, 'minimum_structure_second_eigenvalue', .025)),
        'maximum_plane_angle_deg': float(_value(args, 'maximum_structure_plane_angle', 5.)),
        'maximum_plane_offset_m': float(_value(args, 'maximum_structure_plane_offset', .035)),
        'maximum_correspondence_m': float(_value(args, 'maximum_structure_correspondence', .8)),
        'minimum_sensor_plane_distance_m': float(_value(args, 'minimum_structure_sensor_plane_distance', .2)),
        'maximum_points_per_patch': int(_value(args, 'maximum_structure_points_per_patch', 120)),
        'maximum_probe_points': int(_value(args, 'maximum_structure_probe_points', 6000)),
        'minimum_range_m': float(_value(args, 'minimum_structure_range', 3.)),
        'maximum_range_m': float(_value(args, 'maximum_structure_range', 100.)),
        'sigma_m': max(.05, float(_value(args, 'structure_sigma', .05))),
        'minimum_holdout_improvement_m': float(_value(args, 'minimum_structure_holdout_improvement',
            .4 * max(.05, float(_value(args, 'structure_sigma', .05))))),
        # Five voxels span a local surface, while one voxel is the finite
        # support margin. These are geometric sampling scales, not fit errors.
        'local_normal_radius_m': 5 * float(_value(args, 'structure_voxel', .12)),
        'local_normal_neighbors': 32,
        'minimum_local_normal_neighbors': 12,
        'maximum_local_normal_angle_deg': 15.,
        'interior_margin_m': float(_value(args, 'structure_voxel', .12)),
    }


def _xyz(frame, config):
    a = np.asarray(frame)
    if a.dtype.names:
        a = np.column_stack([a[name] for name in ('x', 'y', 'z')])
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError('raw_frames must return XYZ arrays with shape (N, 3)')
    a = np.asarray(a, dtype=float)
    distance = np.linalg.norm(a, axis=1)
    mask = (np.isfinite(a).all(axis=1) & (distance >= config['minimum_range_m']) &
            (distance <= config['maximum_range_m']))
    a = a[mask]
    if len(a):
        _, ids = np.unique(np.floor(a / config['voxel_m']).astype(np.int64),
                           axis=0, return_index=True)
        a = a[np.sort(ids)]
    return a


def _plane(points):
    center = points.mean(axis=0)
    centered = points - center
    eig, vectors = np.linalg.eigh(centered.T @ centered / len(points))
    normal = vectors[:, 0]
    if normal[np.argmax(np.abs(normal))] < 0:
        normal = -normal
    return {'center': center, 'normal': normal, 'rms_m': float(np.sqrt(max(0., eig[0]))),
            'ratio': float(eig[0] / max(float(eig.sum()), 1.e-12)),
            'second_eigenvalue': float(eig[1])}


def _groups(points, size):
    if not len(points):
        return {}
    keys, inverse = np.unique(np.floor(points / size).astype(np.int64),
                              axis=0, return_inverse=True)
    order = np.argsort(inverse, kind='stable')
    splits = np.flatnonzero(np.diff(inverse[order])) + 1
    return {tuple(key): indices for key, indices in zip(keys, np.split(order, splits))}


def _parity(center, size):
    return int(np.floor(center[0] / size) + np.floor(center[1] / size)) % 2


def _local_geometry(points, config):
    """Bounded local PCA and two-dimensional observed support at raw points.

    A normal alone would admit collinear samples and points at a field-of-view
    edge. Require measured neighbors at least one voxel away in eight tangent
    directions. No point-to-target residual or source endpoint ranking enters
    this test. The neighborhood is bounded in both radius and sample count.
    """
    count = len(points)
    normals = np.zeros((count, 3))
    planar = np.zeros(count, dtype=bool)
    interior = np.zeros(count, dtype=bool)
    if count < config['minimum_local_normal_neighbors']:
        return {'normals': normals, 'planar': planar, 'interior': interior}
    tree = cKDTree(points)
    directions = np.column_stack([np.cos(np.arange(8)*np.pi/4), np.sin(np.arange(8)*np.pi/4)])
    for start in range(0, count, 4096):
        stop = min(count, start+4096)
        distance, ids = tree.query(points[start:stop], k=min(count, config['local_normal_neighbors']))
        mask = distance <= config['local_normal_radius_m']
        sizes = mask.sum(axis=1)
        neighbors = points[ids]
        means = np.sum(neighbors * mask[..., None], axis=1) / np.maximum(sizes[:, None], 1)
        centered = neighbors-means[:, None, :]
        covariance = np.einsum('nki,nkj,nk->nij', centered, centered, mask) / np.maximum(sizes[:, None, None], 1)
        values, vectors = np.linalg.eigh(covariance)
        normals[start:stop] = vectors[:, :, 0]
        planar[start:stop] = ((sizes >= config['minimum_local_normal_neighbors']) &
            (values[:, 0] <= config['maximum_plane_rms_m']**2) &
            (values[:, 0] <= config['maximum_plane_ratio']*np.maximum(values.sum(axis=1), 1.e-12)) &
            (values[:, 1] >= (config['voxel_m']/2)**2))
        offset = neighbors-points[start:stop, None, :]
        tangent = np.einsum('nki,nij->nkj', offset, vectors[:, :, 1:])
        projected = np.einsum('nki,di->nkd', tangent, directions)
        projected[~mask] = -np.inf
        interior[start:stop] = np.all(np.max(projected, axis=1) >= config['interior_margin_m'], axis=1)
    return {'normals': normals, 'planar': planar, 'interior': interior}


def _frame_geometry(station, frame, config):
    # Cache once per station/frame, not once per candidate pair.
    if station['local_geometry'][frame] is None:
        station['local_geometry'][frame] = _local_geometry(station['frames'][frame], config)
    return station['local_geometry'][frame]


def _footprint(points, plane):
    """Finite observed patch footprint; no infinite plane extrapolation."""
    normal = plane['normal']
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    first = np.cross(normal, axis)
    first /= np.linalg.norm(first)
    basis = np.column_stack([first, np.cross(normal, first)])
    try:
        hull = ConvexHull((points-plane['center']) @ basis)
    except QhullError:
        return None
    return {'basis': basis, 'equations': hull.equations}


def _station(raw, config):
    if len(raw) < 3:
        raise ValueError('at least three distinct temporally ordered raw frames required')
    frame_indices = [0, len(raw) // 2, len(raw) - 1]
    frames = [_xyz(raw[index], config) for index in frame_indices]
    groups = [_groups(points, config['patch_size_m']) for points in frames]
    patches, packed, owners, original_indices = [], [], [], []
    for key, indices in groups[1].items():
        if len(indices) < config['minimum_target_points']:
            continue
        mid = _plane(frames[1][indices])
        if (mid['rms_m'] > config['maximum_plane_rms_m'] or
                mid['ratio'] > config['maximum_plane_ratio'] or
                mid['second_eigenvalue'] < config['minimum_second_eigenvalue']):
            continue
        planes = [None, mid, None]
        for frame in (0, 2):
            endpoint = groups[frame].get(key, [])
            if len(endpoint) < config['minimum_endpoint_target_points']:
                break
            plane = _plane(frames[frame][endpoint])
            angle = np.degrees(np.arccos(np.clip(abs(plane['normal'] @ mid['normal']), 0., 1.)))
            offset = abs((plane['center'] - mid['center']) @ mid['normal'])
            if (plane['rms_m'] > config['maximum_endpoint_plane_rms_m'] or
                    plane['ratio'] > config['maximum_plane_ratio'] or
                    plane['second_eigenvalue'] < config['minimum_second_eigenvalue'] or
                    angle > config['maximum_plane_angle_deg'] or offset > config['maximum_plane_offset_m']):
                break
            if plane['normal'] @ mid['normal'] < 0:
                plane['normal'] *= -1
            planes[frame] = plane
        if any(plane is None for plane in planes):
            continue
        footprint = _footprint(frames[1][indices], mid)
        if footprint is None:
            continue
        patch_id = len(patches)
        patches.append({'patch_id': patch_id, 'key': list(key), 'planes': planes,
                        'footprint': footprint,
                        'spatial_group': 'train' if _parity(mid['center'], config['checkerboard_m']) == 0 else 'holdout'})
        packed.append(frames[1][indices])
        owners.append(np.full(len(indices), patch_id, dtype=int))
        original_indices.append(indices)
    points = np.concatenate(packed) if packed else np.empty((0, 3))
    return {'frames': frames, 'frame_indices': frame_indices, 'patches': patches,
            'local_geometry': [None, None, None],
            'middle_indices': np.concatenate(original_indices) if original_indices else np.empty(0, dtype=int),
            'points': points, 'owners': np.concatenate(owners) if owners else np.empty(0, dtype=int),
            'tree': cKDTree(points) if len(points) else None}


def _transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _same_side(patch, origin, margin):
    distances = []
    for plane in patch['planes']:
        target_distance = float(-plane['center'] @ plane['normal'])
        source_distance = float((origin - plane['center']) @ plane['normal'])
        distances.append([target_distance, source_distance])
        if min(abs(target_distance), abs(source_distance)) <= margin or target_distance * source_distance <= 0:
            return False, distances
    return True, distances


def _separated(patches, config):
    selected = []
    for patch in sorted(patches, key=lambda p: tuple(p['planes'][1]['center'])):
        center = patch['planes'][1]['center']
        if all(np.linalg.norm(center - other) >= config['minimum_patch_separation_m'] for other in selected):
            selected.append(center)
    if len(selected) < config['minimum_patches']:
        return False
    centers = np.asarray(selected)
    return np.linalg.norm(np.ptp(centers, axis=0)) >= config['minimum_extent_m']


def _fixed_matches(target, points, relative, permitted, config, source_geometry=None, audit=None):
    if target['tree'] is None or not len(points):
        missing = np.full(len(points), -1, dtype=int)
        return missing, missing.copy()
    predicted = _transform(points, relative)
    distance, ids = target['tree'].query(predicted, k=1)
    owner = target['owners'][ids].copy()
    owner[(distance > config['maximum_correspondence_m']) | ~np.isin(owner, list(permitted))] = -1
    counts = {'distance_and_side_support': int(np.count_nonzero(owner >= 0))}
    if source_geometry is None:
        source_geometry = _local_geometry(points, config)
    target_geometry = _frame_geometry(target, 1, config)
    target_ids = target['middle_indices'][ids]
    valid = (source_geometry['planar'] & source_geometry['interior'] &
             target_geometry['planar'][target_ids] & target_geometry['interior'][target_ids])
    owner[~valid] = -1
    counts['bilateral_local_planarity_and_interior_support'] = int(np.count_nonzero(owner >= 0))
    source_normals = source_geometry['normals'] @ relative[:3, :3].T
    target_normals = target_geometry['normals'][target_ids]
    cosine = np.cos(np.radians(config['maximum_local_normal_angle_deg']))
    owner[np.abs(np.einsum('ij,ij->i', source_normals, target_normals)) < cosine] = -1
    for patch_id in sorted(permitted):
        selected = np.flatnonzero(owner == patch_id)
        if not len(selected):
            continue
        patch = target['patches'][patch_id]
        plane = patch['planes'][1]
        aligned = ((np.abs(source_normals[selected] @ plane['normal']) >= cosine) &
                   (np.abs(target_normals[selected] @ plane['normal']) >= cosine))
        owner[selected[~aligned]] = -1
    counts['bilateral_normal_agreement'] = int(np.count_nonzero(owner >= 0))
    for patch_id in sorted(permitted):
        selected = np.flatnonzero(owner == patch_id)
        if not len(selected):
            continue
        patch = target['patches'][patch_id]
        footprint = patch['footprint']
        tangent = (predicted[selected]-patch['planes'][1]['center']) @ footprint['basis']
        halfspaces = tangent @ footprint['equations'][:, :2].T + footprint['equations'][:, 2]
        interior = np.all(halfspaces <= -config['interior_margin_m'], axis=1)
        owner[selected[~interior]] = -1
    counts['finite_target_footprint_interior'] = int(np.count_nonzero(owner >= 0))
    if audit is not None:
        audit.update(counts)
    return owner, ids


def _normal_information(patches):
    normals = np.asarray([patch['planes'][1]['normal'] for patch in patches])
    matrix = normals.T @ normals / max(1, len(normals)) if len(normals) else np.zeros((3, 3))
    values, vectors = np.linalg.eigh(matrix)
    rank = int(np.sum(values >= max(1.e-12, values[-1] * .05)))
    return {'normal_gram': matrix.tolist(), 'eigenvalues': values.tolist(), 'eigenvectors': vectors.tolist(),
            'normal_rank': rank, 'six_dof_accuracy_proven': False,
            'scope': 'only measured plane-normal residuals; plane counts are not independent pose dimensions'}


def _pack(target, source_points, owners, observed_indices, patch_ids, target_frame, config):
    source, centers, normals, ids, observations = [], [], [], [], []
    for patch_id in sorted(patch_ids):
        indices = np.flatnonzero(owners == patch_id)
        if len(indices) < config['minimum_source_patch_points']:
            continue
        if len(indices) > config['maximum_points_per_patch']:
            indices = indices[np.linspace(0, len(indices)-1, config['maximum_points_per_patch'], dtype=int)]
        plane = target['patches'][patch_id]['planes'][target_frame]
        source.append(source_points[indices])
        observations.append(target['points'][observed_indices[indices]])
        centers.append(np.repeat(plane['center'][None, :], len(indices), axis=0))
        normals.append(np.repeat(plane['normal'][None, :], len(indices), axis=0))
        ids.append(np.full(len(indices), patch_id, dtype=int))
    if not source:
        return {'source_points': np.empty((0, 3)), 'target_points': np.empty((0, 3)),
                'target_normals': np.empty((0, 3)), 'target_observed_points': np.empty((0, 3)),
                'weights': np.empty(0), 'patch_ids': np.empty(0, dtype=int)}
    patch_ids_array = np.concatenate(ids)
    weights = np.concatenate([np.full(len(index), 1. / np.sqrt(len(ids)*len(index))) for index in ids])
    return {'source_points': np.concatenate(source), 'target_points': np.concatenate(centers),
            'target_normals': np.concatenate(normals), 'target_observed_points': np.concatenate(observations),
            'weights': weights, 'patch_ids': patch_ids_array}


def _propose(target, source, relative, config, audit=None):
    permitted, side_evidence = set(), {}
    for patch in target['patches']:
        valid, distances = _same_side(patch, relative[:3, 3], config['minimum_sensor_plane_distance_m'])
        if valid:
            permitted.add(patch['patch_id'])
            side_evidence[patch['patch_id']] = distances
    # This proposal stage deliberately does not query first/last source frames.
    source_middle = source['frames'][1]
    selection_audit = {}
    owner, observed_indices = _fixed_matches(target, source_middle, relative, permitted, config,
                                            _frame_geometry(source, 1, config), selection_audit)
    if audit is not None:
        audit.update(selection_audit)
    counts = np.bincount(owner[owner >= 0], minlength=len(target['patches']))
    supported = [patch for patch in target['patches'] if counts[patch['patch_id']] >= config['minimum_source_patch_points']]
    train = [patch for patch in supported if patch['spatial_group'] == 'train']
    holdout = [patch for patch in supported if patch['spatial_group'] == 'holdout']
    if not _separated(train, config) or not _separated(holdout, config):
        return None
    return {'owner': owner, 'observed_indices': observed_indices, 'train': train, 'holdout': holdout,
            'selection_audit': selection_audit,
            'side_evidence': side_evidence, 'support_points': int(sum(counts[p['patch_id']] for p in supported)),
            'support_patches': len(supported)}


def _middle_verifiability(train, middle_holdout, patches, relative, config):
    """Decide whether the frozen middle geometry could support validation.

    This is pre-optimization selection on acquisition data, not held-out truth.
    Source endpoints and proposed optimized poses are deliberately absent from
    the API. A pair near the noise boundary is neither a clear correction witness
    nor an already-compatible pair. Reject it without freeing shortlist slots.
    """
    sigma = config['sigma_m']
    margin = config['minimum_holdout_improvement_m']
    by_id = {patch['patch_id']: patch for patch in patches}
    rows, biased, compatible = [], {'train': [], 'holdout': []}, []
    missing = {}
    for group, data in (('train', train), ('holdout', middle_holdout)):
        required = [patch['patch_id'] for patch in patches if patch['spatial_group'] == group]
        missing[group] = [int(patch_id) for patch_id in required
                          if np.count_nonzero(data['patch_ids'] == patch_id) < config['minimum_source_patch_points']]
        values = np.einsum('ij,ij->i', _transform(data['source_points'], relative)-data['target_points'],
                           data['target_normals'])
        for patch_id in sorted(np.unique(data['patch_ids'])):
            statistics = _statistics(values[data['patch_ids'] == patch_id])
            noise_compatible = _noise_compatible(statistics, sigma)
            # Subtracting lidar coordinates can place an exactly-on-boundary
            # residual a few ulps above the bound. Do not count it as a witness.
            above_margin = statistics['median_abs_m'] > sigma + margin + 1.e-12
            if above_margin:
                biased[group].append(by_id[patch_id])
            compatible.append(noise_compatible)
            rows.append({'patch_id': int(patch_id), 'spatial_group': group, 'before': statistics,
                         'before_noise_compatible': noise_compatible,
                         'bias_above_noise_and_improvement_margin': above_margin})
    complete = not any(missing.values())
    all_compatible = bool(rows) and complete and all(compatible)
    separated = {group: bool(_separated(selected, config)) for group, selected in biased.items()}
    correction_witnesses = complete and all(separated.values())
    passed = all_compatible or correction_witnesses
    return {'passed': passed,
            'mode': 'compatibility' if all_compatible else 'correction' if correction_witnesses else 'insufficient_evidence',
            'scope': 'middle_frame_preoptimization_verifiability_screen_not_independent_validation',
            'sigma_m': sigma, 'compatibility_median_abs_limit_m': sigma,
            'compatibility_p90_abs_limit_m': 2*sigma,
            'required_bias_strictly_greater_than_m': sigma+margin,
            'numeric_bias_comparison_tolerance_m': 1.e-12,
            'minimum_holdout_improvement_m': margin,
            'minimum_spatial_patches_per_group': config['minimum_patches'],
            'missing_or_insufficient_middle_patch_ids': missing,
            'biased_patch_ids': {group: [int(p['patch_id']) for p in selected] for group, selected in biased.items()},
            'biased_patches_spatially_separated': separated,
            'all_preselected_patches_noise_compatible': all_compatible, 'patches': rows,
            'uses_source_endpoint_correspondences_or_residuals': False,
            'uses_optimized_poses': False, 'changes_final_validation_thresholds': False}


def collect_constraints(nodes, poses, cache, args):
    """Return fixed factors and an audit; caller already chose a connected mode.

    ``cache.raw_frames(node.cloud)`` returns temporally ordered XYZ arrays. All
    vectors in factors use source/target lidar coordinates (not world vectors).
    The optimizer's residual is ``n_target dot(inv(Pt) @ Ps @ x_source - p_target)``.
    ``weights`` multiply residuals and sum(weights**2)==1 per factor.
    """
    config = _config(args)
    audit = {'schema_version': 1, 'constraint_type': 'stable_structure_directional',
             'scope': 'conditional_refinement_of_existing_connected_geometric_mode',
             'establishes_connectivity': False, 'resolves_graph_ambiguity': False,
             'independent_loop_closures': 0, 'six_dof_accuracy_proven': False,
             'parameters': config, 'stations': [], 'candidate_pairs': [], 'selected_pairs': [],
             'shortlisted_pairs': [], 'rejected_pairs': [],
             'middle_evidence_rejections_refilled_from_lower_ranks': False,
             'coverage_rejections_refilled_from_lower_ranks': False}
    if config['maximum_pairs'] <= 0:
        audit['status'] = 'disabled_by_pair_budget'
        return [], audit
    poses = np.asarray(poses, dtype=float)
    if poses.shape != (len(nodes), 4, 4) or not np.isfinite(poses).all():
        raise ValueError('one finite 4x4 existing pose per node required')
    stations, bounds = {}, {}
    for node in nodes:
        try:
            station = _station(cache.raw_frames(node.cloud), config)
        except ValidationBackendError:
            raise
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            audit['stations'].append({'index': node.index, 'status': 'raw_frames_unavailable_or_invalid', 'reason': str(error)})
            continue
        stations[node.index] = station
        world = _transform(station['frames'][1], poses[node.index])
        if len(world):
            bounds[node.index] = (world.min(axis=0), world.max(axis=0))
        audit['stations'].append({'index': node.index, 'status': 'prepared',
                                  'stable_target_patches': len(station['patches']),
                                  'middle_points': len(station['frames'][1])})
    candidates = []
    for target, source in combinations(nodes, 2):
        a, b = target.index, source.index
        if a not in bounds or b not in bounds:
            continue
        separation = abs(int(source.order_index)-int(target.order_index))
        if target.session == source.session and separation < config['minimum_order_separation']:
            continue
        # AABB overlap is of observed world geometry, not sensor-origin distance.
        if np.any(np.minimum(bounds[a][1], bounds[b][1]) + config['maximum_correspondence_m'] <
                  np.maximum(bounds[a][0], bounds[b][0])):
            continue
        relative = np.linalg.inv(poses[a]) @ poses[b]
        points = stations[b]['frames'][1]
        if len(points) > config['maximum_probe_points']:
            points = points[np.linspace(0, len(points)-1, config['maximum_probe_points'], dtype=int)]
        if stations[a]['tree'] is None:
            continue
        distance, _ = stations[a]['tree'].query(_transform(points, relative), k=1)
        support = int(np.count_nonzero(distance <= config['maximum_correspondence_m']))
        if support < config['minimum_patches'] * 5:
            continue
        candidates.append((support / max(1, len(points)), separation, a, b, relative))
    # Limited full middle-frame queries; endpoint source frames cannot influence ranking.
    # Long separated revisits can have much less whole-cloud overlap than
    # nearby forward-looking scans. Do not let dense near neighbors exhaust
    # the budget before those revisits are examined.
    candidates.sort(key=lambda item: (-item[1], -item[0], item[2], item[3]))
    probe_budget = max(config['maximum_pairs'], config['maximum_pairs']*8)
    proposals = []
    for _, separation, a, b, relative in candidates[:probe_budget]:
        selection_audit = {}
        proposal = _propose(stations[a], stations[b], relative, config, selection_audit)
        audit['candidate_pairs'].append({'target': a, 'source': b, 'order_separation': separation,
                                         'middle_correspondence_selection': selection_audit,
                                         'status': 'proposed' if proposal else 'insufficient_same_side_spatial_support'})
        if proposal:
            proposals.append((proposal['support_patches'], separation, proposal['support_points'], a, b, relative, proposal))
    proposals.sort(key=lambda item: (-item[1], -item[0], -item[2], item[3], item[4]))
    constraints, degrees = [], defaultdict(int)
    shortlisted_count = 0
    for _, separation, _, a, b, relative, proposal in proposals:
        if shortlisted_count >= config['maximum_pairs']:
            break
        if max(degrees[a], degrees[b]) >= config['maximum_pairs_per_station']:
            continue
        # Freeze the geometric shortlist and reserve its budgets before looking
        # at source endpoint availability. A rejected pair cannot free a slot
        # or station degree for a more favorable lower-ranked replacement.
        shortlisted_count += 1
        degrees[a] += 1
        degrees[b] += 1
        audit['shortlisted_pairs'].append({'target': a, 'source': b, 'rank': shortlisted_count,
                                           'order_separation': separation})
        target, source = stations[a], stations[b]
        train_ids = {patch['patch_id'] for patch in proposal['train']}
        held_ids = {patch['patch_id'] for patch in proposal['holdout']}
        train = _pack(target, source['frames'][1], proposal['owner'], proposal['observed_indices'], train_ids, 1, config)
        middle_holdout = _pack(target, source['frames'][1], proposal['owner'], proposal['observed_indices'], held_ids, 1, config)
        middle_evidence = _middle_verifiability(train, middle_holdout, proposal['train'] + proposal['holdout'], relative, config)
        if not middle_evidence['passed']:
            audit['rejected_pairs'].append({
                'target': a, 'source': b, 'rank': shortlisted_count,
                'reason': 'middle_evidence_insufficient_for_conditional_validation',
                'middle_verifiability': middle_evidence,
                'whole_pair_removed_before_optimizer': True, 'replacement_from_lower_rank': False,
                'source_endpoint_correspondences_evaluated': False})
            continue
        preregistration = {
            'role': middle_evidence['mode'],
            'correction_holdout_patch_ids': middle_evidence['biased_patch_ids']['holdout'].copy(),
            'correction_training_patch_ids': middle_evidence['biased_patch_ids']['train'].copy(),
            'reference': 'initial_middle_fixed_correspondences',
            'witnesses_frozen_before_optimization': True,
            'uses_source_endpoint_residuals': False,
            'compatibility_may_upgrade_to_correction': False}
        held = []
        for endpoint in (0, 2):
            endpoint_selection = {}
            owner, observed_indices = _fixed_matches(target, source['frames'][endpoint], relative, held_ids, config,
                                                     _frame_geometry(source, endpoint, config), endpoint_selection)
            packed = _pack(target, source['frames'][endpoint], owner, observed_indices, held_ids, endpoint, config)
            support_counts = {patch_id: int(np.count_nonzero(owner == patch_id)) for patch_id in sorted(held_ids)}
            missing = [patch_id for patch_id, count in support_counts.items()
                       if count < config['minimum_source_patch_points']]
            packed.update(frame_index=source['frame_indices'][endpoint], target_frame_index=target['frame_indices'][endpoint],
                          required_patch_ids=sorted(held_ids), source_patch_support_counts=support_counts,
                          geometric_selection=endpoint_selection,
                          missing_or_insufficient_patch_ids=missing)
            held.append(packed)
        if any(endpoint['missing_or_insufficient_patch_ids'] for endpoint in held):
            audit['rejected_pairs'].append({
                'target': a, 'source': b, 'rank': shortlisted_count,
                'reason': 'preselected_holdout_patch_missing_or_insufficient',
                'required_holdout_patch_ids': sorted(held_ids),
                'minimum_source_points_per_patch': config['minimum_source_patch_points'],
                'endpoint_missing_patch_ids': [endpoint['missing_or_insufficient_patch_ids'] for endpoint in held],
                'endpoint_patch_support_counts': [endpoint['source_patch_support_counts'] for endpoint in held],
                'endpoint_residuals_used_for_selection': False,
                'middle_verifiability': middle_evidence,
                'validation_preregistration': preregistration,
                'whole_pair_removed_before_optimizer': True, 'replacement_from_lower_rank': False})
            continue
        patches = proposal['train'] + proposal['holdout']
        factor = {'target': a, 'source': b, 'kind': 'stable_structure_directional',
                  'scope': audit['scope'], 'sigma_m': config['sigma_m'],
                  'initial_relative_pose': relative.copy(), 'order_separation': separation,
                  **train, 'holdout': held,
                  'middle_verifiability': middle_evidence,
                  'validation_preregistration': preregistration,
                  'correspondence_selection_policy': {
                      'middle_geometry_selects_patches': True,
                      'bilateral_local_planarity_and_normal_agreement': True,
                      'maximum_local_normal_angle_deg': config['maximum_local_normal_angle_deg'],
                      'local_radius_m': config['local_normal_radius_m'],
                      'finite_target_footprint_margin_m': config['interior_margin_m'],
                      'source_endpoint_residuals_used': False,
                      'different_overlapping_parallel_faces_disambiguated': False},
                  'required_holdout_patch_ids': sorted(held_ids),
                  'holdout_support_policy': {'selection_frame': 'middle', 'all_preselected_patches_required': True,
                                             'minimum_source_points_per_patch': config['minimum_source_patch_points'],
                                             'missing_patch_is_unknown_not_passed': True},
                  'finite_observation_support_policy': {'maximum_correspondence_m': config['maximum_correspondence_m'],
                       'minimum_source_points_per_patch': config['minimum_source_patch_points'],
                       'target_observation_frame': 'middle', 'reassociate_after_optimization': False,
                       'applies_to_training_and_both_endpoints': True, 'adds_optimizer_residual': False},
                  'patches': [{'patch_id': patch['patch_id'], 'key': patch['key'],
                               'center': patch['planes'][1]['center'].copy(),
                               'normal': patch['planes'][1]['normal'].copy(), 'spatial_group': patch['spatial_group'],
                               'sensor_signed_distances_m': proposal['side_evidence'][patch['patch_id']]}
                              for patch in patches],
                  'normal_information': _normal_information(proposal['train']),
                  'uses_source_endpoint_residuals_for_selection': False,
                  'independent_validation': False, 'establishes_connectivity': False}
        constraints.append(factor)
        audit['selected_pairs'].append({'target': a, 'source': b, 'training_points': len(train['source_points']),
                                        'training_patches': len(train_ids), 'held_out_patches': len(held_ids),
                                        'endpoint_points': [len(row['source_points']) for row in held],
                                        'required_holdout_patch_ids': sorted(held_ids),
                                        'endpoint_missing_patch_ids': [row['missing_or_insufficient_patch_ids'] for row in held],
                                        'endpoint_patch_support_counts': [row['source_patch_support_counts'] for row in held],
                                        'middle_correspondence_selection': proposal['selection_audit'],
                                        'middle_verifiability': middle_evidence,
                                        'validation_preregistration': preregistration,
                                        'normal_rank': factor['normal_information']['normal_rank']})
    status = ('collected' if constraints else
              'no_verifiable_constraints' if any(row['reason'] == 'middle_evidence_insufficient_for_conditional_validation'
                                                for row in audit['rejected_pairs']) else
              'no_complete_holdout_constraints' if audit['rejected_pairs'] else 'no_supported_constraints')
    audit.update(status=status,
                 candidate_probe_budget=probe_budget, coarse_candidate_count=len(candidates),
                 shortlisted_count=shortlisted_count, count=len(constraints))
    return constraints, audit


def _residuals(data, poses, target, source):
    relative = np.linalg.inv(poses[target]) @ poses[source]
    return np.einsum('ij,ij->i', _transform(np.asarray(data['source_points']), relative) -
                     np.asarray(data['target_points']), np.asarray(data['target_normals']))


def _statistics(values):
    if not len(values):
        return {'count': 0}
    return {'count': len(values), 'signed_median_m': float(np.median(values)),
            'median_abs_m': float(np.median(np.abs(values))),
            'p90_abs_m': float(np.percentile(np.abs(values), 90)),
            'rmse_m': float(np.sqrt(np.mean(values**2)))}


def _noise_compatible(statistics, sigma):
    """Conservative noise-scale bounds, not evidence of an improvement.

    For zero-mean Gaussian residuals median(abs(r)) is about 0.674 sigma
    and P90(abs(r)) about 1.645 sigma. Bounds of sigma and 2 sigma allow
    ordinary measurement scatter without granting arbitrary initial bias.
    """
    return (statistics['count'] > 0 and statistics['median_abs_m'] <= sigma and
            statistics['p90_abs_m'] <= 2 * sigma)


def _fixed_observation_support(data, before, after, target, source, required_ids, maximum_distance, minimum_points):
    """Check the frozen observed neighborhoods without creating a new residual.

    A plane extends infinitely, while its measured target support does not. In
    particular, normal residual zero does not license an arbitrarily large
    tangential slide. These checks never rematch points or change patch owners.
    """
    result = {'passed': False, 'maximum_correspondence_m': maximum_distance,
              'minimum_source_points_per_patch': minimum_points,
              'required_patch_ids': sorted(required_ids), 'target_observation_frame': 'middle',
              'reassociated': False, 'used_as_optimizer_residual': False,
              'patches': [], 'rejection_reasons': []}
    if 'target_observed_points' not in data:
        result['rejection_reasons'].append('fixed_target_observations_missing')
        return result
    points = np.asarray(data['source_points'], dtype=float)
    observed = np.asarray(data['target_observed_points'], dtype=float)
    owners = np.asarray(data['patch_ids'])
    if (points.ndim != 2 or points.shape[1:] != (3,) or observed.shape != points.shape or
            owners.shape != (len(points),) or not np.isfinite(observed).all() or not np.isfinite(points).all()):
        result['rejection_reasons'].append('invalid_fixed_observation_arrays')
        return result
    relative_before = np.linalg.inv(before[target]) @ before[source]
    relative_after = np.linalg.inv(after[target]) @ after[source]
    old = np.linalg.norm(_transform(points, relative_before) - observed, axis=1)
    new = np.linalg.norm(_transform(points, relative_after) - observed, axis=1)
    initial_bad, final_bad = [], []
    for patch_id in sorted(required_ids):
        selected = owners == patch_id
        old_dist, new_dist = old[selected], new[selected]
        old_supported = int(np.count_nonzero(old_dist <= maximum_distance))
        new_supported = int(np.count_nonzero(new_dist <= maximum_distance))
        if old_supported < minimum_points:
            initial_bad.append(patch_id)
        if new_supported < minimum_points:
            final_bad.append(patch_id)
        row = {'patch_id': patch_id, 'evaluated_points': int(np.count_nonzero(selected)),
               'initial_supported_points': old_supported, 'final_supported_points': new_supported,
               'initial_over_distance_points': int(len(old_dist)-old_supported),
               'final_over_distance_points': int(len(new_dist)-new_supported)}
        if len(old_dist):
            row.update(initial_distance_m={'median': float(np.median(old_dist)),
                                          'maximum': float(np.max(old_dist))},
                       final_distance_m={'median': float(np.median(new_dist)),
                                        'maximum': float(np.max(new_dist))})
        result['patches'].append(row)
    result['initial_insufficient_patch_ids'] = initial_bad
    result['final_insufficient_patch_ids'] = final_bad
    result['initial_supported_points'] = sum(row['initial_supported_points'] for row in result['patches'])
    result['final_supported_points'] = sum(row['final_supported_points'] for row in result['patches'])
    result['initial_over_distance_points'] = sum(row['initial_over_distance_points'] for row in result['patches'])
    result['final_over_distance_points'] = sum(row['final_over_distance_points'] for row in result['patches'])
    if not required_ids:
        result['rejection_reasons'].append('required_patch_ids_missing')
    if initial_bad:
        result['rejection_reasons'].append('initial_fixed_observation_support_insufficient')
    if final_bad:
        result['rejection_reasons'].append('updated_pose_left_fixed_observation_support')
    result['passed'] = not result['rejection_reasons']
    return result


def validate_constraints(constraints, before, after, args):
    """Test frozen held-out correspondences; never certify a full pose or map."""
    config = _config(args)
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    result = {'passed': False, 'scope': 'conditional_raw_frame_and_spatial_replication',
              'independent_validation': False, 'six_dof_accuracy_proven': False,
              'establishes_connectivity': False, 'pairs': [], 'rejection_reasons': []}
    if not constraints:
        result['rejection_reasons'].append('no_constraints')
        return result
    if before.shape != after.shape or not np.isfinite(before).all() or not np.isfinite(after).all():
        result['rejection_reasons'].append('invalid_poses')
        return result
    for factor in constraints:
        sigma = max(.05, float(factor.get('sigma_m', config['sigma_m'])))
        improvement = float(_value(args, 'minimum_structure_holdout_improvement', .4 * sigma))
        worsening = float(_value(args, 'maximum_structure_holdout_worsening', .1 * sigma))
        row = {'target': factor['target'], 'source': factor['source'], 'passed': False,
               'normal_information': factor['normal_information'], 'endpoints': [], 'rejection_reasons': [],
               'sigma_m': sigma, 'compatibility_median_abs_limit_m': sigma,
               'compatibility_p90_abs_limit_m': 2 * sigma,
               'minimum_improvement_m': improvement, 'maximum_median_worsening_m': worsening}
        required_ids = set(map(int, factor.get('required_holdout_patch_ids',
                           [patch['patch_id'] for patch in factor['patches'] if patch['spatial_group'] == 'holdout'])))
        minimum_support = max(config['minimum_source_patch_points'], int(
            factor.get('holdout_support_policy', {}).get('minimum_source_points_per_patch', config['minimum_source_patch_points'])))
        row['required_holdout_patch_ids'] = sorted(required_ids)
        row['minimum_source_points_per_patch'] = minimum_support
        finite_policy = factor.get('finite_observation_support_policy', {})
        maximum_distance = min(config['maximum_correspondence_m'],
                               float(finite_policy.get('maximum_correspondence_m', config['maximum_correspondence_m'])))
        finite_minimum = max(minimum_support, int(finite_policy.get('minimum_source_points_per_patch', minimum_support)))
        training_ids = {int(patch['patch_id']) for patch in factor['patches'] if patch['spatial_group'] == 'train'}
        # Production factors preregister their role and correction witnesses
        # from middle-frame BEFORE evidence. Endpoint outcomes cannot change
        # the question being tested or substitute more favorable witnesses.
        preregistration = factor.get('validation_preregistration')
        registered_role, registered_witnesses = None, set()
        if preregistration is not None or 'middle_verifiability' in factor:
            registration = preregistration if isinstance(preregistration, dict) else {}
            middle = factor.get('middle_verifiability', {})
            registered_role = registration.get('role')
            registered_witnesses = set(map(int, registration.get('correction_holdout_patch_ids', [])))
            registered_training = set(map(int, registration.get('correction_training_patch_ids', [])))
            registered_fields = {'role', 'reference', 'compatibility_may_upgrade_to_correction',
                                 'correction_holdout_patch_ids', 'correction_training_patch_ids'}
            valid = (registered_fields <= registration.keys() and
                     {'passed', 'mode', 'biased_patch_ids'} <= middle.keys() and
                     {'train', 'holdout'} <= middle.get('biased_patch_ids', {}).keys() and
                     registered_role in ('compatibility', 'correction') and
                     middle.get('passed') is True and middle.get('mode') == registered_role and
                     registration.get('reference') == 'initial_middle_fixed_correspondences' and
                     registration.get('compatibility_may_upgrade_to_correction') is False and
                     registered_witnesses <= required_ids and registered_training <= training_ids and
                     registered_witnesses == set(map(int, middle.get('biased_patch_ids', {}).get('holdout', []))) and
                     registered_training == set(map(int, middle.get('biased_patch_ids', {}).get('train', []))))
            if registered_role == 'correction':
                valid = valid and all(len(ids) >= config['minimum_patches']
                                      for ids in (registered_witnesses, registered_training))
            elif registered_role == 'compatibility':
                valid = valid and not registered_witnesses and not registered_training
            if not valid:
                row['rejection_reasons'].append('invalid_middle_validation_preregistration')
            row['validation_preregistration'] = registration
        training_support = _fixed_observation_support(factor, before, after, factor['target'], factor['source'],
                                                      training_ids, maximum_distance, finite_minimum)
        row['finite_observation_support'] = {'training': training_support, 'holdout': []}
        if not training_support['passed']:
            row['rejection_reasons'].append('training_fixed_observation_support_failed')
        improving_sets, supported_sets = [], []
        if len(factor['holdout']) < 2:
            row['rejection_reasons'].append('missing_temporal_endpoints')
        for endpoint in factor['holdout']:
            support = _fixed_observation_support(endpoint, before, after, factor['target'], factor['source'],
                                                required_ids, maximum_distance, finite_minimum)
            support['frame_index'] = endpoint['frame_index']
            row['finite_observation_support']['holdout'].append(support)
            if not support['passed']:
                row['rejection_reasons'].append('holdout_fixed_observation_support_failed')
            old = _residuals(endpoint, before, factor['target'], factor['source'])
            new = _residuals(endpoint, after, factor['target'], factor['source'])
            ids = np.asarray(endpoint['patch_ids'])
            old_stats, new_stats = _statistics(old), _statistics(new)
            packed_support = {patch_id: int(np.count_nonzero(ids == patch_id)) for patch_id in sorted(required_ids)}
            missing_ids = [patch_id for patch_id, count in packed_support.items() if count < minimum_support]
            patch_rows, improving = [], set()
            for patch_id in np.unique(ids):
                selected = ids == patch_id
                old_patch, new_patch = _statistics(old[selected]), _statistics(new[selected])
                delta = old_patch['median_abs_m'] - new_patch['median_abs_m']
                if delta >= improvement:
                    improving.add(int(patch_id))
                before_compatible = _noise_compatible(old_patch, sigma)
                after_compatible = _noise_compatible(new_patch, sigma)
                # Classify every frozen patch using BEFORE evidence only.
                # A compatible majority must neither hide a biased minority nor
                # be forced to improve by more than its original noise residual.
                exceeded = [metric for metric, limit in
                            (('median_abs_m', sigma), ('p90_abs_m', 2 * sigma))
                            if old_patch[metric] > limit]
                metric_improvement = {metric: old_patch[metric] - new_patch[metric]
                                      for metric in exceeded}
                noise_reasons = []
                if before_compatible and not after_compatible:
                    noise_reasons.append('compatible_patch_exceeded_absolute_noise_bounds')
                elif not before_compatible and any(value < improvement for value in metric_improvement.values()):
                    noise_reasons.append('biased_patch_metric_not_improved')
                newly_exceeded = [metric for metric, limit in
                                  (('median_abs_m', sigma), ('p90_abs_m', 2 * sigma))
                                  if old_patch[metric] <= limit and new_patch[metric] > limit]
                if newly_exceeded:
                    noise_reasons.append('previously_compatible_metric_exceeded_absolute_noise_bounds')
                row['rejection_reasons'].extend(noise_reasons)
                patch_rows.append({'patch_id': int(patch_id), 'before': old_patch, 'after': new_patch,
                                   'median_absolute_improvement_m': delta,
                                   'before_noise_compatible': before_compatible,
                                   'after_noise_compatible': after_compatible,
                                   'before_exceeded_metrics': exceeded,
                                   'newly_exceeded_metrics': newly_exceeded,
                                   'exceeded_metric_improvement_m': metric_improvement,
                                   'noise_class_rejection_reasons': noise_reasons})
            endpoint_result = {'frame_index': endpoint['frame_index'], 'before': old_stats,
                               'after': new_stats, 'patches': patch_rows,
                               'required_patch_ids': sorted(required_ids),
                               'evaluated_patch_support_counts': packed_support,
                               'source_patch_support_counts': endpoint.get('source_patch_support_counts', packed_support),
                               'missing_or_insufficient_patch_ids': missing_ids,
                               'preselected_patch_retention_fraction': (len(required_ids)-len(missing_ids))/len(required_ids) if required_ids else 0.}
            endpoint_result['before_noise_compatible'] = (
                _noise_compatible(old_stats, sigma) and
                all(_noise_compatible(patch['before'], sigma) for patch in patch_rows))
            endpoint_result['after_noise_compatible'] = (
                _noise_compatible(new_stats, sigma) and
                all(_noise_compatible(patch['after'], sigma) for patch in patch_rows))
            if len(patch_rows) < config['minimum_patches']:
                row['rejection_reasons'].append('insufficient_endpoint_spatial_support')
            elif (new_stats['median_abs_m'] > old_stats['median_abs_m'] + worsening or
                  new_stats['p90_abs_m'] > old_stats['p90_abs_m'] + 2* worsening):
                row['rejection_reasons'].append('heldout_frame_worsened')
            if missing_ids or not required_ids:
                row['rejection_reasons'].append('preselected_holdout_patch_missing_or_insufficient')
            # A small orthogonal patch must not be hidden by many parallel-wall
            # points, even if the whole-frame median/P90 remains unchanged.
            if any(patch['after']['median_abs_m'] > patch['before']['median_abs_m'] + worsening or
                   patch['after']['p90_abs_m'] > patch['before']['p90_abs_m'] + 2 * worsening
                   for patch in patch_rows):
                row['rejection_reasons'].append('heldout_patch_worsened')
            improving_sets.append(improving)
            supported_sets.append(set(map(int, np.unique(ids))))
            row['endpoints'].append(endpoint_result)
        endpoints_compatible = (len(row['endpoints']) >= 2 and
                                all(endpoint['before_noise_compatible'] for endpoint in row['endpoints']))
        already_compatible = (registered_role == 'compatibility' if registered_role is not None
                              else endpoints_compatible)
        if registered_role == 'compatibility' and not endpoints_compatible:
            row['rejection_reasons'].append('preregistered_compatibility_not_replicated_at_endpoints')
        row['validation_mode'] = 'compatibility' if already_compatible else 'improvement'
        biased = {patch['patch_id'] for endpoint in row['endpoints'] for patch in endpoint['patches']
                  if not patch['before_noise_compatible']}
        median_biased = {patch['patch_id'] for endpoint in row['endpoints'] for patch in endpoint['patches']
                         if patch['before']['median_abs_m'] > sigma}
        row['noise_partition'] = {'classified_from': 'before_pose_fixed_patch_endpoint_statistics',
                                  'compatible_patch_ids': sorted(required_ids - biased),
                                  'biased_patch_ids': sorted(biased),
                                  'median_biased_patch_ids': sorted(median_biased),
                                  'tail_only_biased_patch_ids': sorted(biased - median_biased),
                                  'pooled_median_improvement_used_for_acceptance': False}
        common = set.intersection(*improving_sets) if improving_sets else set()
        # Noise-only improvements cannot substitute for replicated improvement
        # of the patches which motivated a correction. Tail-only anomalies must
        # pass their P90 test, but do not invent a median-bias pose witness.
        common &= median_biased
        if preregistration is not None or 'middle_verifiability' in factor:
            common &= registered_witnesses
        supported = set.intersection(*supported_sets) if supported_sets else set()
        required = supported if already_compatible else common
        common_patches = [patch for patch in factor['patches'] if patch['patch_id'] in required]
        wrapped = [{'planes': [None, {'center': patch['center']}]} for patch in common_patches]
        if not _separated(wrapped, config):
            row['rejection_reasons'].append('insufficient_spatially_separated_compatible_support' if already_compatible
                                            else 'insufficient_spatially_separated_replicated_improvement')
        if already_compatible:
            if not all(endpoint['after_noise_compatible'] for endpoint in row['endpoints']):
                row['rejection_reasons'].append('compatible_pair_exceeded_absolute_noise_bounds')
        # Keep source/target on the same observed side after the proposed update too.
        relative = np.linalg.inv(after[factor['target']]) @ after[factor['source']]
        for patch in factor['patches']:
            dt = float(-np.asarray(patch['center']) @ np.asarray(patch['normal']))
            ds = float((relative[:3, 3] - patch['center']) @ np.asarray(patch['normal']))
            if min(abs(dt), abs(ds)) <= config['minimum_sensor_plane_distance_m'] or dt * ds <= 0:
                row['rejection_reasons'].append('updated_pose_changed_observed_surface_side')
                break
        row['replicated_improving_patch_ids'] = sorted(common)
        row['replicated_compatible_patch_ids'] = sorted(supported) if already_compatible else []
        row['rejection_reasons'] = sorted(set(row['rejection_reasons']))
        row['passed'] = not row['rejection_reasons']
        row['evidence_status'] = ('already_compatible' if already_compatible else 'improved') if row['passed'] else 'rejected'
        result['pairs'].append(row)
    result['passed'] = all(row['passed'] for row in result['pairs'])
    result['improved_pair_count'] = sum(row['evidence_status'] == 'improved' for row in result['pairs'])
    result['compatible_pair_count'] = sum(row['evidence_status'] == 'already_compatible' for row in result['pairs'])
    if not result['passed']:
        result['rejection_reasons'].append('one_or_more_selected_pairs_failed_conditional_holdout')
    return result
