"""Geometric source voting before voxel reduction, with explicit coverage evidence."""
from __future__ import annotations

import time
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree


def route_neighbourhood_diagnostic(rows, map_points, radius=20., spacing=5.):
    """Inspect inferred station-to-station chords, not an unrecorded trajectory."""
    groups = {}
    for row in rows:
        groups.setdefault(row['session'], []).append(row)
    samples = []
    for session, stations in groups.items():
        for index, station in enumerate(stations):
            start = np.asarray([float(station[key]) for key in ('x', 'y', 'z')])
            if index + 1 == len(stations):
                finish = start
                count = 1
                next_id = station['station_id']
            else:
                following = stations[index + 1]
                finish = np.asarray([float(following[key]) for key in ('x', 'y', 'z')])
                count = max(1, int(np.ceil(np.linalg.norm(finish - start) / spacing)))
                next_id = following['station_id']
            for offset in range(count):
                point = start + (finish - start) * offset / count
                samples.append({'session': session,
                    'between_station_ids': [station['station_id'], next_id],
                    'position': point.tolist()})
    positions = np.asarray([item['position'] for item in samples])
    if len(map_points):
        tree = cKDTree(map_points)
        counts = tree.query_ball_point(positions, radius, return_length=True)
        distances = tree.query(positions)[0]
        for item, count, distance in zip(samples, counts, distances):
            item.update(points_within_radius=int(count), nearest_surface_distance_m=float(distance))
    else:
        for item in samples:
            item.update(points_within_radius=0, nearest_surface_distance_m=None)
    return {'diagnostic_only': True, 'radius_m': radius, 'sample_spacing_m': spacing,
        'path_model': 'straight chords between consecutive stationary poses within each session',
        'limitation': 'Driving segments were not recorded. Chords may cut corners; this is not actual road-area coverage or a pass/fail gate.',
        'zero_surface_neighbourhood_samples': sum(item['points_within_radius'] == 0 for item in samples),
        'samples': samples}


NORMAL_POLICY = {'radius_m': .80, 'maximum_neighbours': 64,
    'minimum_neighbours': 6, 'maximum_plane_eigenvalue_ratio': .25,
    'minimum_angular_minor_std_deg': .025, 'minimum_angular_eigenvalue_ratio': .02,
    'angular_basis': 'two-dimensional tangent plane of each sensor viewing ray'}


def estimate_normals(points, origin=None, radius=.80, neighbours=64):
    """PCA only on neighbourhoods with measured two-dimensional ray coverage.

    Radial noise on one scan column can resemble a plane in Cartesian PCA.
    Project unit viewing rays into the query ray's tangent plane and require
    two angular dimensions before trusting the Cartesian normal. This check
    is invariant to a common rigid world-frame change. ``origin`` is the
    individual acquisition origin, not the canonical baseline-voting origin.
    """
    points = np.asarray(points, dtype=float)
    origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('normal estimation requires a finite sensor origin')
    result = np.full((len(points), 3), np.nan)
    if len(points) < 6:
        return result
    tree = cKDTree(points)
    count = min(neighbours, len(points))
    ray = points - origin
    ranges = np.linalg.norm(ray, axis=1)
    rays = ray / np.maximum(ranges[:, None], 1e-12)
    for start in range(0, len(points), 4096):
        query = points[start:start + 4096]
        distances, indices = tree.query(query, k=count, distance_upper_bound=radius)
        valid = np.isfinite(distances)
        neighbour = points[np.minimum(indices, len(points) - 1)]
        counts = valid.sum(axis=1)
        center = np.sum(neighbour * valid[:, :, None], axis=1) / np.maximum(counts[:, None], 1)
        delta = (neighbour - center[:, None, :]) * valid[:, :, None]
        covariance = np.einsum('nki,nkj->nij', delta, delta) / np.maximum(counts[:, None, None], 1)
        values, vectors = np.linalg.eigh(covariance)
        query_ray = rays[start:start + len(query)]
        neighbour_ray = rays[np.minimum(indices, len(points) - 1)]
        angular = neighbour_ray - np.sum(neighbour_ray * query_ray[:, None, :], axis=2)[:, :, None] * query_ray[:, None, :]
        angular_center = np.sum(angular * valid[:, :, None], axis=1) / np.maximum(counts[:, None], 1)
        angular_delta = (angular - angular_center[:, None, :]) * valid[:, :, None]
        angular_covariance = np.einsum('nki,nkj->nij', angular_delta, angular_delta) / np.maximum(counts[:, None, None], 1)
        angular_values = np.linalg.eigvalsh(angular_covariance)
        angular_ok = ((angular_values[:, 1] >= np.radians(.025) ** 2) &
                      (angular_values[:, 1] >= .02 * angular_values[:, 2]))
        usable = ((counts >= 6) & (values[:, 1] > 1e-7) &
                  (values[:, 0] <= .25 * np.maximum(values[:, 1], 1e-12)) &
                  (ranges[start:start + len(query)] > 1e-6) & angular_ok)
        block = result[start:start + len(query)]
        block[usable] = vectors[usable, :, 0]
    return result


def _geometric_vote_arrays(points, normals, pieces, trees, args):
    """Source-ordered support and non-centred bilateral surface residuals.

    The first array preserves each measured query coordinate. ``spread`` is
    the RMS of max(abs(delta dot query_normal), abs(delta dot target_normal))
    over supporting sources; missing normals use Euclidean residuals instead.
    Tangential sampling disagreement is reported separately. Parallel surface
    candidates require raw-ray verification and never directly set conflict.
    """
    session_ids = {code: i for i, code in enumerate(sorted({p['session_code'] for p in pieces}))}
    physical_ids = {code: i for i, code in enumerate(sorted({p['physical_code'] for p in pieces}))}
    count = len(points)
    if count > np.iinfo(np.uint32).max:
        raise ValueError('surface candidate spool requires uint32 query indices')
    mean = points
    value = np.zeros(count); observations = np.zeros(count)
    spread = np.zeros(count); node_count = np.zeros(count, dtype=np.uint32)
    physical_count = np.zeros(count, dtype=np.uint32); session_count = np.zeros(count, dtype=np.uint16)
    baseline = np.zeros(count); conflict = np.zeros(count, dtype=bool)
    unknown_normal_support = np.zeros(count, dtype=bool)
    insufficient_nearby = np.zeros(count, dtype=bool)
    normal_votes = np.zeros(count, dtype=np.uint32)
    cos_limit = np.cos(np.radians(args.support_normal_angle_deg))
    plane_limit = min(args.support_radius, args.maximum_static_spread)
    source_ends = np.cumsum([len(piece['points']) for piece in pieces])
    source_physical = np.asarray([physical_ids[piece['physical_code']] for piece in pieces])
    statistic_names = ('support_source_query_pairs', 'known_normal_support_pairs',
        'unknown_normal_support_pairs', 'bilateral_normal_squared_sum_m2',
        'unknown_euclidean_squared_sum_m2', 'tangential_sampling_squared_sum_m2',
        'ray_candidate_source_query_pairs', 'normal_distance_rejected_neighbour_pairs')
    totals = dict.fromkeys(statistic_names, 0)
    source_candidate_counts = np.zeros(len(pieces), dtype=np.uint64)
    source_lower = np.asarray([piece['_lower'] for piece in pieces])
    source_upper = np.asarray([piece['_upper'] for piece in pieces])
    progress_start = time.monotonic()
    progress_last = progress_start
    print(f'fusion voting: points=0/{count}', flush=True)

    def vote_block(first):
        last = min(count, first + 4096)
        query = points[first:last]; normal = normals[first:last]
        size = len(query)
        squares = np.zeros(size)
        stats = dict.fromkeys(statistic_names, 0)
        candidate_counts = np.zeros(len(pieces), dtype=np.uint64)
        query_physical = source_physical[np.searchsorted(
            source_ends, np.arange(first, last), side='right')]
        intensities = np.zeros(size); obs = np.zeros(size); votes = np.zeros(size, dtype=np.uint32)
        seen_session = np.zeros((len(session_ids), size), dtype=bool)
        seen_physical = np.zeros((len(physical_ids), size), dtype=bool)
        origin_min = np.full((size, 3), np.inf); origin_max = np.full((size, 3), -np.inf)
        uncertain_normals = np.zeros(size, dtype=bool)
        insufficient = np.zeros(size, dtype=bool)
        reliable_votes = np.zeros(size, dtype=np.uint32)
        # A disjoint block box cannot contain a selected point. Retain the
        # original source order so floating-point accumulation stays exact.
        block_lower = np.min(query, axis=0); block_upper = np.max(query, axis=0)
        candidates = np.flatnonzero(np.all(
            (source_lower <= block_upper) & (source_upper >= block_lower), axis=1))
        for source_index in candidates:
            piece = pieces[source_index]; tree = trees[source_index]
            selected = np.flatnonzero(np.all((query >= piece['_lower']) & (query <= piece['_upper']), axis=1))
            if not len(selected):
                continue
            target_points = piece['points']
            distance, indices = tree.query(query[selected], k=min(8, len(target_points)),
                                           distance_upper_bound=args.conflict_radius)
            distance = np.asarray(distance).reshape(len(selected), -1)
            indices = np.asarray(indices).reshape(len(selected), -1)
            finite = np.isfinite(distance)
            indices = np.minimum(indices, len(target_points) - 1)
            matched_points = target_points[indices]
            matched_normals = piece['_normals'][indices]
            qnormal = normal[selected, None, :]
            known = np.isfinite(qnormal).all(axis=2) & np.isfinite(matched_normals).all(axis=2)
            normal_agreement = np.abs(np.sum(qnormal * matched_normals, axis=2))
            compatible = (~known) | (normal_agreement >= cos_limit)
            delta = matched_points - query[selected, None, :]
            plane = np.maximum(np.abs(np.sum(delta * qnormal, axis=2)),
                               np.abs(np.sum(delta * matched_normals, axis=2)))
            supported = finite & (distance <= args.support_radius) & compatible & ((~known) | (plane <= plane_limit))
            rank = np.where(supported, distance, np.inf)
            winner = np.argmin(rank, axis=1)
            has_support = np.isfinite(rank[np.arange(len(selected)), winner])
            rows = selected[has_support]
            matches = indices[np.arange(len(selected)), winner][has_support]
            if len(rows):
                chosen = target_points[matches]
                relative = chosen - query[rows]
                chosen_known = known[np.arange(len(selected)), winner][has_support]
                euclidean_squared = np.sum(relative * relative, axis=1)
                normal_residual = plane[np.arange(len(selected)), winner][has_support]
                residual_squared = np.where(chosen_known, normal_residual ** 2,
                                            euclidean_squared)
                squares[rows] += residual_squared
                stats['support_source_query_pairs'] += len(rows)
                stats['known_normal_support_pairs'] += int(np.count_nonzero(chosen_known))
                stats['unknown_normal_support_pairs'] += int(np.count_nonzero(~chosen_known))
                stats['bilateral_normal_squared_sum_m2'] += float(np.sum(residual_squared[chosen_known]))
                stats['unknown_euclidean_squared_sum_m2'] += float(np.sum(euclidean_squared[~chosen_known]))
                stats['tangential_sampling_squared_sum_m2'] += float(np.sum(np.maximum(
                    0., euclidean_squared[chosen_known] - residual_squared[chosen_known])))
                intensities[rows] += piece['intensity'][matches]
                obs[rows] += piece['observations'][matches]
                votes[rows] += 1
                seen_session[session_ids[piece['session_code']], rows] = True
                seen_physical[physical_ids[piece['physical_code']], rows] = True
                origin_min[rows] = np.minimum(origin_min[rows], piece['origin'])
                origin_max[rows] = np.maximum(origin_max[rows], piece['origin'])
                uncertain_normals[rows] |= ~chosen_known
                reliable_votes[rows] += chosen_known
            # A parallel displaced surface is only a raw-ray test candidate.
            # This includes 5--12 cm normal offsets that fail plane support but
            # remain inside the Euclidean support radius. Real occluded/thin
            # structures must not be vetoed by the nearest-surface heuristic.
            normal_distance = np.abs(np.sum(delta * qnormal, axis=2))
            tangential = np.sqrt(np.maximum(0., distance * distance - normal_distance * normal_distance))
            # Unknown geometry is not contradictory geometry. A close point
            # from another scan can be a sparse sample on the same surface.
            # Still report unresolved nearby observations even where other
            # sources supply enough distance-based support to retain a point.
            insufficient[selected] |= (~has_support) & np.any(
                finite & (~known) & (distance > args.support_radius), axis=1)
            rejected_plane = finite & known & compatible & (plane > plane_limit)
            stats['normal_distance_rejected_neighbour_pairs'] += int(np.count_nonzero(
                rejected_plane & (distance <= args.support_radius)))
            suspicious = rejected_plane & (tangential <= args.support_radius)
            candidate_rows = selected[(~has_support) & np.any(suspicious, axis=1) &
                                      (query_physical[selected] != source_physical[source_index])]
            if len(candidate_rows):
                spool = getattr(args, 'surface_spool', None)
                if spool is None:
                    raise ValueError('parallel surface candidates require a raw-ray candidate spool')
                spool.append(int(source_index), np.asarray(candidate_rows + first, dtype=np.uint32))
                candidate_counts[source_index] += len(candidate_rows)
                stats['ray_candidate_source_query_pairs'] += len(candidate_rows)
        value[first:last] = intensities / np.maximum(votes, 1)
        observations[first:last] = obs
        # Never subtract the mean residual: a coherent same-direction normal
        # offset is measurement error, not a zero-variance agreement.
        spread[first:last] = np.sqrt(squares / np.maximum(votes, 1))
        node_count[first:last] = votes
        physical_count[first:last] = seen_physical.sum(axis=0)
        session_count[first:last] = seen_session.sum(axis=0)
        baseline[first:last] = np.max(origin_max - origin_min, axis=1)
        unknown_normal_support[first:last] = uncertain_normals
        insufficient_nearby[first:last] = insufficient
        normal_votes[first:last] = reliable_votes
        return last, stats, candidate_counts

    # Workers share read-only source trees and write disjoint output slices.
    # Submit only a bounded batch; no per-block point/tree copies or retained
    # full-size block results accumulate for hundred-million-point maps.
    workers = min(4, max(1, int(getattr(args, 'fusion_workers', 4))))

    def progress(result):
        nonlocal progress_last
        last, block_stats, block_candidate_counts = result
        # pool.map returns blocks in input order, keeping aggregate sums exact
        # between one and four workers without retaining point-sized metrics.
        for name in statistic_names:
            totals[name] += block_stats[name]
        source_candidate_counts[:] += block_candidate_counts
        if last == count or time.monotonic() - progress_last >= 30.:
            print(f'fusion voting: points={last}/{count} '
                  f'elapsed_s={time.monotonic() - progress_start:.1f}', flush=True)
            progress_last = time.monotonic()
    if workers == 1:
        for first in range(0, count, 4096):
            progress(vote_block(first))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch_first in range(0, count, 4096 * workers * 2):
                batch = range(batch_first, min(count, batch_first + 4096 * workers * 2), 4096)
                for last in pool.map(vote_block, batch):
                    progress(last)
    known_pairs = totals['known_normal_support_pairs']
    unknown_pairs = totals['unknown_normal_support_pairs']
    args.surface_vote_diagnostics = {
        'spread_metric': 'noncentred_rms_max_bilateral_point_to_plane_with_euclidean_unknown_fallback',
        'normal_residual_definition': 'max(abs((target-query) dot query_normal), abs((target-query) dot target_normal))',
        'spread_denominator': 'one nearest qualifying support per source, including the query source',
        'normal_residual_rms_m': float(np.sqrt(totals['bilateral_normal_squared_sum_m2'] / known_pairs)) if known_pairs else None,
        'unknown_euclidean_residual_rms_m': float(np.sqrt(totals['unknown_euclidean_squared_sum_m2'] / unknown_pairs)) if unknown_pairs else None,
        'tangential_sampling_rms_m': float(np.sqrt(totals['tangential_sampling_squared_sum_m2'] / known_pairs)) if known_pairs else None,
        'tangential_sampling_metric': 'rms_sqrt(max(0,euclidean_squared-minus_max_bilateral_normal_squared)); known-normal support only; diagnostic only',
        'normal_error_counts': {name: totals[name] for name in (
            'support_source_query_pairs', 'known_normal_support_pairs',
            'unknown_normal_support_pairs', 'normal_distance_rejected_neighbour_pairs')},
        'ray_candidate_source_query_pairs': totals['ray_candidate_source_query_pairs'],
        'ray_candidate_query_count_by_observer': source_candidate_counts.tolist(),
        'maximum_normal_residual_m': float(plane_limit),
        'maximum_static_spread_m': float(args.maximum_static_spread),
        'coordinates_policy': 'retain_original_measured_query_no_averaging_or_height_projection',
        'unknown_normal_policy': 'Euclidean residual fallback; not a surface precision confirmation',
    }
    return (mean, value, observations, spread, node_count, physical_count, session_count, baseline, conflict, unknown_normal_support, insufficient_nearby, normal_votes)


def _prepare_piece(piece, args):
    """Read one source only; the caller installs results in source order."""
    normal = piece.get('normals')
    if normal is None:
        normal = estimate_normals(piece['points'], origin=piece.get('sensor_origin', piece['origin']))
    lower = np.min(piece['points'], axis=0) - args.conflict_radius
    upper = np.max(piece['points'], axis=0) + args.conflict_radius
    return piece, normal, cKDTree(piece['points']), lower, upper


def _prepared_pieces(pieces, args):
    """Bound station-sized normal scratch and queued results independently of N."""
    workers = min(4, max(1, int(getattr(args, 'normal_workers', 4))))
    if workers == 1:
        for piece in pieces:
            yield _prepare_piece(piece, args)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for first in range(0, len(pieces), workers):
                batch = pieces[first:first + workers]
                for result in pool.map(lambda piece: _prepare_piece(piece, args), batch):
                    yield result


def geometric_fusion(pieces, args):
    """Each query surface earns at most one vote from each source node.

    Voxel keys do not decide whether different stations support each other.
    Normal-unresolved sparse points can earn distance-only support; coverage and
    minimum map size gates still apply, and this is not an observability proof.
    """
    pieces = [piece for piece in pieces if len(piece['points'])]
    if not pieces:
        raise ValueError('no points within the configured fusion range')
    points = np.concatenate([piece['points'] for piece in pieces])
    nodes = np.concatenate([np.full(len(p['points']), p['node_code'], dtype=np.int32) for p in pieces])
    normals = []
    trees = []
    progress_start = time.monotonic()
    progress_last = progress_start
    progress_points = 0
    print(f'fusion normals: nodes=0/{len(pieces)} points=0/{len(points)}', flush=True)
    for piece, normal, tree, lower, upper in _prepared_pieces(pieces, args):
        piece['_normals'] = np.asarray(normal)
        piece['_lower'] = lower
        piece['_upper'] = upper
        normals.append(normal)
        trees.append(tree)
        progress_points += len(piece['points'])
        if len(trees) % 25 == 0 or len(trees) == len(pieces) or time.monotonic() - progress_last >= 30.:
            print(f'fusion normals: nodes={len(trees)}/{len(pieces)} '
                  f'points={progress_points}/{len(points)} '
                  f'elapsed_s={time.monotonic() - progress_start:.1f}', flush=True)
            progress_last = time.monotonic()
    normals = np.concatenate(normals)
    from fusion_visibility import CandidateSpool, verify_candidates
    work_dir = getattr(args, 'surface_work_dir', None)
    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    previous_spool = getattr(args, 'surface_spool', None)
    with tempfile.TemporaryDirectory(prefix='fusion_surface_candidates_', dir=work_dir) as directory:
        spool = CandidateSpool(directory, len(pieces))
        args.surface_spool = spool
        try:
            (mean, value, observations, spread, node_count, physical_count, session_count, baseline, conflict, unknown_normal_support, insufficient_nearby, normal_votes) = _geometric_vote_arrays(
                points, normals, pieces, trees, args)
            conflict, ray_diagnostics = verify_candidates(
                spool, points, normals, nodes, pieces, trees, args)
            ray_source_candidate_count = ray_diagnostics.pop('ray_source_candidate_count')
            if np.shape(conflict) != (len(points),) or np.shape(ray_source_candidate_count) != (len(points),):
                raise ValueError('raw-ray verifier returned incompatible query arrays')
        finally:
            spool.cleanup()
            if previous_spool is None:
                del args.surface_spool
            else:
                args.surface_spool = previous_spool
    # Source trees remain live through raw-ray validation, then release indexes.
    del trees, tree
    count = len(points)
    print(f'fusion static voxel reduction: candidate_points={count}', flush=True)
    keep = (session_count >= args.minimum_sessions) & (physical_count >= args.minimum_physical_stations)
    keep &= (baseline >= args.minimum_viewpoint_baseline) & (spread <= args.maximum_static_spread) & (~conflict)
    confidence = ((1 - np.exp(-session_count.astype(float) / 1.5)) *
                  (1 - np.exp(-physical_count.astype(float) / 2.)) *
                  np.minimum(1., baseline / max(args.minimum_viewpoint_baseline, 1e-6)) *
                  np.exp(-.5 * (spread / args.maximum_static_spread) ** 2))
    selected = np.flatnonzero(keep)
    # Final voxel reduction chooses the best supported surface estimate rather
    # than averaging unrelated nearby surfaces into an invented point.
    keys = np.floor(mean[selected] / args.static_voxel).astype(np.int32)
    if len(selected):
        order = np.lexsort((spread[selected], -node_count[selected].astype(float),
                            -physical_count[selected].astype(float), keys[:, 2], keys[:, 1], keys[:, 0]))
        ordered_keys = keys[order]
        starts = np.r_[0, 1 + np.flatnonzero(np.any(ordered_keys[1:] != ordered_keys[:-1], axis=1))]
        selected = selected[order[starts]]
        keys = ordered_keys[starts]
        del order, ordered_keys, starts
    candidate_keys = np.floor(points / args.static_voxel).astype(np.int32)
    print(f'fusion station/tile coverage: candidate_points={count} nodes={len(pieces)}', flush=True)
    station_coverage = []
    for piece in pieces:
        mask = nodes == piece['node_code']
        station_coverage.append({'node_id': int(piece['node_code']),
            'candidate_points': int(np.count_nonzero(mask)), 'supported_points': int(np.count_nonzero(keep & mask)),
            'supported_fraction': float(np.mean(keep[mask])),
            'conflict_fraction': float(np.mean(conflict[mask])),
            'insufficient_nearby_evidence_fraction': float(np.mean(insufficient_nearby[mask])),
            'reliable_normal_fraction': float(np.mean(np.isfinite(normals[mask]).all(axis=1)))})
    tile_keys = np.floor(points[:, :2] / args.tile_size).astype(np.int32)
    tiles = {}
    for key in np.unique(tile_keys, axis=0):
        mask = np.all(tile_keys == key, axis=1)
        tiles[f'{key[0]},{key[1]}'] = {'candidate_points': int(np.count_nonzero(mask)),
            'supported_points': int(np.count_nonzero(keep & mask)),
            'supported_fraction': float(np.mean(keep[mask])),
            'conflict_points': int(np.count_nonzero(conflict & mask)),
            'insufficient_nearby_evidence_points': int(np.count_nonzero(insufficient_nearby & mask))}
    # Count integer keys before allocating output copies, then release workspaces.
    print(f'fusion candidate voxel count: candidate_points={count}', flush=True)
    candidate_voxels = len(np.unique(candidate_keys, axis=0))
    del candidate_keys, tile_keys, mask
    print(f'fusion output assembly: candidate_voxels={candidate_voxels} kept_voxels={len(selected)}', flush=True)
    return {'keys': keys, 'points': mean[selected], 'intensity': value[selected],
        'observations': observations[selected], 'node_count': node_count[selected],
        'session_count': session_count[selected], 'physical_station_count': physical_count[selected],
        'viewpoint_baseline_m': baseline[selected], 'variance': spread[selected] ** 2,
        'spread_m': spread[selected], 'confidence': confidence[selected],
        'normal_support_count': normal_votes[selected],
        'ray_source_candidate_count': ray_source_candidate_count[selected],
        'unresolved_nearby_evidence': insufficient_nearby[selected],
        'candidate_voxels': candidate_voxels, 'kept_voxels': len(selected),
        'candidate_points': count, 'supported_points': int(np.count_nonzero(keep)),
        'rejected_sessions': int(np.count_nonzero(session_count < args.minimum_sessions)),
        'rejected_physical_stations': int(np.count_nonzero(physical_count < args.minimum_physical_stations)),
        'rejected_baseline': int(np.count_nonzero(baseline < args.minimum_viewpoint_baseline)),
        'rejected_spread': int(np.count_nonzero(spread > args.maximum_static_spread)),
        'rejected_surface_conflicts': int(np.count_nonzero(conflict)),
        'surface_conflict_fraction': float(np.mean(conflict)),
        'unknown_normal_candidate_fraction': float(np.mean(unknown_normal_support)),
        'evidence': {
            'policy': 'surface support / raw-ray-confirmed conflict / insufficient evidence; parallel nearest surfaces only nominate ray tests',
            'surface_metrics': args.surface_vote_diagnostics,
            'raw_ray_verification': ray_diagnostics,
            'normal_estimation': NORMAL_POLICY,
            'reliable_normal_fraction': float(np.mean(np.isfinite(normals).all(axis=1))),
            'confirmed_conflict_points': int(np.count_nonzero(conflict)),
            'insufficient_nearby_evidence_points': int(np.count_nonzero(insufficient_nearby)),
            'insufficient_nearby_evidence_fraction': float(np.mean(insufficient_nearby)),
            'distance_only_supported_points': int(np.count_nonzero(keep & (normal_votes < 2))),
            'distance_only_kept_fraction': float(np.mean(normal_votes[selected] < 2)) if len(selected) else 0.,
            'kept_with_unresolved_nearby_fraction': float(np.mean(insufficient_nearby[selected])) if len(selected) else 0.,
            'limitation': 'Distance-only support is not surface-normal precision confirmation; visibility unknown and occluded observations are not conflicts. Raw-ray candidates are limited to known-normal nearby parallel surfaces.'},
        'station_coverage': station_coverage, 'candidate_tiles': tiles}
