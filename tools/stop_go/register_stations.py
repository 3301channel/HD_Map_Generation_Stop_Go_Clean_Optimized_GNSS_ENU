#!/usr/bin/env python3
"""Robust pure-LiDAR multi-session station pose-graph registration."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdmap_common.pcd_io import read_pcd, xyz  # noqa: E402
from motion_constraints import load_motion_priors, apply_motion_prior
from pose_graph_optimizer import optimize, information_sqrt
from global_candidates import height_yaw_hypotheses
from ray_consistency import RayEvidence
from validation_backend import get_backend, ValidationBackendError
from mapping_backend import get_mapping_backend
from cycle_hypotheses import resolve_hypotheses, transform_error, retain_cycle_evidence, gate_unique_candidate

CANDIDATE_SEED_SCHEME = 'pair-method-reset-v1'


class PreparedCandidateError(RuntimeError):
    """A prepared coarse result does not match the parent numerical inputs."""


@dataclass
class Node:
    index: int
    session: str
    station_id: str
    physical_station_id: str
    cloud: Path
    order_index: int
    visibility_record: dict = field(default_factory=dict)
    manifest_dir: Path | None = None
    visibility_required: bool = False
    capture_segment_id: str | None = None


@dataclass
class Edge:
    target: int
    source: int
    transform: np.ndarray
    information: np.ndarray
    kind: str
    fitness: float
    rmse: float
    reciprocal_translation: float
    reciprocal_rotation_deg: float
    information_ratio: float
    descriptor_similarity: float
    uncertain: bool
    hypothesis: str
    post_translation: float = 0.0
    post_rotation_deg: float = 0.0
    reverse_fitness: float = 0.0
    reverse_rmse: float = 0.0
    observability_ratio: float = 0.0
    weak_modes: list = field(default_factory=list)
    spanning_tree: bool = False
    ray_consistency: dict = field(default_factory=dict)


def assignment(text):
    if '=' not in text:
        raise argparse.ArgumentTypeError('expected SESSION=station_clouds.json')
    name, path = text.split('=', 1)
    return name, Path(path).expanduser().resolve()


def rotation_angle_deg(matrix):
    return float(np.degrees(Rotation.from_matrix(matrix[:3, :3]).magnitude()))


@dataclass
class ScanDescriptor:
    heights: np.ndarray
    observed: np.ndarray


def scan_context(points, rings=20, sectors=60, maximum_radius=80.0):
    """Masked height descriptor. Missing FoV cells never become positive features."""
    points = np.asarray(points)
    radius = np.linalg.norm(points[:, :2], axis=1)
    valid = np.all(np.isfinite(points), axis=1) & (radius > 0.5) & (radius <= maximum_radius)
    points = points[valid]; radius = radius[valid]
    heights = np.zeros((rings, sectors), dtype=np.float32)
    observed = np.zeros((rings, sectors), dtype=bool)
    if not len(points):
        return ScanDescriptor(heights, observed)
    angle = (np.arctan2(points[:, 1], points[:, 0]) + 2 * np.pi) % (2 * np.pi)
    ring = np.minimum(rings - 1, (radius / maximum_radius * rings).astype(int))
    sector = np.minimum(sectors - 1, (angle / (2 * np.pi) * sectors).astype(int))
    ground_reference = float(np.percentile(points[:, 2], 5))
    relative_height = np.maximum(0.0, points[:, 2] - ground_reference)
    np.maximum.at(heights, (ring, sector), relative_height)
    observed[ring, sector] = True
    # A featureless flat floor does not provide a place-retrieval signature.
    heights[heights < 0.10] = 0.0
    return ScanDescriptor(heights, observed)


def descriptor_similarity(left, right):
    # Array support retains compatibility with existing external cache adapters.
    if not isinstance(left, ScanDescriptor):
        left = ScanDescriptor(np.asarray(left), np.asarray(left) != 0)
    if not isinstance(right, ScanDescriptor):
        right = ScanDescriptor(np.asarray(right), np.asarray(right) != 0)
    if left.heights.shape != right.heights.shape:
        raise ValueError('descriptor shapes differ')
    best = 0.0
    for shift in range(left.heights.shape[1]):
        values = np.roll(right.heights, shift, axis=1)
        observed = np.roll(right.observed, shift, axis=1)
        shared = left.observed & observed
        if np.count_nonzero(shared) < 6:
            continue
        a, b = left.heights[shared], values[shared]
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        if denominator <= 1e-12:
            continue
        # Compare observed surfaces only, and penalize a tiny common patch.
        overlap = np.count_nonzero(shared) / max(
            1, min(np.count_nonzero(left.observed), np.count_nonzero(observed)))
        score = float(np.dot(a, b) / denominator) * overlap
        best = max(best, score)
    return best


class CloudCache:
    def __init__(self, coarse_voxel, fine_voxel, maximum_clouds=12):
        from registration_threads import configure_registration_threads
        self.thread_policy = configure_registration_threads(o3d)
        self.coarse_voxel = coarse_voxel
        self.fine_voxel = fine_voxel
        self.maximum_clouds = maximum_clouds
        self.values = OrderedDict()
        self.descriptors = {}
        self.ray_values = OrderedDict()
        self.visibility_bindings = {}
        self.visibility_mode = 'auto'
        self.visibility_records = {}
        self.authorized_visibility_paths = None
        self.validation_backend = None
        self.mapping_backend = None
        self.coarse_values = OrderedDict()
        self.coarse_geometry = OrderedDict()
        self.preparation_stats = dict(pcd_reads=0, coarse_voxelizations=0,
            fine_voxelizations=0, coarse_normal_calls=0, fine_normal_calls=0,
            fpfh_calls=0, descriptor_calls=0)

    def configure_validation(self, args):
        backend = get_backend(args)
        mapping = get_mapping_backend(args)
        if mapping is not self.mapping_backend:
            self.values.clear()
            self.descriptors.clear()
            self.mapping_backend = mapping
        if backend is not self.validation_backend:
            self.ray_values.clear()
            self.validation_backend = backend
        return backend

    def configure_visibility(self, nodes, mode='auto'):
        if mode not in {'auto', 'raw-frames', 'station-cloud'}:
            raise ValueError('invalid visibility source')
        self.visibility_mode = mode
        self.visibility_bindings.clear()
        self.visibility_records.clear()
        self.ray_values.clear()
        self.authorized_visibility_paths = {Path(node.cloud).resolve() for node in nodes}
        for node in nodes:
            record = getattr(node, 'visibility_record', {})
            required = getattr(node, 'visibility_required', False)
            if required and mode == 'station-cloud':
                raise ValueError('hardware visibility must use raw frames, not filtered station geometry')
            if (required or mode == 'raw-frames') and not record.get('visibility'):
                raise ValueError(f'{node.session}/{node.station_id}: missing raw visibility; augment or re-import stations')
            if record.get('visibility') and mode != 'station-cloud':
                key = Path(node.cloud).resolve()
                binding = (record, node.session, node.manifest_dir)
                if key in self.visibility_bindings and self.visibility_bindings[key] != binding:
                    raise ValueError('one geometry path cannot identify two raw visibility stations')
                self.visibility_bindings[key] = binding

    def verify_visibility(self):
        """Recheck immutable consumed sidecars after solving, including evicted entries."""
        from visibility_evidence import sha256_file
        for record, _, base in self.visibility_bindings.values():
            ref = record['visibility']
            path = Path(ref['manifest'])
            path = path if path.is_absolute() else Path(base) / path
            if sha256_file(path) != ref['sha256']:
                raise ValueError('visibility manifest changed during registration')
            data = json.loads(path.read_text())
            for frame in data['frames']:
                if sha256_file(path.parent / frame['file']) != frame['sha256']:
                    raise ValueError('raw visibility frame changed during registration')
            if sha256_file(record['cloud']) != record['cloud_sha256']:
                raise ValueError('station geometry changed during registration')

    def raw_frames(self, path):
        evidence = self.rays(path)
        if not hasattr(evidence, 'raw_frames'):
            raise ValueError('stable structure constraints require verified raw visibility frames')
        return evidence.raw_frames

    @staticmethod
    def normals(cloud, voxel):
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=max(2.5 * voxel, 0.4), max_nn=50))

    def _read_full(self, path):
        _, raw = read_pcd(path, mmap=True)
        coordinates = xyz(raw)
        coordinates = coordinates[np.all(np.isfinite(coordinates), axis=1)]
        self.preparation_stats['pcd_reads'] += 1
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(coordinates))

    def _coarse_geometry(self, path, full=None):
        if path in self.coarse_geometry:
            self.coarse_geometry.move_to_end(path)
            return self.coarse_geometry[path]
        full = self._read_full(path) if full is None else full
        coarse = full.voxel_down_sample(self.coarse_voxel)
        self.preparation_stats['coarse_voxelizations'] += 1
        self.coarse_geometry[path] = coarse
        if len(self.coarse_geometry) > self.maximum_clouds:
            self.coarse_geometry.popitem(last=False)
        return coarse

    def _descriptor(self, path, coarse):
        if path not in self.descriptors:
            self.descriptors[path] = scan_context(np.asarray(coarse.points))
            self.preparation_stats['descriptor_calls'] += 1
        return self.descriptors[path]

    def _feature(self, coarse):
        self.normals(coarse, self.coarse_voxel)
        self.preparation_stats['coarse_normal_calls'] += 1
        self.preparation_stats['fpfh_calls'] += 1
        return o3d.pipelines.registration.compute_fpfh_feature(
            coarse, o3d.geometry.KDTreeSearchParamHybrid(
                radius=5.0 * self.coarse_voxel, max_nn=100))

    def get(self, path):
        path = Path(path)
        if path not in self.values:
            full = self._read_full(path)
            prepared = self.coarse_values.pop(path, None)
            coarse = prepared[0] if prepared is not None else self._coarse_geometry(path, full)
            fine = full.voxel_down_sample(self.fine_voxel)
            self.preparation_stats['fine_voxelizations'] += 1
            if self.mapping_backend is None:
                self.normals(fine, self.fine_voxel)
            else:
                self.mapping_backend.fine_normals(fine, self.fine_voxel)
            self.preparation_stats['fine_normal_calls'] += 1
            feature = prepared[1] if prepared is not None else self._feature(coarse)
            descriptor = self._descriptor(path, coarse)
            self.coarse_geometry.pop(path, None)
            self.values[path] = (coarse, fine, feature, descriptor)
            if len(self.values) > self.maximum_clouds:
                self.values.popitem(last=False)
        self.values.move_to_end(path)
        return self.values[path]

    def get_coarse(self, path):
        """CPU coarse/FPFH preparation; reused by later full preparation."""
        path = Path(path)
        if path in self.values:
            coarse, _, feature, descriptor = self.values[path]
            self.values.move_to_end(path)
            return coarse, feature, descriptor
        if path not in self.coarse_values:
            coarse = self._coarse_geometry(path)
            feature = self._feature(coarse)
            self.coarse_values[path] = (coarse, feature, self._descriptor(path, coarse))
            self.coarse_geometry.pop(path, None)
            if len(self.coarse_values) > self.maximum_clouds:
                self.coarse_values.popitem(last=False)
        self.coarse_values.move_to_end(path)
        return self.coarse_values[path]

    def rays(self, path):
        """Source geometry and target visibility are separate for raw-backed stations."""
        path = Path(path).resolve()
        if self.authorized_visibility_paths is not None and path not in self.authorized_visibility_paths:
            raise ValueError('visibility requested for a path outside the configured station manifest')
        if self.visibility_mode == 'raw-frames' and path not in self.visibility_bindings:
            raise ValueError('raw frame visibility binding is missing')
        if path not in self.ray_values:
            if path in self.visibility_bindings:
                from visibility_evidence import load_station_visibility
                station, session, base = self.visibility_bindings[path]
                self.ray_values[path] = load_station_visibility(station, session=session, base_dir=base)
                self.visibility_records[str(path)] = self.ray_values[path].audit
            else:
                _, raw = read_pcd(path, mmap=True)
                self.ray_values[path] = RayEvidence(xyz(raw))
                self.visibility_records[str(path)] = {'method': 'legacy_station_geometry',
                                                      'raw_frame_visibility': False}
            if len(self.ray_values) > self.maximum_clouds:
                self.ray_values.popitem(last=False)
        self.ray_values.move_to_end(path)
        if self.validation_backend is not None:
            self.validation_backend.attach(self.ray_values[path])
        return self.ray_values[path]

    def descriptor(self, path):
        # Retrieval needs only exactly the same coarse XYZ grid, never normals,
        # FPFH, fine point clouds or a CUDA context.
        path = Path(path)
        if path not in self.descriptors:
            if path in self.values:
                coarse = self.values[path][0]
            elif path in self.coarse_values:
                coarse = self.coarse_values[path][0]
            else:
                coarse = self._coarse_geometry(path)
            self._descriptor(path, coarse)
        return self.descriptors[path]


def fgr(source, target, source_feature, target_feature, distance):
    option = o3d.pipelines.registration.FastGlobalRegistrationOption(
        maximum_correspondence_distance=distance,
        iteration_number=128, maximum_tuple_count=3000)
    return o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        source, target, source_feature, target_feature, option).transformation


def ransac(source, target, source_feature, target_feature, distance):
    return o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source, target, source_feature, target_feature, True, distance,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 4,
        [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.90),
         o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance)],
        o3d.pipelines.registration.RANSACConvergenceCriteria(30000, 0.999)
    ).transformation


def refine(source, target, distance, initial, *, backend=None):
    if backend is not None:
        return backend.refine(source, target, distance, initial)
    return o3d.pipelines.registration.registration_generalized_icp(
        source, target, distance, initial,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100))


def geometric_observability(source, target, transform, distance, minimum_ratio=1e-4,
                            *, neighbor_backend=None):
    """Point-to-plane geometry, independent of point-to-point correspondence identity.

    Rotation columns are centered and normalized by RMS radius before testing
    observability, so the diagnostic is invariant to a common translation and
    rotation of the cloud coordinates. The output information uses the source
    tangent frame of inv(measurement) @ prediction in the pose-graph residual.
    This is a local geometry diagnostic, not an absolute accuracy certificate.
    """
    local = np.asarray(source.points)
    target_xyz = np.asarray(target.points)
    target_normals = np.asarray(target.normals)
    if len(target_normals) != len(target_xyz):
        raise ValueError('target normals are required for geometric observability')
    transformed = local @ transform[:3, :3].T + transform[:3, 3]
    if neighbor_backend is None:
        distances, indices = cKDTree(target_xyz).query(transformed, workers=1)
    else:
        distances, indices = neighbor_backend.nearest(target_xyz, transformed, distance)
    normals = target_normals[indices]
    normal_length = np.linalg.norm(normals, axis=1)
    valid = (distances <= distance) & np.isfinite(distances) & (normal_length > 0.5)
    valid &= np.all(np.isfinite(normals), axis=1)
    source_normals_local = np.asarray(source.normals)
    if len(source_normals_local) != len(local):
        raise ValueError('source normals are required for geometric observability')
    if len(source_normals_local) == len(local):
        rotated_normals = source_normals_local @ transform[:3, :3].T
        source_lengths = np.linalg.norm(rotated_normals, axis=1)
        agreement = np.abs(np.sum(rotated_normals * normals, axis=1)) / np.maximum(
            source_lengths * normal_length, 1e-12)
        # Reject spurious floor-to-wall nearest neighbours at occlusion edges.
        valid &= np.isfinite(agreement) & (source_lengths > 0.5) & (agreement >= np.sqrt(.5))
    if np.count_nonzero(valid) < 30:
        raise ValueError('fewer than 30 usable point-to-plane correspondences')
    p = local[valid]
    q = transformed[valid]
    n = normals[valid] / normal_length[valid, None]
    target_points = target_xyz[indices[valid]]
    residual = np.sum((q - target_points) * n, axis=1)
    sigma = max(0.02, float(1.4826 * np.median(np.abs(residual - np.median(residual)))))
    weights = np.minimum(1.0, 2.5 * sigma / np.maximum(np.abs(residual), 1e-12))
    center = np.average(q, axis=0, weights=weights)
    centered = q - center
    radius = max(1e-6, float(np.sqrt(np.average(np.sum(centered * centered, axis=1), weights=weights))))
    jacobian = np.column_stack((np.cross(centered / radius, n), n))
    normalized = (jacobian.T * weights) @ jacobian / weights.sum()
    eigenvalues, eigenvectors = np.linalg.eigh(normalized)
    largest = max(float(eigenvalues[-1]), 1e-12)
    ratio = max(0.0, float(eigenvalues[0])) / largest
    weak_modes = [
        {'relative_eigenvalue': max(0.0, float(value)) / largest,
         'rotation_about_overlap_centroid': vector[:3].tolist(),
         'translation_direction': vector[3:].tolist()}
        for value, vector in zip(eigenvalues, eigenvectors.T)
        if value / largest < minimum_ratio]
    # A right perturbation acts on source coordinates before T, hence R.T n.
    source_normals = n @ transform[:3, :3]
    raw_jacobian = np.column_stack((np.cross(p, source_normals), source_normals))
    information = (raw_jacobian.T * weights) @ raw_jacobian / (sigma * sigma)
    return {'information': information, 'observability_ratio': ratio,
            'observability_eigenvalues': eigenvalues.tolist(), 'weak_modes': weak_modes,
            'observability_correspondences': int(len(p)),
            'observability_radius_m': radius, 'plane_noise_sigma_m': sigma}


def evaluate_candidate(source_fine, target_fine, result, args, hypothesis, similarity=0.0):
    transform = np.asarray(result.transformation)
    if not np.isfinite(transform).all():
        raise ValueError('nonfinite candidate transform')
    mapping = get_mapping_backend(args)
    mapping_options = {'backend': mapping} if mapping is not None else {}
    reverse = refine(target_fine, source_fine, args.fine_max_correspondence,
                     np.linalg.inv(transform), **mapping_options)
    reciprocal = reverse.transformation @ transform
    reciprocal_translation = float(np.linalg.norm(reciprocal[:3, 3]))
    reciprocal_rotation = rotation_angle_deg(reciprocal)
    backend = get_backend(args)
    backend_options = {'neighbor_backend': backend} if backend is not None else {}
    observability = geometric_observability(
        source_fine, target_fine, transform, args.fine_max_correspondence,
        getattr(args, 'minimum_observability_ratio', 1e-4), **backend_options)
    # Retain the old metric for reporting/compatibility; it no longer substitutes
    # for the geometric point-to-plane observability check.
    correspondence_information = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source_fine, target_fine, args.fine_max_correspondence, transform)
    eigenvalues = np.linalg.eigvalsh(correspondence_information)
    information_ratio = float(max(0.0, eigenvalues[0]) / max(eigenvalues[-1], 1e-12))
    metrics = {
        'transform': transform, **observability,
        'fitness': float(result.fitness), 'rmse': float(result.inlier_rmse),
        'reverse_fitness': float(reverse.fitness), 'reverse_rmse': float(reverse.inlier_rmse),
        'reciprocal_translation': reciprocal_translation,
        'reciprocal_rotation_deg': reciprocal_rotation,
        'information_ratio': information_ratio,
        'descriptor_similarity': similarity, 'hypothesis': hypothesis,
    }
    failures = []
    if not np.isfinite(metrics['information']).all() or not np.isfinite([
            metrics['fitness'], metrics['rmse'], reciprocal_translation,
            reciprocal_rotation, information_ratio, reverse.fitness, reverse.inlier_rmse,
            observability['observability_ratio']]).all():
        failures.append('nonfinite_registration')
    for name, value, bound, lower in (
            ('fitness', metrics['fitness'], args.minimum_fitness, True),
            ('rmse', metrics['rmse'], args.maximum_rmse, False),
            ('reverse_fitness', metrics['reverse_fitness'],
             getattr(args, 'minimum_reverse_fitness', args.minimum_fitness), True),
            ('reverse_rmse', metrics['reverse_rmse'], args.maximum_rmse, False),
            ('reciprocal_translation', reciprocal_translation, args.maximum_reciprocal_translation, False),
            ('reciprocal_rotation', reciprocal_rotation, args.maximum_reciprocal_rotation, False),
            ('degenerate_geometry', metrics['observability_ratio'],
             getattr(args, 'minimum_observability_ratio', 1e-4), True)):
        if (value < bound) if lower else (value > bound):
            failures.append(name)
    metrics['score'] = min(metrics['fitness'], metrics['reverse_fitness']) - 0.5 * max(
        metrics['rmse'], metrics['reverse_rmse']) / max(args.fine_max_correspondence, 1e-6)
    # A validator can intentionally compare a small scan with a much larger map.
    if getattr(args, 'minimum_reverse_fitness', args.minimum_fitness) == 0:
        metrics['score'] = metrics['fitness'] - 0.5 * metrics['rmse'] / max(args.fine_max_correspondence, 1e-6)
    metrics['accepted'] = not failures
    metrics['rejection_reasons'] = failures
    return metrics


def apply_ray_consistency(metrics, target_rays, source_rays, args):
    """Measured rays can contradict a candidate, never independently accept it.

    This is for individual station clouds with their true sensor origin at zero;
    a fused map must not be interpreted as a scan from its coordinate origin.
    """
    if not metrics.get('accepted') or metrics.get('rejection_reasons'):
        return metrics
    options = dict(maximum_fraction=getattr(args, 'maximum_ray_contradiction', .05),
                   minimum_support=getattr(args, 'minimum_ray_support', 200),
                   minimum_contradictions=getattr(args, 'minimum_ray_contradictions', 20))
    forward = target_rays.check(source_rays.points, metrics['transform'], **options)
    reverse = source_rays.check(target_rays.points, np.linalg.inv(metrics['transform']), **options)
    failures = ['observed_ray_conflict_' + name for name, value in
                (('forward', forward), ('reverse', reverse)) if value['rejected']]
    return dict(metrics, ray_consistency={'forward': forward, 'reverse': reverse},
                accepted=not failures, rejection_reasons=failures)


def candidate_method_seeds(args, pair_seed=None):
    """Explicit pair seeds isolate RNG; legacy calls retain the caller's RNG."""
    if pair_seed is None:
        return {}
    seed = int(pair_seed)
    return {name: int.from_bytes(hashlib.sha256(json.dumps(
        [CANDIDATE_SEED_SCHEME, seed, name], separators=(',', ':')).encode()).digest()[:8],
        'big') % 2147483647 for name in ('fpfh_fgr', 'fpfh_ransac')}


def _global_pair_candidates(target_coarse, source_coarse, target_feature, source_feature,
                            args, generate_global, pair_seed):
    candidates, generation_errors = [], []
    seeds = candidate_method_seeds(args, pair_seed)
    if generate_global:
        for name, method in (('fpfh_fgr', fgr), ('fpfh_ransac', ransac)):
            try:
                # Nothing that can consume Open3D RNG belongs between reset and
                # the estimator call. Different reduction/tie orders can still
                # affect outcomes; this alone does not prove reproducibility.
                if pair_seed is not None:
                    o3d.utility.random.seed(seeds[name])
                candidates.append((name, method(source_coarse, target_coarse,
                    source_feature, target_feature, args.coarse_max_correspondence)))
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                generation_errors.append({'hypothesis': name, 'accepted': False,
                                          'rejection_reasons': [str(error)]})
    if generate_global and getattr(args, 'global_search', 'fpfh') == 'height-yaw':
        try:
            proposals = height_yaw_hypotheses(
                np.asarray(source_coarse.points), np.asarray(target_coarse.points),
                maximum_candidates=args.height_yaw_candidates)
            candidates.extend((item['hypothesis'] + ':' + item['proposal_type'], item['transform'])
                              for item in proposals)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            generation_errors.append({'hypothesis': 'height_yaw_correlation', 'accepted': False,
                                      'rejection_reasons': [str(error)]})
    return candidates, generation_errors


def _coarse_digest(cloud, feature, descriptor):
    def array(value):
        value = np.ascontiguousarray(value)
        if value.dtype.hasobject or not np.isfinite(value).all():
            raise PreparedCandidateError('nonfinite or nonnumeric coarse candidate input')
        return {'shape': list(value.shape), 'dtype': value.dtype.str,
                'sha256': hashlib.sha256(value.tobytes()).hexdigest()}
    return {'points': array(np.asarray(cloud.points)),
            'normals': array(np.asarray(cloud.normals)), 'fpfh': array(feature.data),
            'descriptor_heights': array(descriptor.heights),
            'descriptor_observed': array(descriptor.observed)}


def _coarse_binding(cache, target_path, source_path, args, generate_global, pair_seed):
    return {'target': str(Path(target_path).resolve()), 'source': str(Path(source_path).resolve()),
            'coarse_voxel': float(cache.coarse_voxel),
            'coarse_max_correspondence': float(args.coarse_max_correspondence),
            'global_search': getattr(args, 'global_search', 'fpfh'),
            'height_yaw_candidates': int(getattr(args, 'height_yaw_candidates', 24)),
            'generate_global': bool(generate_global),
            'seed_scheme': (CANDIDATE_SEED_SCHEME if pair_seed is not None else 'caller-rng-legacy'),
            'method_seeds': candidate_method_seeds(args, pair_seed)}


def prepare_pair_candidates(cache, target_path, source_path, args, *, include_global=True,
                            initial=None, pair_seed=None):
    """Return only small proposals and byte hashes; CPU coarse preparation only.

    Initial/motion-prior prefix candidates are kept in register_pair. The payload
    carries only global proposals and binds the exact coarse numerical inputs.
    """
    if not hasattr(cache, 'get_coarse'):
        raise PreparedCandidateError('coarse preparation requires a CPU get_coarse cache')
    target, target_feature, target_descriptor = cache.get_coarse(target_path)
    source, source_feature, source_descriptor = cache.get_coarse(source_path)
    if min(len(target.points), len(source.points)) < 500:
        raise RuntimeError('station cloud has fewer than 500 coarse points')
    generate = initial is None or include_global
    candidates, errors = _global_pair_candidates(target, source, target_feature, source_feature,
                                                args, generate, pair_seed)
    payload = {'schema': 'cpu_prepared_pair_candidates_v1',
        'binding': _coarse_binding(cache, target_path, source_path, args, generate, pair_seed),
        'target_digest': _coarse_digest(target, target_feature, target_descriptor),
        'source_digest': _coarse_digest(source, source_feature, source_descriptor),
        'candidates': [{'hypothesis': name, 'transform': np.asarray(transform).tolist()}
                       for name, transform in candidates], 'generation_errors': errors}
    # Explicitly refuse giant/error-corrupted payloads; IPC never carries clouds.
    if len(json.dumps(payload, allow_nan=False).encode()) > 2 * 1024 * 1024:
        raise PreparedCandidateError('prepared coarse payload exceeds 2 MiB')
    return payload


def _validated_prepared_candidates(payload, cache, target_path, source_path, args,
                                   generate_global, pair_seed, target, source):
    if not isinstance(payload, dict) or payload.get('schema') != 'cpu_prepared_pair_candidates_v1':
        raise PreparedCandidateError('invalid prepared coarse candidate schema')
    try:
        encoded = json.dumps(payload, allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise PreparedCandidateError('prepared coarse payload is not finite JSON data') from error
    if len(encoded) > 2 * 1024 * 1024:
        raise PreparedCandidateError('prepared coarse payload exceeds 2 MiB')
    expected = _coarse_binding(cache, target_path, source_path, args, generate_global, pair_seed)
    if payload.get('binding') != expected:
        raise PreparedCandidateError('prepared candidate path, parameter or seed binding differs')
    if (payload.get('target_digest') != _coarse_digest(*target) or
            payload.get('source_digest') != _coarse_digest(*source)):
        raise PreparedCandidateError('prepared coarse points/normals/FPFH/descriptor differ from parent inputs')
    values, errors = payload.get('candidates'), payload.get('generation_errors')
    if not isinstance(values, list) or not isinstance(errors, list) or len(values) > 130:
        raise PreparedCandidateError('invalid prepared coarse candidate collection')
    candidates = []
    for value in values:
        if not isinstance(value, dict) or not isinstance(value.get('hypothesis'), str):
            raise PreparedCandidateError('invalid prepared hypothesis')
        try:
            transform = np.asarray(value.get('transform'), dtype=float)
        except (TypeError, ValueError, OverflowError) as error:
            raise PreparedCandidateError('invalid prepared candidate transform') from error
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise PreparedCandidateError('invalid prepared candidate transform')
        candidates.append((value['hypothesis'], transform))
    for error in errors:
        if (not isinstance(error, dict) or error.get('accepted') is not False or
                not isinstance(error.get('hypothesis'), str) or
                not isinstance(error.get('rejection_reasons'), list) or
                not all(isinstance(reason, str) for reason in error['rejection_reasons'])):
            raise PreparedCandidateError('invalid prepared generation failure')
    return candidates, errors


def register_pair(cache, target_path, source_path, args, *, initial=None,
                  include_global=False, descriptor_similarity_value=0.0, motion_prior=None,
                  prepared_candidates=None, pair_seed=None):
    if hasattr(cache, 'configure_validation'):
        cache.configure_validation(args)
    mapping = get_mapping_backend(args)
    mapping_options = {'backend': mapping} if mapping is not None else {}
    target_coarse, target_fine, target_feature, target_descriptor = cache.get(target_path)
    source_coarse, source_fine, source_feature, source_descriptor = cache.get(source_path)
    if min(len(target_coarse.points), len(source_coarse.points)) < 500:
        raise RuntimeError('station cloud has fewer than 500 coarse points')
    candidates, generation_errors = [], []
    if motion_prior is not None:
        candidates.append(('external_motion_prior', motion_prior['transform']))
    if initial is not None:
        candidates.append(('pose_graph_initial', initial))
    if prepared_candidates is None:
        global_candidates, generation_errors = _global_pair_candidates(
            target_coarse, source_coarse, target_feature, source_feature,
            args, initial is None or include_global, pair_seed)
    else:
        global_candidates, generation_errors = _validated_prepared_candidates(
            prepared_candidates, cache, target_path, source_path, args,
            initial is None or include_global, pair_seed,
            (target_coarse, target_feature, target_descriptor),
            (source_coarse, source_feature, source_descriptor))
    candidates.extend(global_candidates)
    results, diagnostics = [], list(generation_errors)
    ray_checks = []
    for name, candidate in candidates:
        try:
            coarse_result = refine(source_coarse, target_coarse,
                                   args.coarse_max_correspondence, candidate, **mapping_options)
            result = refine(source_fine, target_fine, args.fine_max_correspondence,
                            coarse_result.transformation, **mapping_options)
            metrics = evaluate_candidate(source_fine, target_fine, result, args, name,
                                         descriptor_similarity_value)
            if motion_prior is not None:
                metrics = apply_motion_prior(metrics, motion_prior)
            if getattr(args, 'ray_consistency', False) and metrics['accepted']:
                # Reuse only numerically identical fitted poses; distinct
                # geometric candidates always receive their own ray check.
                previous = next((value for transform, value in ray_checks
                                 if np.allclose(transform, metrics['transform'], rtol=0., atol=1e-8)), None)
                if previous is None:
                    checked = apply_ray_consistency(metrics, cache.rays(target_path),
                                                    cache.rays(source_path), args)
                    previous = {key: checked[key] for key in
                                ('ray_consistency', 'accepted', 'rejection_reasons')}
                    ray_checks.append((metrics['transform'].copy(), previous))
                metrics = dict(metrics, **previous)
            results.append(metrics)
            diagnostics.append({k: v.tolist() if isinstance(v, np.ndarray) else v
                                for k, v in metrics.items() if k != 'information'})
        except ValidationBackendError:
            raise
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            diagnostics.append({'hypothesis': name, 'accepted': False,
                                'rejection_reasons': [str(error)]})
    if not results:
        raise RuntimeError('all registration hypotheses failed: ' + json.dumps(diagnostics))
    selected = select_hypotheses(results, args)
    selected['candidate_diagnostics'] = diagnostics
    selected['candidate_seed_scheme'] = (CANDIDATE_SEED_SCHEME if pair_seed is not None
                                         else 'caller-rng-legacy')
    selected['candidate_method_seeds'] = candidate_method_seeds(args, pair_seed)
    return selected


def select_hypotheses(results, args):
    """Keep each distinct quality-passing transform, regardless of score margin."""
    accepted = sorted((item for item in results if item['accepted'] and not item['rejection_reasons']),
                      key=lambda item: item['score'], reverse=True)
    distinct = []
    for candidate in accepted:
        if not any(all(value <= limit for value, limit in zip(
                transform_error(previous['transform'], candidate['transform']),
                (getattr(args, 'ambiguity_translation', .5), getattr(args, 'ambiguity_rotation', 5.))))
                for previous in distinct):
            distinct.append(candidate)
    selected = dict(accepted[0] if accepted else max(results, key=lambda item: item['score']))
    selected['_accepted_hypotheses'] = distinct
    selected['selection_status'] = 'unique_geometric_candidate' if len(distinct) == 1 else 'rejected'
    if len(distinct) > 1:
        selected.update(accepted=False, rejection_reasons=['ambiguous_hypotheses'],
                        selection_status='ambiguous_unresolved')
    return selected


def inverse(matrix):
    return np.linalg.inv(matrix)


def matrix_from_vector(value):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(value[3:]).as_matrix()
    matrix[:3, 3] = value[:3]
    return matrix


def vector_from_matrix(matrix):
    return np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_rotvec()]


def optimizer_record(result):
    """Persist numerical and metric diagnostics even if later graph gates fail."""
    return {'success': bool(result.success), 'message': str(result.message),
            'status': int(getattr(result, 'status', 0)),
            'function_evaluations': int(getattr(result, 'nfev', 0)),
            'diagnostics': getattr(result, 'diagnostics', None)}


def load_nodes(assignments):
    nodes = []
    by_session = {}
    by_physical = {}
    for session_name, manifest_path in assignments:
        if not session_name or session_name in by_session:
            raise ValueError(f'duplicate or empty session name: {session_name!r}')
        data = json.loads(manifest_path.read_text())
        items = data.get('stations') or []
        if not items:
            raise ValueError(f'{manifest_path}: station list is empty')
        order = data.get('station_order') or [x['station_id'] for x in items]
        stations = {item['station_id']: item for item in items}
        if len(stations) != len(items):
            raise ValueError(f'{manifest_path}: duplicate station_id')
        if set(order) != set(stations) or len(order) != len(stations):
            raise ValueError(f'{manifest_path}: station_order must contain every station once')
        session_nodes = []
        for order_index, station_id in enumerate(order):
            item = stations[station_id]
            physical_id = item.get('physical_station_id', station_id)
            path = Path(item['cloud']).expanduser()
            if not path.is_absolute():
                path = manifest_path.parent / path
            path = path.resolve()
            if not path.is_file():
                raise FileNotFoundError(f'{session_name}/{station_id}: missing cloud {path}')
            hardware = (bool(data.get('visibility_required')) or
                        'fixed vehicle' in str(data.get('collection_backend', '')).lower() or
                        bool(item.get('source_provenance', {}).get('storage_files_sha256')))
            node = Node(len(nodes), session_name, station_id, physical_id, path, order_index,
                        dict(item, cloud=str(path)), manifest_path.parent.resolve(), hardware)
            nodes.append(node); session_nodes.append(node)
            by_physical.setdefault(physical_id, []).append(node)
        by_session[session_name] = session_nodes
    if len(nodes) < 2:
        raise ValueError('mapping requires at least two independently recorded stop bags')
    return nodes, by_session, by_physical


def edge_from_metrics(target, source, kind, uncertain, metrics):
    return Edge(
        target.index, source.index, metrics['transform'], metrics['information'],
        kind, metrics['fitness'], metrics['rmse'],
        metrics['reciprocal_translation'], metrics['reciprocal_rotation_deg'],
        metrics['information_ratio'], metrics['descriptor_similarity'], uncertain,
        metrics['hypothesis'], reverse_fitness=metrics['reverse_fitness'],
        reverse_rmse=metrics['reverse_rmse'],
        observability_ratio=metrics.get('observability_ratio', 0.0),
        weak_modes=metrics.get('weak_modes', []),
        ray_consistency=metrics.get('ray_consistency', {}))


def attempt_record(target, source, kind, metrics):
    return {
        'target_node': target.index, 'source_node': source.index,
        'target': f'{target.session}/{target.station_id}',
        'source': f'{source.session}/{source.station_id}',
        'kind': kind, 'accepted': int(metrics['accepted']),
        'rejection_reasons': ';'.join(metrics['rejection_reasons']),
        'fitness': metrics['fitness'], 'rmse_m': metrics['rmse'],
        'reverse_fitness': metrics['reverse_fitness'],
        'reverse_rmse_m': metrics['reverse_rmse'],
        'reciprocal_translation_m': metrics['reciprocal_translation'],
        'reciprocal_rotation_deg': metrics['reciprocal_rotation_deg'],
        'information_eigenvalue_ratio': metrics['information_ratio'],
        'descriptor_similarity': metrics['descriptor_similarity'],
        'hypothesis': metrics['hypothesis'],
        'observability_ratio': metrics.get('observability_ratio'),
        'weak_modes_json': json.dumps(metrics.get('weak_modes', [])),
        'ray_consistency_json': json.dumps(metrics.get('ray_consistency', {})),
        'candidate_diagnostics_json': json.dumps(metrics.get('candidate_diagnostics', [])),
        'selected_transform_json': json.dumps(metrics['transform'].tolist()) if 'transform' in metrics else '',
        'selection_status': metrics.get('selection_status', ''),
        'cycle_resolution_paths_json': json.dumps(metrics.get('cycle_resolution_paths', [])),
        'independent_path_check_json': json.dumps(metrics.get('independent_path_check', [])),
    }


def write_attempts(output, attempts):
    if attempts:
        with (output / 'registration_attempts.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(attempts[0]))
            writer.writeheader(); writer.writerows(attempts)


def propagate_poses(poses, edges):
    """Initialize only nodes connected by accepted geometric measurements.

    Record the spanning tree separately from measurement confidence. A global
    match does not become statistically certain merely because it connects nodes.
    """
    adjacency = [[] for _ in poses]
    for edge in edges:
        adjacency[edge.target].append((edge.source, edge.transform, edge))
        adjacency[edge.source].append((edge.target, inverse(edge.transform), edge))
    pending = deque(index for index, pose in enumerate(poses) if pose is not None)
    while pending:
        current = pending.popleft()
        for neighbour, relative, edge in adjacency[current]:
            if poses[neighbour] is None:
                poses[neighbour] = poses[current] @ relative
                edge.spanning_tree = True
                pending.append(neighbour)


def graph_diagnostics(nodes, edges):
    """Topological independence only; cycles can still share a geometric mistake."""
    adjacency = [[] for _ in nodes]
    for index, edge in enumerate(edges):
        adjacency[edge.target].append((edge.source, index))
        adjacency[edge.source].append((edge.target, index))
    discovery = [-1] * len(nodes)
    low = [0] * len(nodes)
    parents = [-1] * len(nodes)
    parent_edges = [-1] * len(nodes)
    clock = components = 0
    bridges = []
    for root in range(len(nodes)):
        if discovery[root] >= 0:
            continue
        components += 1
        discovery[root] = low[root] = clock; clock += 1
        stack = [(root, iter(adjacency[root]))]
        while stack:
            current, neighbours = stack[-1]
            try:
                neighbour, edge_id = next(neighbours)
                if edge_id == parent_edges[current]:
                    continue
                if discovery[neighbour] < 0:
                    parents[neighbour], parent_edges[neighbour] = current, edge_id
                    discovery[neighbour] = low[neighbour] = clock; clock += 1
                    stack.append((neighbour, iter(adjacency[neighbour])))
                else:
                    low[current] = min(low[current], discovery[neighbour])
            except StopIteration:
                stack.pop()
                parent = parents[current]
                if parent >= 0:
                    low[parent] = min(low[parent], low[current])
                    if low[current] > discovery[parent]:
                        bridges.append(parent_edges[current])
    def describe(index):
        edge = edges[index]
        target, source = nodes[edge.target], nodes[edge.source]
        return {'target': f'{target.session}/{target.station_id}',
                'source': f'{source.session}/{source.station_id}', 'kind': edge.kind,
                'cross_session': target.session != source.session}
    records = [describe(index) for index in sorted(bridges)]
    cross_session_links = [describe(index) for index, edge in enumerate(edges)
                           if nodes[edge.target].session != nodes[edge.source].session]
    return {'connected_components': components,
            'cycle_rank': len(edges) - len(nodes) + components,
            'bridges': records,
            'cross_session_bridges': [record for record in records if record['cross_session']],
            'cross_session_links': cross_session_links,
            'all_edges_have_alternative_path': not records,
            'geometric_accuracy_certified': False}


def enforce_graph_quality(nodes, edges, args, state):
    diagnostics = graph_diagnostics(nodes, edges)
    state['graph_diagnostics'] = diagnostics
    if diagnostics['connected_components'] != 1:
        raise RuntimeError('pose graph is disconnected after edge selection/pruning')
    if (args.initialization == 'overlap' and args.require_cross_session_redundancy and
            diagnostics['cross_session_bridges']):
        detail = ', '.join(item['target'] + '<-' + item['source']
                           for item in diagnostics['cross_session_bridges'])
        raise RuntimeError('cross-session connection lacks an independent alternative path: ' + detail +
                           '. Record overlapping connection stops at additional locations; '
                           'one verified pair cannot independently validate an entire lap alignment.')
    return diagnostics


def initialize_overlap(nodes, by_session, by_physical, poses, edges, cache,
                       add_attempt, attempted_pairs, args, resolve_pending=None):
    poses[0] = np.eye(4)
    # A failed adjacent pair is not a fabricated zero-motion constraint. Later
    # stops or a second lap may provide a genuine bridge around that gap.
    for session_nodes in by_session.values():
        for target, source in zip(session_nodes, session_nodes[1:]):
            add_attempt(target, source, 'sequential', include_global=True)
    for session_nodes in by_session.values():
        for separation in range(2, args.local_neighbor_span + 1):
            for target, source in zip(session_nodes, session_nodes[separation:]):
                add_attempt(target, source, 'local_redundancy', include_global=True)
    for matches in by_physical.values():
        for target, source in zip(matches, matches[1:]):
            add_attempt(target, source, 'cross_session_anchor', include_global=True)
    if resolve_pending is not None:
        resolve_pending()
    propagate_poses(poses, edges)
    descriptors = {node.index: cache.descriptor(node.cloud) for node in nodes}
    while any(pose is None for pose in poses):
        candidates = []
        for source in nodes:
            if poses[source.index] is not None:
                continue
            scored = []
            for target in nodes:
                if poses[target.index] is None:
                    continue
                if tuple(sorted((target.index, source.index))) in attempted_pairs:
                    continue
                similarity = descriptor_similarity(
                    descriptors[target.index], descriptors[source.index])
                if similarity >= args.descriptor_minimum_similarity:
                    scored.append((similarity, target))
            for similarity, target in sorted(scored, key=lambda value: value[0],
                                              reverse=True)[:args.bootstrap_top_k]:
                candidates.append((similarity, target, source))
        connected = False
        for similarity, target, source in sorted(candidates, key=lambda value: value[0],
                                                  reverse=True):
            if poses[source.index] is not None:
                continue
            edge = add_attempt(target, source, 'overlap_bridge', include_global=True,
                               similarity=similarity)
            if edge is not None:
                propagate_poses(poses, edges)
                connected = True
                break
        if resolve_pending is not None and resolve_pending():
            propagate_poses(poses, edges)
            connected = True
        if not connected:
            missing = [f'{node.session}/{node.station_id}' for node in nodes
                       if poses[node.index] is None]
            raise RuntimeError(
                'no verified overlap bridge to the first station for: ' + ', '.join(missing) +
                '. Add overlapping stationary views along vehicle turns, or correct bag '
                'grouping/order. No disconnected stations were silently omitted. '
                'Descriptor retrieval is bounded by --bootstrap-top-k; increasing it '
                'can test more candidates, but cannot create missing geometric overlap.')


def main() -> int:
    parser = argparse.ArgumentParser()
    from auto_connectivity_runtime import add_arguments, validate_arguments
    add_arguments(parser)
    parser.add_argument('--session', action='append', type=assignment, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--capture-segments', type=Path, help='bound provisional segment report; requires joint graph')
    parser.add_argument('--capture-segments-sha256', help='expected hash of capture segment report')
    parser.add_argument('--initialization', choices=['physical-anchors', 'overlap'],
                        default='physical-anchors')
    parser.add_argument('--graph-selection', choices=['incremental', 'joint'], default='incremental',
                        help='joint retains alternatives until the full bounded candidate graph is available')
    parser.add_argument('--global-search', choices=['fpfh', 'height-yaw'], default='fpfh',
                        help='height-yaw adds full-yaw height correlation proposals for approximately Z-up lidar')
    parser.add_argument('--ray-consistency', action=argparse.BooleanOptionalAction, default=False,
                        help='additional observed-ray contradiction gate for station clouds, not fused-map scans')
    parser.add_argument('--visibility-source', choices=['auto', 'raw-frames', 'station-cloud'], default='auto',
                        help='auto requires verified raw frames for hardware; station-cloud is legacy non-hardware only')
    parser.add_argument('--stable-structure-constraints', action=argparse.BooleanOptionalAction, default=False,
                        help='additional directional surfaces inside an already connected joint graph')
    parser.add_argument('--maximum-structure-pairs', type=int, default=12)
    parser.add_argument('--maximum-ray-contradiction', type=float, default=.05)
    parser.add_argument('--minimum-ray-support', type=int, default=200)
    parser.add_argument('--minimum-ray-contradictions', type=int, default=20)
    parser.add_argument('--height-yaw-candidates', type=int, default=24)
    parser.add_argument('--joint-exhaustive-cross-pairs', type=int, default=100)
    parser.add_argument('--joint-maximum-models', type=int, default=4096)
    parser.add_argument('--registration-workers', type=int, default=1)
    parser.add_argument('--coarse-workers', type=int, default=0,
                        help='opt-in bounded CPU coarse-candidate pipeline before one GPU refinement worker; 0 disables it')
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--validation-backend', choices=['cpu', 'cuda-f64'], default='cpu',
                        help='optional FP64 GPU observability NN and temporal ray masks; FPFH/GICP unchanged')
    parser.add_argument('--gpu-cache-targets', type=int, default=4)
    parser.add_argument('--resume-candidates', type=Path,
                        help='reuse a SHA-bound failed-build candidate audit with unchanged quality parameters')
    parser.add_argument('--candidate-checkpoint-dir', type=Path,
                        help='joint candidate checkpoint output directory; defaults to a subdirectory of this new output')
    parser.add_argument('--resume-candidate-checkpoint', type=Path,
                        help='resume SHA-bound pair checkpoints into a new joint output; incompatible with --resume-candidates')
    parser.add_argument('--migrated-candidate-cache', type=Path, default=argparse.SUPPRESS,
                        help='verified removal-only cache migration manifest; all joint and visibility gates rerun')
    parser.add_argument('--migrated-candidate-cache-sha256', default=argparse.SUPPRESS,
                        help='expected SHA256 of the complete migration manifest')
    parser.add_argument('--incremental-candidate-cache', type=Path, default=argparse.SUPPRESS,
                        help='verified append-only cache; only new-incident candidates are measured')
    parser.add_argument('--incremental-candidate-cache-sha256', default=argparse.SUPPRESS)
    parser.add_argument('--graph-upgrade-candidate-cache', type=Path, default=argparse.SUPPRESS,
                        help='explicit graph-only upgrade; reuse all exact measured candidate rows')
    parser.add_argument('--graph-upgrade-candidate-cache-sha256', default=argparse.SUPPRESS)
    parser.add_argument('--resume-build-report', type=Path)
    parser.add_argument('--resume-build-report-sha256')
    parser.add_argument('--resume-failure-report-sha256')
    parser.add_argument('--resume-pair-plan', type=Path,
                        help='explicit add/retry label pairs; optional expanded height-yaw search only')
    parser.add_argument('--resume-component',
                        help='explicit station label selecting one entire cached connected component; requires an exact derived subset manifest')
    parser.add_argument('--resume-append-plan', type=Path,
                        help='SHA-bound complete new-session import appended after one verified cached component')
    parser.add_argument('--resume-append-plan-sha256')
    parser.add_argument('--bootstrap-top-k', type=int, default=5)
    parser.add_argument('--cache-size', type=int, default=12)
    parser.add_argument('--motion-priors', type=Path, help='explicit per-pair measured/declared coarse pose bounds JSON')
    parser.add_argument('--random-seed', type=int, default=0)
    parser.add_argument('--coarse-voxel', type=float, default=0.40)
    parser.add_argument('--fine-voxel', type=float, default=0.15)
    parser.add_argument('--coarse-max-correspondence', type=float, default=1.20)
    parser.add_argument('--fine-max-correspondence', type=float, default=0.40)
    parser.add_argument('--minimum-fitness', type=float, default=0.35)
    parser.add_argument('--maximum-rmse', type=float, default=0.25)
    parser.add_argument('--maximum-reciprocal-translation', type=float, default=0.10)
    parser.add_argument('--maximum-reciprocal-rotation', type=float, default=0.50)
    parser.add_argument('--minimum-information-ratio', type=float, default=1e-6,
                        help='legacy diagnostic setting; geometric rejection uses --minimum-observability-ratio')
    parser.add_argument('--minimum-observability-ratio', type=float, default=1e-4)
    parser.add_argument('--ambiguity-translation', type=float, default=0.5)
    parser.add_argument('--ambiguity-rotation', type=float, default=5.0)
    parser.add_argument('--ambiguity-score-margin', type=float, default=0.05,
                        help='legacy diagnostic only; all distinct quality-passing transforms are retained regardless of score gap')
    parser.add_argument('--local-neighbor-span', type=int, default=3)
    parser.add_argument('--require-cross-session-redundancy',
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--loop-radius', type=float, default=20.0)
    parser.add_argument('--minimum-loop-separation', type=int, default=4)
    parser.add_argument('--descriptor-top-k', type=int, default=3)
    parser.add_argument('--descriptor-minimum-similarity', type=float, default=0.25)
    parser.add_argument('--robust-loss-scale', type=float, default=0.35)
    parser.add_argument('--level-prior-deg', type=float, default=0.50)
    parser.add_argument('--maximum-post-translation', type=float, default=0.30)
    parser.add_argument('--maximum-post-rotation', type=float, default=1.50)
    parser.add_argument('--closed', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    try:
        validate_arguments(args)
    except ValueError as error:
        parser.error(str(error))
    if args.coarse_workers < 0:
        parser.error('coarse-workers must be nonnegative')
    if args.coarse_workers and (args.backend != 'gpu' or args.registration_workers != 1 or args.graph_selection != 'joint'):
        parser.error('coarse-workers requires --backend gpu --registration-workers 1 --graph-selection joint')
    migration_manifest = getattr(args, 'migrated_candidate_cache', None)
    migration_sha256 = getattr(args, 'migrated_candidate_cache_sha256', None)
    incremental_manifest = getattr(args, 'incremental_candidate_cache', None)
    incremental_sha256 = getattr(args, 'incremental_candidate_cache_sha256', None)
    graph_manifest = getattr(args, 'graph_upgrade_candidate_cache', None)
    graph_sha256 = getattr(args, 'graph_upgrade_candidate_cache_sha256', None)
    if graph_manifest or graph_sha256:
        if not (graph_manifest and graph_sha256):
            parser.error('graph-upgrade cache requires its manifest and SHA256')
        if (args.graph_selection != 'joint' or args.initialization != 'overlap'
                or args.visibility_source != 'raw-frames' or not args.ray_consistency):
            parser.error('graph-upgrade cache requires joint overlap and raw-frame ray consistency')
        if (migration_manifest or migration_sha256 or incremental_manifest or incremental_sha256
                or args.resume_candidates or args.resume_candidate_checkpoint or args.candidate_checkpoint_dir
                or args.resume_build_report or args.resume_build_report_sha256
                or args.resume_failure_report_sha256 or args.resume_pair_plan or args.resume_component
                or args.resume_append_plan or args.resume_append_plan_sha256):
            parser.error('graph-upgrade cache cannot be combined with other recovery modes')
    if incremental_manifest or incremental_sha256:
        if not (incremental_manifest and incremental_sha256):
            parser.error('incremental candidate cache requires its manifest and SHA256')
        if (args.graph_selection != 'joint' or args.initialization != 'overlap'
                or args.visibility_source != 'raw-frames' or not args.ray_consistency):
            parser.error('incremental cache requires joint overlap registration and raw-frame ray consistency')
        if (migration_manifest or migration_sha256 or args.resume_candidates or args.resume_build_report
                or args.resume_build_report_sha256 or args.resume_failure_report_sha256
                or args.resume_pair_plan or args.resume_component or args.resume_append_plan
                or args.resume_append_plan_sha256):
            parser.error('incremental cache cannot be combined with other recovery modes except candidate checkpoints')
    if migration_manifest or migration_sha256:
        if not (migration_manifest and migration_sha256):
            parser.error('migrated candidate cache requires its manifest and SHA256')
        if (args.graph_selection != 'joint' or args.initialization != 'overlap'
                or args.visibility_source != 'raw-frames' or not args.ray_consistency):
            parser.error('migrated cache requires joint overlap registration and raw-frame ray consistency')
        if (args.resume_candidates or args.resume_candidate_checkpoint or args.resume_build_report
                or args.resume_build_report_sha256 or args.resume_failure_report_sha256
                or args.resume_pair_plan or args.resume_component or args.resume_append_plan
                or args.resume_append_plan_sha256):
            parser.error('migrated cache cannot be combined with other recovery modes')
    if args.candidate_checkpoint_dir or args.resume_candidate_checkpoint:
        if args.graph_selection != 'joint':
            parser.error('candidate checkpoints require --graph-selection joint')
        if args.resume_candidates:
            parser.error('candidate checkpoints cannot be combined with --resume-candidates')
    resume_values = [args.resume_candidates, args.resume_build_report,
                     args.resume_build_report_sha256, args.resume_failure_report_sha256]
    if (any(resume_values) or args.resume_pair_plan or args.resume_component or
            args.resume_append_plan or args.resume_append_plan_sha256):
        if not all(resume_values):
            parser.error('candidate recovery requires candidates, build report, build SHA256 and failure SHA256')
        if args.graph_selection != 'joint':
            parser.error('candidate recovery requires joint graph selection')
    if args.resume_append_plan or args.resume_append_plan_sha256:
        if not (args.resume_append_plan and args.resume_append_plan_sha256 and args.resume_component):
            parser.error('append recovery requires a plan, its SHA256 and a complete-component anchor')
        if args.resume_pair_plan:
            parser.error('append recovery cannot be mixed with arbitrary add/retry pair plans')
    if args.bootstrap_top_k < 1 or args.cache_size < 2:
        parser.error('bootstrap-top-k must be positive and cache-size must be at least 2')
    if not np.isfinite(args.maximum_ray_contradiction) or not 0 <= args.maximum_ray_contradiction <= 1:
        parser.error('maximum-ray-contradiction must be in [0,1]')
    if min(args.minimum_ray_support, args.minimum_ray_contradictions) < 1:
        parser.error('ray evidence counts must be positive')
    if args.height_yaw_candidates < 1 or args.height_yaw_candidates > 128:
        parser.error('height-yaw-candidates must be between 1 and 128')
    if args.registration_workers < 1:
        parser.error('registration-workers must be positive')
    if args.gpu_cache_targets < 1:
        parser.error('gpu-cache-targets must be positive')
    if args.backend == 'cpu' and args.validation_backend == 'cuda-f64':
        parser.error('GPU validation requires --backend gpu')
    if args.backend == 'gpu':
        args.validation_backend = 'cuda-f64'
    if args.backend == 'gpu' and args.registration_workers != 1:
        parser.error('cuda-f64 validation currently requires --registration-workers 1')
    if args.maximum_structure_pairs < 1:
        parser.error('maximum-structure-pairs must be positive')
    if args.stable_structure_constraints and args.graph_selection != 'joint':
        parser.error('stable structure constraints require joint graph selection')
    if args.joint_exhaustive_cross_pairs < 1 or args.joint_maximum_models < 1:
        parser.error('joint search budgets must be positive')
    if args.graph_selection == 'joint' and args.initialization != 'overlap':
        parser.error('joint graph selection requires overlap initialization')
    if args.local_neighbor_span < 1:
        parser.error('local-neighbor-span must be positive')
    if not 0 < args.minimum_observability_ratio < 1:
        parser.error('minimum-observability-ratio must be in (0,1)')
    if (not np.isfinite([args.ambiguity_translation, args.ambiguity_rotation, args.ambiguity_score_margin]).all() or
            min(args.ambiguity_translation, args.ambiguity_rotation, args.ambiguity_score_margin) < 0):
        parser.error('ambiguity bounds must be finite and nonnegative')
    if args.descriptor_top_k < 0 or args.minimum_loop_separation < 1:
        parser.error('invalid loop candidate settings')
    positive = [args.coarse_voxel, args.fine_voxel, args.coarse_max_correspondence,
                args.fine_max_correspondence, args.maximum_rmse, args.robust_loss_scale,
                args.maximum_post_translation, args.maximum_post_rotation]
    if not np.isfinite(positive).all() or min(positive) <= 0.0:
        parser.error('voxel sizes, correspondence distances and error limits must be positive')
    if not 0.0 < args.minimum_fitness <= 1.0:
        parser.error('minimum-fitness must be in (0, 1]')
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    o3d.utility.random.seed(args.random_seed)
    state = {'nodes': [], 'poses': [], 'attempts': []}
    try:
        return run_registration(args, output, state)
    except Exception as error:
        write_attempts(output, state['attempts'])
        report = {
            'schema_version': 1, 'status': 'failed', 'error': str(error),
            'initialization': args.initialization,
            'graph_selection': args.graph_selection, 'global_search': args.global_search,
            'ray_consistency_enabled': args.ray_consistency,
            'registration_thread_policy': state.get('registration_thread_policy'),
            'validation_backend': state.get('validation_backend', {'backend': args.validation_backend}),
            'backend': args.backend,
            'stations': [f'{node.session}/{node.station_id}' for node in state['nodes']],
            'uninitialized_stations': [f'{node.session}/{node.station_id}'
                for node, pose in zip(state['nodes'], state['poses']) if pose is None],
            'registration_attempts': len(state['attempts']),
            'candidate_seed_scheme': (CANDIDATE_SEED_SCHEME if args.coarse_workers > 0
                                      else 'caller-rng-legacy'),
            'candidate_seed_scope': 'reset only for explicit pair_seed; no full reproducibility guarantee',
            'coarse_workers': args.coarse_workers,
            'station_poses_exported': (output / 'station_poses.csv').exists(),
            'graph_diagnostics': state.get('graph_diagnostics'),
            'motion_priors': state.get('motion_priors', {'enabled': False}),
            'unresolved_hypotheses': len(state.get('pending', {})),
            'cycle_evidence_pruned': state.get('cycle_evidence_pruned', []),
            'optimizer_runs': state.get('optimizer_runs', []),
            'final_ray_model': state.get('final_ray_model'),
            'joint_selection': state.get('joint_selection'),
            'capture_segments': state.get('capture_segments'),
            'station_manifest_sha256': state.get('station_manifest_sha256'),
            'visibility_evidence': state.get('visibility_evidence'),
            'stable_structure_constraints': state.get('stable_structure_constraints'),
        }
        (output / 'registration_failure.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(f'Registration failed: {error}\nDiagnostics: {output}', file=sys.stderr)
        return 1


def run_registration(args, output, state):
    manifest_hashes = {str(Path(path).resolve()): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                       for _, path in args.session}
    nodes, by_session, by_physical = load_nodes(args.session)
    state['nodes'] = nodes
    def verify_manifests():
        for path, expected in manifest_hashes.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError('station manifest changed during registration')
    verify_manifests()
    args._station_manifest_sha256 = manifest_hashes
    state['station_manifest_sha256'] = manifest_hashes
    from capture_continuity_runtime import prepare as prepare_capture_segments
    verify_capture_segments = prepare_capture_segments(args, nodes, state, output)
    labels = {node.index: f'{node.session}/{node.station_id}' for node in nodes}
    motion_priors, prior_report = load_motion_priors(getattr(args, 'motion_priors', None), labels.values())
    state['motion_priors'] = prior_report
    cache = CloudCache(args.coarse_voxel, args.fine_voxel, args.cache_size)
    args._registration_thread_policy = getattr(cache, 'thread_policy', {})
    state['registration_thread_policy'] = args._registration_thread_policy
    backend = cache.configure_validation(args) if hasattr(cache, 'configure_validation') else get_backend(args)
    state['validation_backend'] = backend.describe() if backend is not None else {'backend': 'cpu'}
    if hasattr(cache, 'configure_visibility'):
        cache.configure_visibility(nodes, getattr(args, 'visibility_source', 'auto'))
        # Fail before a long candidate search if any hardware sidecar is invalid.
        print(f'registration visibility preflight: stations=0/{len(nodes)}', flush=True)
        for position, node in enumerate(nodes, 1):
            if node.visibility_required or node.visibility_record.get('visibility'):
                cache.rays(node.cloud)
            if position % 32 == 0 or position == len(nodes):
                print(f'registration visibility preflight: stations={position}/{len(nodes)}', flush=True)
        state['visibility_evidence'] = dict(cache.visibility_records)
        state['_visibility_verifier'] = cache.verify_visibility
    poses = [None] * len(nodes)
    edges = []
    attempts = []
    attempted_pairs = set()
    accepted_pairs = set()
    initialized_attempts = set()
    pending = {}
    state['pending'] = pending
    state.update(nodes=nodes, poses=poses, attempts=attempts)

    def add_attempt(target, source, kind, *, initial=None, include_global=False,
                    similarity=0.0, required=False, uncertain=True):
        key = tuple(sorted((target.index, source.index)))
        if key in accepted_pairs:
            return None
        # Keep retained transforms and their information in their original
        # source tangent frame. A reverse-direction retry is not new evidence;
        # do not mix opposite transform conventions or bypass its ambiguity.
        if key in pending and pending[key]['target'].index != target.index:
            return None
        # A failed global search may be retried once with a newly available
        # graph-relative initial pose. This is distinct evidence, not a loop.
        if key in attempted_pairs and (initial is None or key in initialized_attempts):
            return None
        attempted_pairs.add(key)
        if initial is not None:
            initialized_attempts.add(key)
        try:
            metrics = register_pair(
                cache, target.cloud, source.cloud, args, initial=initial,
                include_global=include_global,
                descriptor_similarity_value=similarity,
                motion_prior=motion_priors.get((labels[target.index], labels[source.index])))
        except ValidationBackendError:
            raise
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            metrics = {
                'accepted': False, 'rejection_reasons': [str(error)],
                'fitness': 0.0, 'rmse': None, 'reverse_fitness': 0.0,
                'reverse_rmse': None, 'reciprocal_translation': None,
                'reciprocal_rotation_deg': None, 'information_ratio': None,
                'descriptor_similarity': similarity, 'hypothesis': 'exception',
            }
        if key in pending:
            old = pending[key]['metrics'].get('_accepted_hypotheses', [])
            fresh = metrics.get('_accepted_hypotheses', [])
            if old or fresh:
                diagnostics = metrics.get('candidate_diagnostics', [])
                metrics = select_hypotheses(old + fresh, args)
                metrics['candidate_diagnostics'] = diagnostics
        # Agreement between FGR and RANSAC may still be one shared alias.
        # Check unique nonsequential matches before they influence propagation
        # or optimization, using only existing independent geometric paths.
        if kind != 'sequential':
            metrics = gate_unique_candidate(metrics, edges, target.index, source.index,
                                            args.maximum_post_translation, args.maximum_post_rotation)
        if (len(metrics.get('_accepted_hypotheses', [])) > 1 or
                metrics.get('selection_status') == 'unique_candidate_path_conflict'):
            pending[key] = {'target': target, 'source': source, 'kind': kind,
                            'metrics': metrics, 'uncertain': uncertain}
        attempts.append(attempt_record(target, source, kind, metrics))
        if not metrics['accepted']:
            if required:
                raise RuntimeError(
                    f'{kind} {target.session}/{target.station_id} <- '
                    f'{source.session}/{source.station_id} failed: '
                    f'{metrics["rejection_reasons"]}; fitness={metrics["fitness"]}, '
                    f'rmse={metrics["rmse"]}')
            return None
        edge = edge_from_metrics(target, source, kind, uncertain, metrics)
        edges.append(edge)
        pending.pop(key, None)
        accepted_pairs.add(key)
        print(f'{kind}: {target.session}/{target.station_id} <- '
              f'{source.session}/{source.station_id}: fitness={edge.fitness:.3f} '
              f'rmse={edge.rmse:.3f} m', flush=True)
        return edge

    def resolve_pending():
        resolved = 0
        # Resolution cannot manufacture evidence from the pair being tested or
        # from previously resolved ambiguous edges (see independent_paths).
        for key, item in list(pending.items()):
            metrics, evidence = resolve_hypotheses(
                item['metrics']['_accepted_hypotheses'], edges,
                item['target'].index, item['source'].index,
                args.maximum_post_translation, args.maximum_post_rotation)
            if metrics is None:
                continue
            metrics['candidate_diagnostics'] = item['metrics'].get('candidate_diagnostics', [])
            kind = item['kind'] + '_cycle_resolved'
            attempts.append(attempt_record(item['target'], item['source'], kind, metrics))
            edges.append(edge_from_metrics(item['target'], item['source'], kind, True, metrics))
            accepted_pairs.add(key)
            del pending[key]
            resolved += 1
        return resolved

    if args.graph_selection == 'joint':
        from joint_registration import collect_and_select
        poses, edges = collect_and_select(sys.modules[__name__], nodes, by_session, by_physical,
                                          cache, motion_priors, labels, args, state)
        if poses is None:
            raise RuntimeError('joint candidate graph rejected: ' +
                               str(state.get('joint_selection', {}).get('status', 'unknown')))
        state['poses'] = poses
        pending = state['pending']
    else:
        if args.initialization == 'overlap':
            initialize_overlap(nodes, by_session, by_physical, poses, edges, cache,
                               add_attempt, attempted_pairs, args, resolve_pending)
        else:
            reference_session = next(iter(by_session))
            poses[by_session[reference_session][0].index] = np.eye(4)
            for session_name, session_nodes in by_session.items():
                first = session_nodes[0]
                if poses[first.index] is None:
                    anchors = [node for node in by_physical[first.physical_station_id]
                               if poses[node.index] is not None]
                    if not anchors:
                        raise RuntimeError(
                            f'{session_name}: first station {first.physical_station_id} must '
                            'revisit an initialized cross-session anchor')
                    target = anchors[0]
                    edge = add_attempt(target, first, 'cross_session_anchor',
                                       include_global=True, required=True, uncertain=False)
                    poses[first.index] = poses[target.index] @ edge.transform
                for previous, current in zip(session_nodes, session_nodes[1:]):
                    edge = add_attempt(previous, current, 'sequential',
                                       include_global=True, required=True, uncertain=False)
                    poses[current.index] = poses[previous.index] @ edge.transform
        for session_nodes in by_session.values():
            if args.closed and len(session_nodes) > 3:
                target, source = session_nodes[0], session_nodes[-1]
                initial = inverse(poses[target.index]) @ poses[source.index]
                add_attempt(target, source, 'loop_closure', initial=initial,
                            include_global=True, uncertain=True)

        # Repeated physical anchors tie sessions independently of chain order.
        for matches in by_physical.values():
            if len(matches) < 2:
                continue
            target = matches[0]
            for source in matches[1:]:
                initial = inverse(poses[target.index]) @ poses[source.index]
                add_attempt(target, source, 'cross_session_repeat', initial=initial,
                            include_global=True, uncertain=True)

        # Geometric proximity candidates suggested by the chained solution.
        for session_nodes in by_session.values():
            for left, target in enumerate(session_nodes):
                for right in range(left + args.minimum_loop_separation, len(session_nodes)):
                    source = session_nodes[right]
                    if np.linalg.norm(poses[target.index][:3, 3] -
                                      poses[source.index][:3, 3]) > args.loop_radius:
                        continue
                    initial = inverse(poses[target.index]) @ poses[source.index]
                    add_attempt(target, source, 'spatial_loop', initial=initial,
                                include_global=False, uncertain=True)

        # Descriptor retrieval recovers loops missed by a drifted chained pose.
        descriptors = {node.index: cache.descriptor(node.cloud) for node in nodes}
        descriptor_candidates = []
        for source in nodes:
            scored = []
            for target in nodes:
                if target.index >= source.index:
                    continue
                if (target.session == source.session and
                        abs(target.order_index - source.order_index) < args.minimum_loop_separation):
                    continue
                key = tuple(sorted((target.index, source.index)))
                if key in attempted_pairs:
                    continue
                similarity = descriptor_similarity(
                    descriptors[target.index], descriptors[source.index])
                if similarity >= args.descriptor_minimum_similarity:
                    scored.append((similarity, target))
            for similarity, target in sorted(scored, reverse=True,
                                             key=lambda item: item[0])[:args.descriptor_top_k]:
                descriptor_candidates.append((similarity, target, source))
        for similarity, target, source in sorted(descriptor_candidates, reverse=True,
                                                 key=lambda item: item[0]):
            add_attempt(target, source, 'descriptor_loop', include_global=True,
                        similarity=similarity, uncertain=True)

        if args.initialization == 'overlap' and len(by_session) > 1:
            for source in nodes:
                scored = []
                for target in nodes:
                    if target.index >= source.index or target.session == source.session:
                        continue
                    if tuple(sorted((target.index, source.index))) in accepted_pairs:
                        continue
                    similarity = descriptor_similarity(descriptors[target.index], descriptors[source.index])
                    if similarity >= args.descriptor_minimum_similarity:
                        scored.append((similarity, target))
                for similarity, target in sorted(scored, key=lambda value: value[0], reverse=True)[:args.bootstrap_top_k]:
                    initial = inverse(poses[target.index]) @ poses[source.index]
                    add_attempt(target, source, 'cross_session_check', initial=initial,
                                include_global=True, similarity=similarity)
        resolve_pending()
    enforce_graph_quality(nodes, edges, args, state)

    surface_constraints = state.get('_surface_constraints', [])
    optimized, result = (optimize(poses, edges, args, surface_constraints=surface_constraints)
                         if surface_constraints else optimize(poses, edges, args))
    state['optimizer_runs'] = [optimizer_record(result)]
    if not result.success or not all(np.isfinite(pose).all() for pose in optimized):
        raise RuntimeError(f'pose graph optimizer did not converge: {result.message}')
    retained = []
    rejected_post = []
    for edge in edges:
        predicted = inverse(optimized[edge.target]) @ optimized[edge.source]
        error = inverse(edge.transform) @ predicted
        edge.post_translation = float(np.linalg.norm(error[:3, 3]))
        edge.post_rotation_deg = rotation_angle_deg(error)
        bad = (edge.post_translation > args.maximum_post_translation or
               edge.post_rotation_deg > args.maximum_post_rotation)
        if bad and edge.uncertain:
            rejected_post.append(edge)
        elif bad:
            raise RuntimeError(
                f'certain edge {edge.kind} {edge.target}<-{edge.source} is '
                f'cycle-inconsistent after optimization: {edge.post_translation:.3f} m, '
                f'{edge.post_rotation_deg:.3f} deg')
        else:
            retained.append(edge)
    retained, lost_evidence = retain_cycle_evidence(
        retained, args.maximum_post_translation, args.maximum_post_rotation)
    state['cycle_evidence_pruned'] = [
        {'target': labels[edge.target], 'source': labels[edge.source], 'kind': edge.kind,
         'reason': 'independent alternate-path evidence lost after pruning'} for edge in lost_evidence]
    rejected_post.extend(lost_evidence)
    if rejected_post and args.graph_selection == 'joint':
        raise RuntimeError('joint graph evidence changed after optimization; residual-invalid edges cannot '
                           'be removed while retaining their ambiguity-resolution evidence')
    if rejected_post:
        enforce_graph_quality(nodes, retained, args, state)
        optimized, result = (optimize(optimized, retained, args, surface_constraints=surface_constraints)
                             if surface_constraints else optimize(optimized, retained, args))
        state['optimizer_runs'].append(optimizer_record(result))
        edges = retained

    if not result.success or not all(np.isfinite(pose).all() for pose in optimized):
        raise RuntimeError(f'final pose graph optimizer did not converge: {result.message}')
    # The second solve changes every node pose.  Store residuals from the
    # final graph rather than the intermediate graph used for edge pruning.
    for edge in edges:
        predicted = inverse(optimized[edge.target]) @ optimized[edge.source]
        error = inverse(edge.transform) @ predicted
        edge.post_translation = float(np.linalg.norm(error[:3, 3]))
        edge.post_rotation_deg = rotation_angle_deg(error)
        if (edge.post_translation > args.maximum_post_translation or
                edge.post_rotation_deg > args.maximum_post_rotation):
            raise RuntimeError(
                f'final edge {edge.kind} {edge.target}<-{edge.source} exceeds residual '
                f'limits after pruning: {edge.post_translation:.3f} m, '
                f'{edge.post_rotation_deg:.3f} deg')

    final_graph = enforce_graph_quality(nodes, edges, args, state)
    if surface_constraints:
        from stable_structure_constraints import validate_constraints
        checked = validate_constraints(surface_constraints, state['_surface_reference_poses'], optimized, args)
        state['stable_structure_constraints']['final_conditional_validation'] = checked
        if not checked['passed']:
            raise RuntimeError('final directional surface constraints failed conditional validation')
    if state.get('_ray_pose_validator') is not None:
        # Optimization may change every pose. Recheck the final placement;
        # initial model evidence must not be reused as a final certificate.
        state['final_ray_model'] = state['_ray_pose_validator'](dict(enumerate(optimized)))
        if not state['final_ray_model']['accepted']:
            raise RuntimeError('optimized station poses contradict independent observed-ray views: ' +
                               str(state['final_ray_model'].get('status')))
    if hasattr(cache, 'verify_visibility'):
        cache.verify_visibility()
        state['visibility_evidence'] = dict(cache.visibility_records)
    verify_manifests()
    verify_capture_segments()
    from capture_continuity_runtime import write_geometry_report
    write_geometry_report(state, nodes, edges, output, final=True)
    with (output / 'station_poses.csv').open('w', newline='') as stream:
        fields = ['node_id', 'session', 'station_id', 'physical_station_id',
                  'order_index', 'x', 'y', 'z', 'roll', 'pitch', 'yaw', 'cloud']
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for node, pose in zip(nodes, optimized):
            roll, pitch, yaw = Rotation.from_matrix(pose[:3, :3]).as_euler('xyz')
            writer.writerow({
                'node_id': node.index, 'session': node.session,
                'station_id': node.station_id,
                'physical_station_id': node.physical_station_id,
                'order_index': node.order_index,
                'x': pose[0, 3], 'y': pose[1, 3], 'z': pose[2, 3],
                'roll': roll, 'pitch': pitch, 'yaw': yaw, 'cloud': node.cloud})
    with (output / 'registration_edges.csv').open('w', newline='') as stream:
        fields = ['target_node', 'source_node', 'kind', 'fitness', 'rmse_m',
                  'reverse_fitness', 'reverse_rmse_m',
                  'reciprocal_translation_m', 'reciprocal_rotation_deg',
                  'information_eigenvalue_ratio', 'descriptor_similarity',
                  'observability_ratio', 'weak_modes_json', 'ray_consistency_json', 'spanning_tree',
                  'uncertain', 'hypothesis', 'post_translation_m',
                  'post_rotation_deg', *[f't{r}{c}' for r in range(4) for c in range(4)],
                  *[f'i{r}{c}' for r in range(6) for c in range(6)]]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for edge in edges:
            row = {
                'target_node': edge.target, 'source_node': edge.source,
                'kind': edge.kind, 'fitness': edge.fitness, 'rmse_m': edge.rmse,
                'reverse_fitness': edge.reverse_fitness, 'reverse_rmse_m': edge.reverse_rmse,
                'reciprocal_translation_m': edge.reciprocal_translation,
                'reciprocal_rotation_deg': edge.reciprocal_rotation_deg,
                'information_eigenvalue_ratio': edge.information_ratio,
                'descriptor_similarity': edge.descriptor_similarity,
                'observability_ratio': edge.observability_ratio,
                'weak_modes_json': json.dumps(edge.weak_modes),
                'ray_consistency_json': json.dumps(edge.ray_consistency),
                'spanning_tree': int(edge.spanning_tree),
                'uncertain': int(edge.uncertain), 'hypothesis': edge.hypothesis,
                'post_translation_m': edge.post_translation,
                'post_rotation_deg': edge.post_rotation_deg,
            }
            row.update({f't{r}{c}': edge.transform[r, c]
                        for r in range(4) for c in range(4)})
            row.update({f'i{r}{c}': edge.information[r, c]
                        for r in range(6) for c in range(6)})
            writer.writerow(row)
    write_attempts(output, attempts)
    report = {
        'schema_version': 3,
        'initialization': args.initialization,
        'graph_selection': args.graph_selection, 'global_search': args.global_search,
        'motion_priors': prior_report,
        'unresolved_hypotheses': len(pending),
        'ambiguity_resolution': ('bounded joint geometric consensus; observed competing pose models retained; '
                                 'selection is not proof of global uniqueness' if args.graph_selection == 'joint' else
                                 'retain distinct quality-passing candidates; unique alternate-path consistency; '
                                 'no self-edge, graph-seeded-only edge or recursively resolved support; '
                                 'up to 2 edge-disjoint paths of at most 6 edges'),
        'nonsequential_consistency': ('all selected candidates must agree with the joint pose model; '
                                      'ambiguous bridges rejected and multi-endpoint cross-session support required'
                                      if args.graph_selection == 'joint' else
                                      'unique as well as ambiguous candidates must agree with available independent geometric paths; '
                                      'no path supplies no constraint; path conflict is deferred, not replaced by a path pose'),
        'connected_to_first_station': True,
        'graph_diagnostics': final_graph,
        'independent_validation_passed': False,
        'information_model': 'robust point-to-plane Jacobian in source tangent frame; one graph-wide scale',
        'registration_thread_policy': state.get('registration_thread_policy'),
        'validation_backend': (backend.describe() if backend is not None else {'backend': 'cpu'}),
        'backend': getattr(args, 'backend', 'cpu'),
        'mapping_backend': (cache.mapping_backend.describe() if getattr(cache, 'mapping_backend', None) is not None
                            else {'backend': 'cpu'}),
        'random_seed': args.random_seed,
        'candidate_seed_scheme': (CANDIDATE_SEED_SCHEME if getattr(args, 'coarse_workers', 0) > 0
                                  else 'caller-rng-legacy'),
        'candidate_seed_scope': 'reset only for explicit pair_seed; no full reproducibility guarantee',
        'coarse_workers': getattr(args, 'coarse_workers', 0),
        'method': ('multi-hypothesis global registration + reciprocal GICP + '
                   'information-weighted column-scaled robust SE(3) pose graph'),
        'ray_consistency_enabled': args.ray_consistency,
        'ray_consistency_scope': 'measured angular neighborhoods only; hidden/unobserved directions unknown; rejection evidence only',
        'height_yaw_proposal_assumption': ('approximately Z-up input clouds; full SE(3) refinement, '
                                           'no fixed heading, spacing or flat-ground constraint'
                                           if args.global_search == 'height-yaw' else None),
        'coordinate_frame': 'first node of first session; no absolute georeference',
        'uses_imu': False, 'uses_gnss': prior_report.get('source') == 'rtk',
        'uses_vehicle_odometry': prior_report.get('source') == 'wheel_odometry',
        'nodes': len(nodes), 'edges': len(edges), 'registration_attempts': len(attempts),
        'rejected_attempts': sum(not int(item['accepted']) for item in attempts),
        'post_optimization_edges_pruned': len(rejected_post),
        'cycle_evidence_pruned': state['cycle_evidence_pruned'],
        'edge_types': {kind: sum(edge.kind == kind for edge in edges)
                       for kind in sorted({edge.kind for edge in edges})},
        'optimizer_runs': state['optimizer_runs'],
        'final_ray_model': state.get('final_ray_model'),
        'joint_selection': state.get('joint_selection'),
        'capture_segments': state.get('capture_segments'),
        'station_manifest_sha256': state.get('station_manifest_sha256'),
        'visibility_evidence': state.get('visibility_evidence'),
        'stable_structure_constraints': state.get('stable_structure_constraints'),
        'optimizer_success': bool(result.success), 'optimizer_status': int(result.status),
        'optimizer_cost': float(result.cost), 'optimizer_message': result.message,
        'thresholds': {
            'maximum_ray_contradiction_fraction': args.maximum_ray_contradiction,
            'minimum_ray_support': args.minimum_ray_support,
            'minimum_ray_contradictions': args.minimum_ray_contradictions,
            'minimum_pair_fitness': args.minimum_fitness,
            'fitness_and_rmse_checked_in_both_directions': True,
            'maximum_pair_rmse_m': args.maximum_rmse,
            'maximum_reciprocal_translation_m': args.maximum_reciprocal_translation,
            'maximum_reciprocal_rotation_deg': args.maximum_reciprocal_rotation,
            'minimum_information_eigenvalue_ratio': args.minimum_information_ratio,
            'legacy_information_ratio_is_diagnostic_only': True,
            'minimum_normalized_geometric_observability_ratio': args.minimum_observability_ratio,
            'local_neighbor_span': args.local_neighbor_span,
            'require_cross_session_redundancy': args.require_cross_session_redundancy,
            'ambiguity_translation_m': args.ambiguity_translation,
            'ambiguity_rotation_deg': args.ambiguity_rotation,
            'ambiguity_score_margin': args.ambiguity_score_margin,
            'ambiguity_score_margin_is_legacy_diagnostic_only': True,
            'maximum_post_translation_m': args.maximum_post_translation,
            'maximum_post_rotation_deg': args.maximum_post_rotation,
            'level_prior_deg': args.level_prior_deg,
            'bootstrap_top_k': args.bootstrap_top_k,
        },
    }
    (output / 'registration_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
