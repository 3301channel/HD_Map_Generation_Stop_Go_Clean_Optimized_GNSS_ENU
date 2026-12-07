"""Local multiscale GICP with final correction bounds and no reference pose.

The caller supplies only observed clouds, a map and an approximate initial pose.
Acceptance denotes geometric quality inside a local search, not known accuracy,
global uniqueness, sensor calibration, or approval for autonomous operation.
"""
from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import open3d as o3d

import register_stations as registration


def rigid_pose(value):
    pose = np.asarray(value, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
            not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8) or
            not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6) or
            not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-6)):
        raise ValueError('initial pose must be a finite proper rigid 4x4 map_from_scan transform')
    return pose.copy()


def gate_arguments(args, fine_distance):
    defaults = {
        'minimum_fitness': .35, 'maximum_rmse': .25,
        'minimum_observability_ratio': 1e-4,
        'maximum_reciprocal_translation': .10,
        'maximum_reciprocal_rotation': .50,
    }
    values = {key: float(getattr(args, key, value)) for key, value in defaults.items()}
    if any(not math.isfinite(v) or v <= 0 for v in values.values()) or values['minimum_fitness'] > 1:
        raise ValueError('localizer geometric thresholds must be finite and positive; fitness <= 1')
    # A small scan cannot cover the whole map. Matched reverse geometry and
    # reciprocal consistency remain checked, exactly as in static validation.
    values.update(minimum_reverse_fitness=0., fine_max_correspondence=fine_distance)
    return SimpleNamespace(**values)


class MultiscaleLocalizer:
    """Cache source/map pyramids; reuse across multiple independent initial poses.

    No reference, true pose, graph pose, or motion-prior input is accepted here.
    Correction bounds apply to the returned pose, not intermediate optimizer
    iterates. A geometrically acceptable local alias may still be inaccurate.
    ``fine_is_preprocessed`` lets the validator use its existing fine clouds
    without applying a second voxel grid and changing the grading data.
    """

    def __init__(self, source, target, fine_voxel=.15, fine_distance=.4,
                 coarse_voxel=.4, coarse_distance=1.2, fine_is_preprocessed=False,
                 maximum_correction_translation=3., maximum_correction_rotation=15.):
        values = (fine_voxel, fine_distance, coarse_voxel, coarse_distance,
                  maximum_correction_translation, maximum_correction_rotation)
        if any(not math.isfinite(float(v)) or v <= 0 for v in values):
            raise ValueError('localizer resolutions, distances and bounds must be finite and positive')
        if fine_voxel >= coarse_voxel or fine_distance >= coarse_distance:
            raise ValueError('coarse voxel/distance must exceed their fine counterparts')
        if maximum_correction_translation > 10 or maximum_correction_rotation > 45:
            raise ValueError('local search bounds cannot exceed 10m / 45 degrees')
        for name, cloud in [('source', source), ('target', target)]:
            points = np.asarray(cloud.points)
            if len(points) < 50 or not np.isfinite(points).all():
                raise ValueError(f'{name} needs >=50 finite XYZ points')
        self.fine_distance = float(fine_distance)
        self.maximum_correction_translation = float(maximum_correction_translation)
        self.maximum_correction_rotation = float(maximum_correction_rotation)
        self.levels = []
        for voxel, distance in ((2*coarse_voxel, 2*coarse_distance),
                                (coarse_voxel, coarse_distance),
                                (fine_voxel, fine_distance)):
            # Copy the input: estimating normals must not mutate the frozen
            # validation cache or change the original fine-only baseline.
            if fine_is_preprocessed and voxel == fine_voxel:
                s, t = o3d.geometry.PointCloud(source), o3d.geometry.PointCloud(target)
            else:
                s, t = source.voxel_down_sample(voxel), target.voxel_down_sample(voxel)
            if min(len(s.points), len(t.points)) < 50:
                raise ValueError('too few spatially distinct points at a pyramid level')
            registration.CloudCache.normals(s, voxel)
            registration.CloudCache.normals(t, voxel)
            self.levels.append((float(voxel), float(distance), s, t))
        self.fine_source, self.fine_target = self.levels[-1][2:]

    def localize(self, initial, args=None):
        """Refine an approximate pose, then apply unchanged fine geometric gates."""
        pose = rigid_pose(initial)
        initial = pose.copy()
        gates = gate_arguments(args, self.fine_distance)
        started = time.monotonic()
        stages = []
        result = None
        answer = {'method': 'multiscale_gicp', 'accepted': False,
                  'transform': pose, 'fitness': 0., 'rmse': None,
                  'rejection_reasons': [], 'stages': stages,
                  'uses_reference_pose': False, 'uses_motion_prior': False,
                  'scope': 'local geometric estimate; no guarantee of global uniqueness or actual pose accuracy',
                  'maximum_correction_translation_m': self.maximum_correction_translation,
                  'maximum_correction_rotation_deg': self.maximum_correction_rotation}
        try:
            for voxel, distance, source, target in self.levels:
                result = registration.refine(source, target, distance, pose)
                pose = rigid_pose(result.transformation)
                stages.append({'voxel_m': voxel, 'maximum_correspondence_m': distance,
                               'source_points': len(source.points), 'target_points': len(target.points),
                               'fitness': float(result.fitness), 'rmse_m': float(result.inlier_rmse)})
                if (not np.isfinite([result.fitness, result.inlier_rmse]).all() or
                        result.fitness <= 0 or len(result.correspondence_set) < 30):
                    raise ValueError('insufficient finite correspondences during local refinement')
            metrics = registration.evaluate_candidate(
                self.fine_source, self.fine_target, result, gates, 'multiscale_gicp')
            answer.update({key: value for key, value in metrics.items() if key != 'information'})
            delta = np.linalg.inv(initial) @ pose
            correction = float(np.linalg.norm(delta[:3, 3]))
            rotation = registration.rotation_angle_deg(delta)
            answer.update(correction_translation_m=correction, correction_rotation_deg=rotation)
            if correction > self.maximum_correction_translation:
                answer['rejection_reasons'].append('local_translation_bound')
            if rotation > self.maximum_correction_rotation:
                answer['rejection_reasons'].append('local_rotation_bound')
            answer['accepted'] = bool(metrics['accepted']) and not answer['rejection_reasons']
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            answer.update(accepted=False, transform=pose, rejection_reasons=[str(error)])
        answer['wall_seconds'] = time.monotonic() - started
        return answer


def json_safe(value):
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    return value
