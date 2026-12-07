"""Global scan hypotheses corroborated by original map-building observations.

The fused map is a geometric target, never a scan with a fabricated ray origin.
All ray evidence uses original station coordinates and their frozen map poses.
Multiple views share the query scan; they are not statistically independent.
Absence of a ray contradiction alone cannot accept a pose. A unique surviving
geometric hypothesis also needs stable fits to two distinct original viewpoints.
This bounded proposal search does not prove global uniqueness or actual accuracy.
"""
from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import register_stations as registration
from local_recovery import json_safe, rigid_pose


def separated_views(records, minimum_baseline=1.):
    """Return a pair with distinct physical IDs and estimated optical centers."""
    for left, right in combinations(records, 2):
        a, b = left.get('physical_station_id'), right.get('physical_station_id')
        if not a or not b or a == b:
            continue
        distance = float(np.linalg.norm(np.asarray(left['map_origin']) - right['map_origin']))
        if distance >= minimum_baseline:
            return {'stations': [left['station'], right['station']],
                    'physical_station_ids': [a, b], 'baseline_m': distance}
    return None


def proposal_search_audit(diagnostics):
    """Reject an incomplete required search, rather than silently use fallback.

    register_pair preserves generation and numerical failures as diagnostic rows
    without transforms. For FPFH it does not distinguish those stages, so either
    failure conservatively leaves that required search family incomplete. Normal
    geometry rejection has a fitted transform and is a completed evaluation.
    """
    failures, families = [], {}
    for name in ('fpfh_fgr', 'fpfh_ransac'):
        rows = [row for row in diagnostics if row.get('hypothesis') == name]
        complete = bool(rows) and all(row.get('transform') is not None for row in rows)
        families[name] = {'complete': complete, 'attempts': len(rows),
                          'errors': [row for row in rows if row.get('transform') is None]}
        if not complete:
            failures.append('global_search_family_failed')
    generated = [row for row in diagnostics
                 if str(row.get('hypothesis', '')).startswith('height_yaw_correlation:')]
    generation_errors = [row for row in diagnostics
                         if row.get('hypothesis') == 'height_yaw_correlation']
    evaluated = sum(row.get('transform') is not None for row in generated)
    generation_complete = bool(generated) and not generation_errors
    families['height_yaw_correlation'] = {
        'complete': generation_complete and evaluated == len(generated),
        'generation_complete': generation_complete, 'proposals': len(generated),
        'evaluated_proposals': evaluated, 'generation_errors': generation_errors,
        'evaluation_errors': [row for row in generated if row.get('transform') is None]}
    if not generation_complete:
        failures.append('global_proposal_generation_failed')
    elif evaluated != len(generated):
        failures.append('global_hypothesis_evaluation_failed')
    return {'complete': not failures, 'required_families': list(families),
            'families': families, 'rejection_reasons': sorted(set(failures)),
            'completed_search_proves_global_uniqueness': False}


class GlobalScanLocalizer:
    """Search a frozen map using observations, without a query pose or truth.

    ``reference_stations`` contains cloud paths in each original sensor frame,
    ``map_from_station`` rigid matrices, IDs and physical IDs. Callers must bind
    these artifacts to a frozen build (see validation_provenance); this class
    validates shapes and identity but does not establish their provenance.
    """

    def __init__(self, map_path, reference_stations, args):
        self.map_path = Path(map_path).expanduser().resolve()
        if not self.map_path.is_file():
            raise ValueError('global localization requires an existing fused map')
        self.references = []
        labels = set()
        clouds = set()
        for item in reference_stations:
            name = str(item.get('session', '')) + '/' + str(item.get('station_id', ''))
            if name in labels:
                raise ValueError('duplicate reference station identity')
            labels.add(name)
            cloud = Path(item['cloud']).expanduser().resolve()
            if cloud == self.map_path:
                raise ValueError('a fused map cannot be used as an original ray observation')
            if cloud in clouds:
                raise ValueError('duplicate original station cloud path')
            clouds.add(cloud)
            if not cloud.is_file():
                raise ValueError('missing original station cloud: ' + str(cloud))
            identity = item.get('physical_station_id')
            physical = '' if identity is None else str(identity).strip()
            if not physical:
                raise ValueError('original station physical identity is required')
            self.references.append({'station': name, 'cloud': cloud,
                                    'physical_station_id': physical,
                                    'map_from_station': rigid_pose(item['map_from_station'])})
        if len(self.references) < 2:
            raise ValueError('global localization needs at least two original station observations')
        defaults = {'coarse_voxel': .4, 'fine_voxel': .15,
                    'minimum_fitness': .35, 'maximum_rmse': .25,
                    'minimum_observability_ratio': 1e-4,
                    'maximum_reciprocal_translation': .1,
                    'maximum_reciprocal_rotation': .5}
        values = {k: float(getattr(args, k, default)) for k, default in defaults.items()}
        values['coarse_max_correspondence'] = float(getattr(args, 'coarse_distance',
            getattr(args, 'coarse_max_correspondence', 1.2)))
        values['fine_max_correspondence'] = float(getattr(args, 'fine_distance',
            getattr(args, 'fine_max_correspondence', .4)))
        if (any(not np.isfinite(v) or v <= 0 for v in values.values()) or
                values['minimum_fitness'] > 1 or
                values['fine_voxel'] >= values['coarse_voxel'] or
                values['fine_max_correspondence'] >= values['coarse_max_correspondence']):
            raise ValueError('invalid global localization geometry parameters')
        count = getattr(args, 'global_height_yaw_candidates', getattr(args, 'height_yaw_candidates', 24))
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or not 1 <= count <= 128:
            raise ValueError('global height-yaw candidate count must be an integer in [1, 128]')
        self.map_args = SimpleNamespace(**values, minimum_reverse_fitness=0.,
            global_search='height-yaw', height_yaw_candidates=int(count), ray_consistency=False)
        self.station_args = SimpleNamespace(**values, minimum_reverse_fitness=values['minimum_fitness'],
            global_search='fpfh', ray_consistency=False)
        self.cache = registration.CloudCache(values['coarse_voxel'], values['fine_voxel'],
                                              maximum_clouds=24)
        self.minimum_baseline = 1.
        self.maximum_station_translation = .30
        self.maximum_station_rotation = 1.5
        self.ray_options = {'maximum_fraction': .05, 'minimum_support': 200,
                            'minimum_contradictions': 20}

    @staticmethod
    def _identity(reference):
        return {'station': reference['station'],
                'physical_station_id': reference['physical_station_id'],
                'map_origin': reference['map_from_station'][:3, 3].tolist()}

    def _ray_evidence(self, source_rays, map_from_scan):
        audit = {'method': 'original_station_bidirectional_ray_correspondence',
                 'rejected': False, 'checked_stations': 0,
                 'total_stations': len(self.references), 'all_stations_checked': True,
                 'unknown_directions': 0, 'bidirectional_conflicts': [],
                 'corroborating_pair': None, 'minimum_baseline_m': self.minimum_baseline,
                 'query_shared_across_views': True, 'fused_map_used_as_ray_scan': False,
                 'absence_of_conflict_is_acceptance_evidence': False,
                 'options': self.ray_options.copy(), 'station_checks': []}
        conflicts = []
        for reference in self.references:
            target_rays = self.cache.rays(reference['cloud'])
            relative = np.linalg.inv(reference['map_from_station']) @ map_from_scan
            forward = target_rays.check(source_rays.points, relative, **self.ray_options)
            reverse = source_rays.check(target_rays.points, np.linalg.inv(relative), **self.ray_options)
            row = dict(self._identity(reference), forward=forward, reverse=reverse)
            audit['station_checks'].append(row)
            audit['checked_stations'] += 1
            audit['unknown_directions'] += sum(x.get('status') == 'unknown' for x in (forward, reverse))
            if forward.get('rejected', False) and reverse.get('rejected', False):
                conflicts.append(row)
                audit['bidirectional_conflicts'].append(reference['station'])
                pair = separated_views(conflicts, self.minimum_baseline)
                if pair:
                    audit.update(rejected=True, corroborating_pair=pair,
                                 all_stations_checked=audit['checked_stations'] == len(self.references))
                    return audit
        return audit

    def _station_support(self, scan_path, map_from_scan):
        audit = {'accepted': False, 'minimum_stations': 2,
                 'minimum_baseline_m': self.minimum_baseline,
                 'maximum_translation_change_m': self.maximum_station_translation,
                 'maximum_rotation_change_deg': self.maximum_station_rotation,
                 'total_stations': len(self.references), 'checked_stations': 0,
                 'all_stations_checked': True, 'supporting_pair': None, 'station_checks': [],
                 'query_shared_across_views': True}
        supporting = []
        # Check all original observations: this is not a nearest-station lookup
        # based on a supplied/true query pose. Every pose came from scan geometry.
        for reference in self.references:
            relative = np.linalg.inv(reference['map_from_station']) @ map_from_scan
            try:
                metrics = registration.register_pair(self.cache, reference['cloud'], scan_path,
                    self.station_args, initial=relative, include_global=False, motion_prior=None)
            except (RuntimeError, np.linalg.LinAlgError) as error:
                # An original view outside this query's overlap is not positive
                # evidence. Preserve the failure, rather than requiring all
                # map-building views to see every possible query location.
                audit['station_checks'].append(dict(self._identity(reference),
                    supported=False, rejection_reasons=['original_station_fit_failed'],
                    error=str(error)))
                audit['checked_stations'] += 1
                continue
            delta = np.linalg.inv(relative) @ metrics['transform']
            translation = float(np.linalg.norm(delta[:3, 3]))
            rotation = registration.rotation_angle_deg(delta)
            supported = bool(metrics['accepted'] and not metrics['rejection_reasons'] and
                             translation <= self.maximum_station_translation and
                             rotation <= self.maximum_station_rotation)
            row = dict(self._identity(reference), supported=supported,
                       translation_change_m=translation, rotation_change_deg=rotation,
                       fitness=metrics['fitness'], reverse_fitness=metrics['reverse_fitness'],
                       rmse_m=metrics['rmse'], rejection_reasons=list(metrics['rejection_reasons']))
            audit['station_checks'].append(row)
            audit['checked_stations'] += 1
            if supported:
                supporting.append(row)
        pair = separated_views(supporting, self.minimum_baseline)
        audit.update(accepted=pair is not None, supporting_pair=pair,
                     supported_stations=len(supporting))
        return audit

    def localize(self, scan_path):
        scan_path = Path(scan_path).expanduser().resolve()
        if not scan_path.is_file() or scan_path == self.map_path:
            raise ValueError('global query must be an existing individual scan, not the map')
        # Stable per-query seed independent of previous queries or their ordering.
        seed = int.from_bytes(hashlib.sha256(scan_path.read_bytes()).digest()[:4], 'big') % 2147483647
        registration.o3d.utility.random.seed(seed)
        generated = registration.register_pair(self.cache, self.map_path, scan_path,
            self.map_args, include_global=True, motion_prior=None)
        candidates = generated.get('_accepted_hypotheses', [])
        search = proposal_search_audit(generated.get('candidate_diagnostics', []))
        eligible = candidates if search['complete'] else []
        checked, evidence = [], []
        source_rays = self.cache.rays(scan_path) if eligible else None
        for candidate in eligible:
            row = dict(candidate)
            rays = self._ray_evidence(source_rays, row['transform'])
            support = None
            if rays['rejected']:
                row.update(accepted=False, rejection_reasons=['corroborated_original_ray_conflict'])
            else:
                support = self._station_support(scan_path, row['transform'])
                if not support['accepted']:
                    row.update(accepted=False, rejection_reasons=['insufficient_original_station_support'])
            checked.append(row)
            evidence.append(json_safe({'hypothesis': row['hypothesis'],
                'transform': row['transform'], 'score': row['score'], 'accepted': row['accepted'],
                'rejection_reasons': row['rejection_reasons'],
                'ray_evidence': rays, 'station_support': support}))
        selected = registration.select_hypotheses(checked, self.map_args) if checked else dict(generated)
        if not search['complete']:
            selected.update(accepted=False, rejection_reasons=search['rejection_reasons'],
                            selection_status='global_search_incomplete', _accepted_hypotheses=[])
        selected['candidate_diagnostics'] = generated.get('candidate_diagnostics', [])
        selected['global_localization'] = {
            'method': 'height_yaw_fpfh_with_original_station_corroboration',
            'random_seed': seed, 'global_height_yaw_candidates': self.map_args.height_yaw_candidates,
            'proposal_search': search,
            'geometric_candidates': len(candidates),
            'corroborated_candidates': sum(bool(row['accepted']) for row in checked),
            'candidate_evidence': evidence,
            'uses_query_pose_prior': False, 'uses_independent_pose_truth': False,
            'original_station_count': len(self.references), 'proposal_search_is_bounded': True,
            'global_uniqueness_certified': False, 'provenance_verification_is_callers_responsibility': True,
            'fused_map_used_as_ray_scan': False,
            'scope': 'geometric estimate from original observations; not online tracking or accuracy certification'}
        return selected
