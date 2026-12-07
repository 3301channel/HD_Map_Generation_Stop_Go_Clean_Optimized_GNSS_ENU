"""Explicit measured/declared relative-pose bounds; never infer a route or truth."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

SOURCES = {'manual_measured_spacing', 'wheel_odometry', 'rtk', 'simulation_nominal_plan'}


def load_motion_priors(path, node_labels):
    if path is None:
        return {}, {'enabled': False, 'count': 0}
    path = Path(path).resolve()
    raw = path.read_bytes()
    data = json.loads(raw)
    if (not isinstance(data, dict) or type(data.get('schema_version')) is not int or
            data.get('schema_version') != 1 or not isinstance(data.get('source'), str) or
            data.get('source') not in SOURCES):
        raise ValueError('motion priors require schema_version=1 and an explicit supported source')
    if not isinstance(data.get('description'), str) or not data['description'].strip():
        raise ValueError('motion priors require a description of their measurement/assumption')
    records = data.get('priors')
    if not isinstance(records, list) or not records:
        raise ValueError('motion priors must contain a nonempty priors list')
    labels = set(node_labels)
    priors = {}
    seen = set()
    for item in records:
        required = {'target', 'source', 'translation', 'rotation_rpy_deg',
                    'translation_tolerance_m', 'rotation_tolerance_deg'}
        if not isinstance(item, dict) or not required <= item.keys():
            raise ValueError('each motion prior must be an object with target/source, translation, rotation_rpy_deg and tolerances')
        target, source = item['target'], item['source']
        if (not isinstance(target, str) or not isinstance(source, str) or
                target not in labels or source not in labels or target == source):
            raise ValueError(f'motion prior contains unknown or identical station: {target} <- {source}')
        key = frozenset((target, source))
        if key in seen:
            raise ValueError('duplicate motion prior pair, including reversed pairs')
        seen.add(key)
        try:
            translation = np.asarray(item['translation'], dtype=float)
            rpy = np.asarray(item['rotation_rpy_deg'], dtype=float)
            translation_limit = float(item['translation_tolerance_m'])
            rotation_limit = float(item['rotation_tolerance_deg'])
        except (TypeError, ValueError) as error:
            raise ValueError('motion prior vectors and tolerances must be numeric') from error
        if (translation.shape != (3,) or rpy.shape != (3,) or
                not np.isfinite(translation).all() or not np.isfinite(rpy).all()):
            raise ValueError('motion prior translation and rotation_rpy_deg must be finite 3-vectors')
        if not 0 < translation_limit <= 10 or not 0 < rotation_limit <= 90:
            raise ValueError('motion prior tolerances must be in (0,10] m and (0,90] degrees')
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler('xyz', rpy, degrees=True).as_matrix()
        transform[:3, 3] = translation
        prior = {'transform': transform, 'gate_transform': transform, 'reversed': False,
                 'translation_tolerance_m': translation_limit,
                 'rotation_tolerance_deg': rotation_limit, 'source': data['source']}
        priors[(target, source)] = prior
        priors[(source, target)] = dict(prior, transform=np.linalg.inv(transform), reversed=True)
    return priors, {'enabled': True, 'count': len(records), 'source': data['source'],
                    'description': data['description'], 'path': str(path),
                    'sha256': hashlib.sha256(raw).hexdigest(),
                    'frame': 'target LiDAR <- source LiDAR; Euler xyz in degrees',
                    'not_independent_accuracy_evidence': True}


def apply_motion_prior(metrics, prior):
    """Bounds gate geometric estimates; a prior never creates an accepted edge."""
    result = dict(metrics, rejection_reasons=list(metrics['rejection_reasons']))
    # Bounds stay in the orientation in which the measurement was supplied.
    # Inversion of a long-baseline noisy rotation changes inverse translation.
    estimate = np.linalg.inv(metrics['transform']) if prior.get('reversed') else metrics['transform']
    delta = np.linalg.inv(prior.get('gate_transform', prior['transform'])) @ estimate
    translation_error = float(np.linalg.norm(delta[:3, 3]))
    rotation_error = float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))
    result.update(motion_prior_translation_error_m=translation_error,
                  motion_prior_rotation_error_deg=rotation_error)
    if translation_error > prior['translation_tolerance_m']:
        result['rejection_reasons'].append('motion_prior_translation_bound')
    if rotation_error > prior['rotation_tolerance_deg']:
        result['rejection_reasons'].append('motion_prior_rotation_bound')
    result['accepted'] = bool(metrics['accepted']) and not result['rejection_reasons']
    return result
