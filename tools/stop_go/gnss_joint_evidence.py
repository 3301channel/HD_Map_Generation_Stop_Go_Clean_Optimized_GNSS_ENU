"""Read immutable, completed geometric measurements for GNSS refinement.

The receipt chain is build report -> registration report -> candidate audit.
Selected CSV measurements must equal an original quality-passing candidate in
that audit. This is a new consumer of completed measurements, not a migration
or alteration of a historical candidate-cache compatibility policy.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from gnss_georeference import read_pose_csv
from pose_graph_optimizer import _check_transform, information_sqrt
from validation_provenance import (GEOMETRIC_COMPLETE_STATUSES, checked_digest,
                                   digest, read_bound_json)


def require(condition, message):
    if not condition:
        raise ValueError('GNSS joint refinement: ' + message)


def binding(path):
    path = Path(path).expanduser().resolve()
    return {'path': str(path), 'sha256': digest(path)}


def read_pinned(path, sha, inputs):
    path = Path(path).expanduser().resolve()
    value, actual = read_bound_json(path, sha)
    inputs[str(path)] = actual
    return value


def _boolean(row, name):
    require(row[name] in ('0', '1'), 'invalid edge boolean: ' + name)
    return row[name] == '1'


def read_edges(path):
    """Preserve original measured transforms/information, never derive from poses."""
    edges, rows = [], []
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        require(fields and len(fields) == len(set(fields)), 'invalid edge CSV header')
        for row in reader:
            transform = np.asarray([[float(row[f't{r}{c}']) for c in range(4)] for r in range(4)])
            information = np.asarray([[float(row[f'i{r}{c}']) for c in range(6)] for r in range(6)])
            _check_transform(transform, 'imported measured edge')
            information_sqrt(information)
            edge = SimpleNamespace(
                target=int(row['target_node']), source=int(row['source_node']),
                transform=transform, information=information, kind=row['kind'],
                fitness=float(row['fitness']), rmse=float(row['rmse_m']),
                reverse_fitness=float(row['reverse_fitness']), reverse_rmse=float(row['reverse_rmse_m']),
                reciprocal_translation=float(row['reciprocal_translation_m']),
                reciprocal_rotation_deg=float(row['reciprocal_rotation_deg']),
                information_ratio=float(row['information_eigenvalue_ratio']),
                descriptor_similarity=float(row['descriptor_similarity']),
                observability_ratio=float(row['observability_ratio']),
                uncertain=_boolean(row, 'uncertain'), spanning_tree=_boolean(row, 'spanning_tree'),
                hypothesis=row['hypothesis'], weak_modes=json.loads(row['weak_modes_json']),
                ray_consistency=json.loads(row['ray_consistency_json']),
                post_translation=float(row['post_translation_m']),
                post_rotation_deg=float(row['post_rotation_deg']))
            numeric = [getattr(edge, key) for key in (
                'fitness', 'rmse', 'reverse_fitness', 'reverse_rmse', 'reciprocal_translation',
                'reciprocal_rotation_deg', 'information_ratio', 'descriptor_similarity',
                'observability_ratio', 'post_translation', 'post_rotation_deg')]
            require(np.isfinite(numeric).all(), 'nonfinite measured edge metadata')
            edges.append(edge); rows.append(row)
    require(bool(edges), 'empty original measurement graph')
    require(len({(e.target, e.source) for e in edges}) == len(edges), 'duplicate selected measurement pair')
    return edges, rows, fields


def original_optimizer_edge_error(measurement, target, source):
    """Reproduce the source optimizer's transpose-based diagnostic exactly.

    Accepted measured rotations may retain tiny numerical nonorthogonality.
    Its original diagnostic uses R.T, while registration's CSV post gate uses
    full matrix inverses. Preserve both original conventions when checking
    their respective receipts instead of silently assuming they are identical.
    """
    target_rt = target[:3, :3].T
    measurement_rt = measurement[:3, :3].T
    predicted_translation = target_rt @ (source[:3, 3] - target[:3, 3])
    error_rotation = measurement_rt @ target_rt @ source[:3, :3]
    error_translation = measurement_rt @ (predicted_translation - measurement[:3, 3])
    return [float(np.linalg.norm(error_translation)),
            float(np.degrees(Rotation.from_matrix(error_rotation).magnitude()))]


def authenticate_edges(edges, registration, audit, labels, poses, args):
    """Check exact numeric identity and original selected topology/residuals."""
    require(audit.get('labels') == {str(i): name for i, name in enumerate(labels)},
            'candidate audit station order differs from exported poses')
    require(registration.get('edges') == len(edges), 'selected edge count changed')
    require(registration.get('edge_types') == dict(Counter(e.kind for e in edges)),
            'selected edge types changed')
    runs = registration.get('optimizer_runs') or []
    require(bool(runs), 'original optimizer receipt missing')
    final = runs[-1].get('diagnostics', {}).get('final_edge_residuals', {}).get('edges')
    require(isinstance(final, list) and len(final) == len(edges), 'original final edge receipt missing')
    candidates = defaultdict(list)
    for record in audit.get('records', []):
        metrics = record.get('metrics', {})
        if metrics.get('accepted', True) and not metrics.get('rejection_reasons', []):
            candidates[(record['target'], record['source'])].append(record)
    used = []
    for index, (edge, old) in enumerate(zip(edges, final)):
        require((old['target'], old['source']) == (edge.target, edge.source),
                'original selected edge order/topology changed')
        require(0 <= edge.target < len(poses) and 0 <= edge.source < len(poses) and
                edge.target != edge.source, 'edge node index outside original poses')
        # The original joint selector emits uncertain full-pose edges. Do not
        # accept a modified confidence flag that changes the existing weights.
        require(edge.uncertain and not edge.spanning_tree, 'joint edge confidence was modified')
        matching = []
        receipt_candidates = []
        for record in candidates.get((edge.target, edge.source), []):
            metrics = record['metrics']
            candidate_transform = np.asarray(metrics['transform'], dtype=float)
            candidate_error = original_optimizer_edge_error(
                candidate_transform, poses[edge.target], poses[edge.source])
            if np.allclose(candidate_error, [old['translation_m'], old['rotation_deg']],
                           atol=1e-7, rtol=1e-7):
                receipt_candidates.append(metrics)
            if (np.array_equal(edge.transform, np.asarray(metrics['transform'], dtype=float)) and
                    np.array_equal(edge.information, np.asarray(metrics['information'], dtype=float)) and
                    edge.kind == record['kind'] + '_joint_selected' and
                    edge.hypothesis == metrics['hypothesis']):
                matching.append(metrics)
        require(bool(matching), f'edge {index} is not an unchanged original measured candidate')
        # Older builds did not hash registration_edges.csv. The bound optimizer
        # receipt supplies topology and final residuals. If those residuals can
        # describe different competing measurements, the old selection cannot
        # be authenticated; do not choose a favorable alternative with GNSS.
        require(receipt_candidates and all(
            np.array_equal(edge.transform, np.asarray(m['transform'], dtype=float)) and
            np.array_equal(edge.information, np.asarray(m['information'], dtype=float))
            for m in receipt_candidates), 'historical selected measurement is ambiguous in its bound residual receipt')
        names = ('fitness', 'rmse', 'reverse_fitness', 'reverse_rmse', 'reciprocal_translation',
                 'reciprocal_rotation_deg', 'information_ratio', 'descriptor_similarity', 'observability_ratio')
        require(any(all(getattr(edge, name) == float(m.get(name, 0.)) for name in names) and
                    edge.weak_modes == m.get('weak_modes', []) and
                    edge.ray_consistency == m.get('ray_consistency', {}) for m in matching),
                f'edge {index} measurement metadata changed')
        delta = np.linalg.inv(edge.transform) @ np.linalg.inv(poses[edge.target]) @ poses[edge.source]
        distance = float(np.linalg.norm(delta[:3, 3]))
        angle = float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))
        original_error = original_optimizer_edge_error(edge.transform, poses[edge.target], poses[edge.source])
        require(np.allclose(original_error, [old['translation_m'], old['rotation_deg']], atol=1e-7, rtol=1e-7),
                'original pose/measurement residual differs from SHA-bound optimizer receipt')
        require(np.allclose([edge.post_translation, edge.post_rotation_deg],
                            [distance, angle], atol=1e-7, rtol=1e-7), 'edge CSV post residual was modified')
        require(distance <= args.maximum_post_translation and angle <= args.maximum_post_rotation,
                'original edge already violates inherited geometric limits')
        used.append({'target': edge.target, 'source': edge.source, 'hypothesis': edge.hypothesis})
    return {'method': 'exact_float64_measurements_in_SHA_bound_original_candidate_audit',
            'authenticated_edges': len(used), 'original_selected_topology_verified': True,
            'original_information_and_confidence_preserved': True,
            'new_pair_measurements': 0, 'new_candidate_searches': 0,
            'cached_candidate_selection_reused': True,
            'scope': 'selected measured edges of completed geometry; no claim of exhaustive global uniqueness',
            'original_array_dtype_bytes_certified': False}


def load_source(source_build_report, reference_georeference):
    """Read source receipts and exact effective settings; no writes or CUDA work."""
    inputs = {}
    build = read_pinned(source_build_report, None, inputs)
    reference = read_pinned(reference_georeference, None, inputs)
    require(build.get('status') in GEOMETRIC_COMPLETE_STATUSES, 'source map is not geometrically complete')
    require(reference.get('accepted') is True and reference.get('mode') == 'rigid3d',
            'reference must be the accepted measured-lever rigid3d association')
    require(build.get('gnss_used_for_registration') is not True,
            'this entry requires a completed geometry-only source, not a previously tuned GNSS graph')
    source_poses = Path(build['station_poses']).resolve()
    registration_path = Path(build['registration_report']).resolve()
    require(registration_path.parent == source_poses.parent, 'source registration and poses directories differ')
    checked_digest(source_poses, build['station_poses_sha256'], 'source station poses')
    inputs[str(source_poses)] = build['station_poses_sha256']
    registration = read_pinned(registration_path, build['registration_report_sha256'], inputs)
    require(registration.get('optimizer_success') is True and registration.get('graph_selection') == 'joint' and
            registration.get('joint_selection', {}).get('status') == 'selected',
            'source requires successful original joint geometric selection')
    require(registration.get('station_manifest_sha256') == build['source_manifest_sha256'],
            'build/registration station manifests differ')
    expected_refs = {
        'station_poses': {'path': str(source_poses), 'sha256': build['station_poses_sha256']},
        'static_map': {'path': str(Path(build['files']['static_map']).resolve()),
                       'sha256': build['files_sha256']['static_map']},
        'anchors': {'path': str(Path(build['gnss']['anchors']).resolve()),
                    'sha256': build['gnss']['anchors_sha256']}}
    for name, expected in expected_refs.items():
        require(reference.get('bindings', {}).get(name) == expected,
                'reference belongs to different original evidence: ' + name)
        checked_digest(expected['path'], expected['sha256'], 'reference ' + name)
        inputs[expected['path']] = expected['sha256']
    anchors = read_pinned(expected_refs['anchors']['path'], expected_refs['anchors']['sha256'], inputs)
    selection = registration['joint_selection']
    audit = read_pinned(selection['candidate_audit'], selection['candidate_audit_sha256'], inputs)
    values = dict(audit['parameters'])
    require(values.get('graph_selection') == 'joint' and values.get('initialization') == registration['initialization'],
            'original candidate settings differ from registration')
    require(Path(values['output_dir']).resolve() == registration_path.parent,
            'candidate audit is from a different registration attempt')
    require(values.get('_station_manifest_sha256') == build['source_manifest_sha256'],
            'candidate audit station manifest identities changed')
    require(not values.get('motion_priors'), 'unrelated motion-prior builds require a separate joint model')
    for key in ('maximum_post_translation', 'maximum_post_rotation', 'robust_loss_scale', 'level_prior_deg'):
        require(key in values and np.isfinite(float(values[key])), 'missing/invalid original parameter: ' + key)
    require(values['maximum_post_translation'] == registration['thresholds']['maximum_post_translation_m'] and
            values['maximum_post_rotation'] == registration['thresholds']['maximum_post_rotation_deg'],
            'original geometric limits disagree')
    values['session'] = [(name, Path(path).resolve()) for name, path in values['session']]
    require({str(path): build['source_manifest_sha256'].get(str(path)) for _, path in values['session']} ==
            build['source_manifest_sha256'], 'original session manifest set differs')
    for path, sha in build['source_manifest_sha256'].items():
        checked_digest(path, sha, 'source station manifest'); inputs[path] = sha
    args = SimpleNamespace(**values)
    with source_poses.open(newline='') as stream:
        reader = csv.DictReader(stream); pose_rows = list(reader); pose_fields = reader.fieldnames
    poses_by_key = read_pose_csv(source_poses)
    require([int(r['node_id']) for r in pose_rows] == list(range(len(pose_rows))), 'source node IDs are not sequential')
    require(len(pose_rows) == registration['nodes'], 'source pose station count changed')
    labels = [r['session'] + '/' + r['station_id'] for r in pose_rows]
    edges_path = registration_path.parent / 'registration_edges.csv'
    inputs[str(edges_path)] = digest(edges_path)
    edges, edge_rows, edge_fields = read_edges(edges_path)
    measurement = authenticate_edges(edges, registration, audit, labels, list(poses_by_key.values()), args)
    measurement['source_candidate_audit'] = {'path': str(Path(selection['candidate_audit']).resolve()),
                                           'sha256': selection['candidate_audit_sha256']}
    measurement['source_registration_edges'] = {'path': str(edges_path), 'sha256': inputs[str(edges_path)]}
    # All existing measurement and validation implementations remain pinned.
    # Only the optimizer gains the explicitly requested optional GNSS factors.
    project_tools = Path(__file__).resolve().parent.parent
    sources = build.get('source_sha256') or {}
    require('stop_go/register_stations.py' in sources and 'stop_go/pose_graph_optimizer.py' in sources,
            'original numerical source identities missing')
    changed = {}
    for relative, old_sha in sources.items():
        relative_path = Path(relative)
        require(not relative_path.is_absolute() and '..' not in relative_path.parts, 'unsafe original source path')
        current = project_tools / relative_path
        actual = digest(current)
        if actual != old_sha:
            require(relative == 'stop_go/pose_graph_optimizer.py',
                    'measurement/validation source changed outside this joint optimizer: ' + relative)
            changed[relative] = {'before': old_sha, 'after': actual}
    return dict(build=build, registration=registration, reference=reference, anchors=anchors,
                args=args, poses=poses_by_key, pose_rows=pose_rows, pose_fields=pose_fields,
                edges=edges, edge_rows=edge_rows, edge_fields=edge_fields, inputs=inputs,
                measurement_provenance=measurement, source_changes=changed)


def verify_unchanged(inputs):
    for path, sha in inputs.items():
        checked_digest(path, sha, 'joint refinement frozen input')
