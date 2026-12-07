"""Coarse measurement bounds and independently supported ambiguity resolution."""
import json
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_constraints import load_motion_priors, apply_motion_prior
from cycle_hypotheses import independent_paths, resolve_hypotheses, retain_cycle_evidence, gate_unique_candidate
from register_stations import select_hypotheses
import register_stations as reg


def pose(x=0, y=0, yaw=0):
    t = np.eye(4)
    t[:3, 3] = [x, y, 0]
    t[:3, :3] = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
    return t


def candidate(x, score=.8, accepted=True):
    return {'transform': pose(x), 'score': score, 'accepted': accepted,
            'rejection_reasons': [] if accepted else ['degenerate_geometry']}


def edge(target, source, transform, kind='sequential'):
    return SimpleNamespace(target=target, source=source, transform=transform, kind=kind)


class MotionPriorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'priors.json'
        self.data = {'schema_version': 1, 'source': 'manual_measured_spacing',
                     'description': 'tape measured stop spacing; lidar aligned forward',
                     'priors': [{'target': 'run01/A', 'source': 'run01/B',
                                 'translation': [4.5, 0, 0], 'rotation_rpy_deg': [0, 0, 0],
                                 'translation_tolerance_m': 2, 'rotation_tolerance_deg': 15}]}

    def tearDown(self):
        self.tmp.cleanup()

    def load(self):
        self.path.write_text(json.dumps(self.data))
        return load_motion_priors(self.path, ['run01/A', 'run01/B'])

    def test_measured_bound_rejects_discrete_reverse_alias(self):
        priors, report = self.load()
        result = apply_motion_prior(candidate(-1.44), priors[('run01/A', 'run01/B')])
        self.assertFalse(result['accepted'])
        self.assertIn('motion_prior_translation_bound', result['rejection_reasons'])
        self.assertEqual(len(report['sha256']), 64)

    def test_biased_prior_does_not_clamp_refined_transform(self):
        priors, _ = self.load()
        result = apply_motion_prior(candidate(4.99), priors[('run01/A', 'run01/B')])
        self.assertTrue(result['accepted'])
        self.assertEqual(result['transform'][0, 3], 4.99)

    def test_prior_never_overrides_geometric_rejection(self):
        priors, _ = self.load()
        result = apply_motion_prior(candidate(4.5, accepted=False), priors[('run01/A', 'run01/B')])
        self.assertFalse(result['accepted'])
        self.assertEqual(result['rejection_reasons'], ['degenerate_geometry'])

    def test_inverse_pair_uses_inverse_transform(self):
        self.data['priors'][0]['rotation_rpy_deg'] = [0, 0, 180]
        priors, _ = self.load()
        np.testing.assert_allclose(priors[('run01/B', 'run01/A')]['transform'],
                                   np.linalg.inv(priors[('run01/A', 'run01/B')]['transform']))

    def test_inverse_gate_preserves_original_measurement_bounds(self):
        self.data['priors'][0]['translation'] = [100, 0, 0]
        priors, _ = self.load()
        value = dict(candidate(100), transform=pose(100, yaw=10))
        reverse = dict(value, transform=np.linalg.inv(value['transform']))
        self.assertTrue(apply_motion_prior(value, priors[('run01/A', 'run01/B')])['accepted'])
        self.assertTrue(apply_motion_prior(reverse, priors[('run01/B', 'run01/A')])['accepted'])

    def test_invalid_objects_and_missing_fields_raise_clear_value_error(self):
        for data in ([], None, {'schema_version': 1, 'source': []},
                     dict(self.data, priors=[None]), dict(self.data, priors=[{}]),
                     dict(self.data, priors=[dict(self.data['priors'][0], target=[])])):
            self.path.write_text(json.dumps(data))
            with self.subTest(data=data), self.assertRaises(ValueError):
                load_motion_priors(self.path, ['run01/A', 'run01/B'])

    def test_malformed_nonfinite_unknown_and_duplicate_priors_reject(self):
        original = json.loads(json.dumps(self.data))
        changes = [lambda d: d['priors'][0].update(translation=[float('nan'), 0, 0]),
                   lambda d: d['priors'][0].update(rotation_rpy_deg=[0, 0]),
                   lambda d: d['priors'][0].update(source='run01/missing'),
                   lambda d: d['priors'][0].update(translation_tolerance_m=0),
                   lambda d: d['priors'][0].update(rotation_tolerance_deg=91),
                   lambda d: d.update(source='unspecified'),
                   lambda d: d.update(description=''),
                   lambda d: d['priors'].append(dict(d['priors'][0], target='run01/B', source='run01/A'))]
        for change in changes:
            self.data = json.loads(json.dumps(original))
            change(self.data)
            with self.subTest(data=self.data), self.assertRaises(ValueError):
                self.load()


class HypothesisTests(unittest.TestCase):
    def test_graph_rejects_unique_false_skip_before_pose_propagation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            for i in range(3):
                cloud = root / f'S{i}.pcd'
                cloud.write_bytes(b'controlled pair measurements')
                records.append({'station_id': f'S{i}', 'cloud': str(cloud)})
            manifest = root / 'stations.json'
            manifest.write_text(json.dumps({'stations': records}))

            class Cache:
                def __init__(self, *args): pass
                def descriptor(self, path): return np.ones((20, 60))

            def pair(cache, target, source, args, **kwargs):
                a, b = int(Path(target).stem[1:]), int(Path(source).stem[1:])
                value = -1.44 if (a, b) == (0, 2) else (b-a)*5
                metrics = dict(candidate(value), information=np.eye(6), fitness=.9, rmse=.05,
                               reverse_fitness=.9, reverse_rmse=.05, reciprocal_translation=0.,
                               reciprocal_rotation_deg=0., information_ratio=.1,
                               descriptor_similarity=0., hypothesis='fpfh_fgr')
                return select_hypotheses([metrics], args)

            output = root / 'out'
            argv = ['register_stations.py', '--session', f'run01={manifest}', '--output-dir', str(output),
                    '--initialization', 'overlap', '--level-prior-deg', '0', '--no-closed', '--descriptor-top-k', '0']
            with patch.object(sys, 'argv', argv), patch.object(reg, 'CloudCache', Cache), \
                    patch.object(reg, 'register_pair', pair), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(reg.main(), 0)
            report = json.loads((output / 'registration_report.json').read_text())
            self.assertEqual(report['edges'], 2)
            self.assertEqual(report['unresolved_hypotheses'], 1)
            import csv
            with (output / 'station_poses.csv').open() as stream:
                poses = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(poses[2]['x']), 10)
            with (output / 'registration_attempts.csv').open() as stream:
                attempts = list(csv.DictReader(stream))
            rejected = [r for r in attempts if r['kind'] == 'local_redundancy'][0]
            self.assertEqual(rejected['accepted'], '0')
            self.assertIn('independent_path_conflict', rejected['rejection_reasons'])

    def test_unique_shared_alias_cannot_bypass_geometric_path(self):
        graph = [edge(0, 1, pose(5)), edge(1, 2, pose(5)), edge(2, 3, pose(5))]
        value = candidate(3.57)  # FGR and RANSAC may both return this alias.
        result = gate_unique_candidate(value, graph, 0, 3, .3, 1.5)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['rejection_reasons'], ['independent_path_conflict'])
        self.assertEqual(result['independent_path_check'][0]['nodes'], [0, 1, 2, 3])
        self.assertAlmostEqual(result['transform'][0, 3], 3.57)  # No forced path pose.
        self.assertTrue(value['accepted'])  # Original geometric candidate retained.

    def test_unique_consistent_loop_is_retained(self):
        graph = [edge(0, 1, pose(5)), edge(1, 2, pose(5))]
        result = gate_unique_candidate(candidate(9.99), graph, 0, 2, .3, 1.5)
        self.assertTrue(result['accepted'])
        self.assertAlmostEqual(result['transform'][0, 3], 9.99)

    def test_missing_path_does_not_invent_motion_constraint(self):
        value = candidate(42)
        self.assertIs(gate_unique_candidate(value, [edge(0, 1, pose(5))], 0, 3, .3, 1.5), value)

    def test_unique_candidate_checks_all_independent_paths(self):
        graph = [edge(0, 1, pose(5)), edge(1, 3, pose(5)),
                 edge(0, 2, pose(1)), edge(2, 3, pose(1))]
        result = gate_unique_candidate(candidate(10), graph, 0, 3, .3, 1.5)
        self.assertFalse(result['accepted'])
        self.assertEqual(len(result['independent_path_check']), 2)

    def test_unique_gate_preserves_original_geometry_failure(self):
        value = candidate(10, accepted=False)
        result = gate_unique_candidate(value, [edge(0, 1, pose(5)), edge(1, 2, pose(5))], 0, 2, .3, 1.5)
        self.assertIs(result, value)

    def test_full_graph_defers_then_resolves_pair_without_forcing_its_best_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            for i in range(3):
                cloud = root / f'S{i}.pcd'
                cloud.write_bytes(b'controlled graph; geometry replaced by pair callback')
                records.append({'station_id': f'S{i}', 'physical_station_id': f'P{i}', 'cloud': str(cloud)})
            manifest = root / 'stations.json'
            manifest.write_text(json.dumps({'stations': records}))

            class Cache:
                def __init__(self, *args):
                    pass
                def descriptor(self, path):
                    return np.ones((20, 60))

            def metrics(x, score=.8):
                return dict(candidate(x, score), information=np.eye(6), fitness=.9, rmse=.05,
                            reverse_fitness=.9, reverse_rmse=.05, reciprocal_translation=0.,
                            reciprocal_rotation_deg=0., information_ratio=.1,
                            descriptor_similarity=0., hypothesis='fpfh_ransac')

            def pair(cache, target, source, args, **kwargs):
                a, b = int(Path(target).stem[1:]), int(Path(source).stem[1:])
                results = [metrics((b-a)*5)]
                if (a, b) == (0, 1):
                    results = [metrics(-1.44, .95), metrics(5, .4)]
                return select_hypotheses(results, args)

            output = root / 'output'
            argv = ['register_stations.py', '--session', f'run01={manifest}',
                    '--output-dir', str(output), '--initialization', 'overlap',
                    '--level-prior-deg', '0', '--no-closed', '--descriptor-top-k', '0']
            with patch.object(sys, 'argv', argv), patch.object(reg, 'CloudCache', Cache), \
                    patch.object(reg, 'register_pair', pair), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(reg.main(), 0)
            report = json.loads((output / 'registration_report.json').read_text())
            self.assertEqual(report['edge_types']['sequential_cycle_resolved'], 1)
            self.assertEqual(report['unresolved_hypotheses'], 0)
            self.assertEqual(report['graph_diagnostics']['cycle_rank'], 1)

    def test_lower_score_distinct_candidate_is_retained(self):
        result = select_hypotheses([candidate(-1.44, .8), candidate(10, .3)], SimpleNamespace())
        self.assertFalse(result['accepted'])
        self.assertEqual(result['selection_status'], 'ambiguous_unresolved')
        self.assertEqual(len(result['_accepted_hypotheses']), 2)

    def test_same_geometric_solution_is_not_an_ambiguity(self):
        result = select_hypotheses([candidate(5, .8), candidate(5.01, .7)], SimpleNamespace())
        self.assertTrue(result['accepted'])
        self.assertEqual(len(result['_accepted_hypotheses']), 1)

    def test_triangle_selects_unique_cycle_consistent_candidate(self):
        edges = [edge(0, 1, pose(5)), edge(1, 2, pose(5))]
        result, paths = resolve_hypotheses([candidate(-1.44), candidate(10, .3)], edges, 0, 2, .3, 1.5)
        self.assertEqual(result['transform'][0, 3], 10)
        self.assertEqual(paths[0]['nodes'], [0, 1, 2])

    def test_excludes_direct_pair_and_resolved_edges_from_evidence(self):
        edges = [edge(0, 2, pose(10)), edge(0, 1, pose(5), 'sequential_cycle_resolved'),
                 edge(1, 2, pose(5))]
        self.assertEqual(independent_paths(edges, 0, 2), [])

    def test_graph_seed_cannot_be_recycled_as_independent_path(self):
        seeded = edge(0, 1, pose(5), 'spatial_loop')
        seeded.hypothesis = 'pose_graph_initial'
        self.assertEqual(independent_paths([seeded, edge(1, 2, pose(5))], 0, 2), [])

    def test_pruning_support_invalidates_previously_resolved_edge(self):
        resolved = edge(0, 1, pose(5), 'sequential_cycle_resolved')
        left, right = edge(0, 2, pose(10)), edge(2, 1, pose(-5))
        kept, removed = retain_cycle_evidence([resolved, left, right], .3, 1.5)
        self.assertEqual(len(kept), 3)
        self.assertFalse(removed)
        # This graph would still be connected via the resolved edge, so a
        # connectivity-only check cannot detect that its evidence disappeared.
        kept, removed = retain_cycle_evidence([resolved, right], .3, 1.5)
        self.assertEqual(kept, [right])
        self.assertEqual(removed, [resolved])

    def test_surviving_inconsistent_alternative_cannot_keep_resolved_edge(self):
        resolved = edge(0, 1, pose(5), 'sequential_cycle_resolved')
        kept, removed = retain_cycle_evidence(
            [resolved, edge(0, 2, pose(10)), edge(2, 1, pose(-3))], .3, 1.5)
        self.assertEqual(len(kept), 2)
        self.assertEqual(removed, [resolved])

    def test_inconsistent_alternate_paths_do_not_force_a_choice(self):
        edges = [edge(0, 1, pose(5)), edge(1, 3, pose(5)),
                 edge(0, 2, pose(1)), edge(2, 3, pose(1))]
        result, paths = resolve_hypotheses([candidate(2), candidate(10)], edges, 0, 3, .3, 1.5)
        self.assertIsNone(result)
        self.assertEqual(len(paths), 2)

    def test_path_composition_supports_rotation_and_reverse_edges(self):
        a, b = pose(5, 1, 90), pose(2, 3, 15)
        edges = [edge(1, 0, np.linalg.inv(a)), edge(1, 2, b)]
        paths = independent_paths(edges, 0, 2)
        np.testing.assert_allclose(paths[0]['transform'], a @ b)

    def test_geometrically_rejected_candidate_cannot_be_rescued_by_cycle(self):
        edges = [edge(0, 1, pose(5)), edge(1, 2, pose(5))]
        result, _ = resolve_hypotheses([candidate(10, accepted=False)], edges, 0, 2, .3, 1.5)
        self.assertIsNone(result)


if __name__ == '__main__':
    unittest.main()
