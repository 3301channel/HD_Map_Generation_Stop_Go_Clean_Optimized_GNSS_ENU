"""Lifecycle regressions for directional factors alongside original full edges."""
import contextlib
import copy
import csv
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import register_stations as reg
import joint_registration as joint
from joint_hypotheses import solve_joint


def pose(x=0., y=0.):
    matrix = np.eye(4)
    matrix[:2, 3] = [x, y]
    return matrix


def nodes(count=2):
    return [reg.Node(i, 'run01', f'S{i:04}', f'run01/S{i:04}', Path(f'/unused/{i}.pcd'), i)
            for i in range(count)]


def measurement(target=0, source=1, transform=None):
    return {'target': target, 'source': source, 'kind': 'fixture', 'metrics': {
        'transform': pose(source-target) if transform is None else transform,
        'information': np.eye(6), 'accepted': True, 'rejection_reasons': [], 'score': 1.,
        'fitness': .9, 'rmse': .1, 'reverse_fitness': .9, 'reverse_rmse': .1,
        'reciprocal_translation': .001, 'reciprocal_rotation_deg': .001,
        'information_ratio': .1, 'descriptor_similarity': .9, 'hypothesis': 'fixture'}}


def factor(label='surface', source=1):
    return {'target': 0, 'source': source, 'label': label, 'kind': 'stable_structure_directional',
            'source_points': np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]),
            'target_points': np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]),
            'target_normals': np.tile([0., 1., 0.], (3, 1)),
            'weights': np.full(3, 1./np.sqrt(3)), 'sigma_m': .05, 'holdout': []}


def settings(**changes):
    values = dict(maximum_post_translation=.3, maximum_post_rotation=1.5,
        initialization='overlap', require_cross_session_redundancy=True, level_prior_deg=0.,
        robust_loss_scale=.35, stable_structure_constraints=True, maximum_structure_pairs=12,
        output_dir=None, resume_candidates='mocked-bound-cache', ray_consistency=False,
        graph_selection='joint', global_search='height-yaw', random_seed=0,
        session=[], coarse_voxel=.4, fine_voxel=.15, cache_size=4,
        maximum_ray_contradiction=.05, minimum_ray_support=200, minimum_ray_contradictions=20,
        minimum_fitness=.35, maximum_rmse=.25, maximum_reciprocal_translation=.1,
        maximum_reciprocal_rotation=.5, minimum_information_ratio=1.e-6,
        minimum_observability_ratio=1.e-4, local_neighbor_span=2,
        ambiguity_translation=.5, ambiguity_rotation=5., ambiguity_score_margin=.05,
        bootstrap_top_k=3)
    values.update(changes)
    return SimpleNamespace(**values)


def success():
    return SimpleNamespace(success=True, message='controlled success', status=1, nfev=2, cost=0.)


class StructureRefinementIntegrationTests(unittest.TestCase):
    def test_adjuster_adds_factors_without_replacing_or_pruning_original_edges(self):
        ns = nodes(3)
        records = [measurement(0, 1), measurement(1, 2), measurement(0, 2)]
        baseline = [pose(i) for i in range(3)]
        revised = [pose(0), pose(1, .05), pose(2, .05)]
        factors = [factor(source=2)]
        with patch.object(reg, 'optimize', side_effect=[(baseline, success()), (revised, success())]) as optimize, \
                patch('stable_structure_constraints.collect_constraints', return_value=(factors, {})), \
                patch('stable_structure_constraints.validate_constraints', return_value={'passed': True}), \
                contextlib.redirect_stdout(io.StringIO()):
            refine = joint.make_model_refiner(reg, ns, settings(), SimpleNamespace())
            geometric = refine(dict(enumerate(baseline)), records)
            self.assertNotIn('surface_refinement', geometric)
            adjust = joint.make_surface_adjuster(reg, ns, settings(), SimpleNamespace())
            result = adjust(geometric['poses'], records)
        self.assertTrue(result['surface_refinement']['applied'])
        self.assertEqual(result['measurements'], 3)
        self.assertFalse(result['measurements_pruned'])
        first, second = optimize.call_args_list
        self.assertNotIn('surface_constraints', first.kwargs)
        self.assertEqual(len(second.args[1]), 3)
        self.assertIs(second.kwargs['surface_constraints'], factors)
        for edge, record in zip(second.args[1], records):
            np.testing.assert_array_equal(edge.transform, record['metrics']['transform'])
            np.testing.assert_array_equal(edge.information, record['metrics']['information'])
        self.assertIs(adjust.constraint_sets[0]['factors'], factors)
        np.testing.assert_array_equal(adjust.constraint_sets[0]['reference'], baseline)

    def test_failed_conditional_check_retains_original_optimized_pose(self):
        self._check_rejected_surface(conditional=False, revised=pose(1, .05), edge_pass=True)

    def test_original_full_edge_residual_violation_retains_original_pose(self):
        self._check_rejected_surface(conditional=True, revised=pose(3), edge_pass=False)

    def _check_rejected_surface(self, conditional, revised, edge_pass):
        ns, records = nodes(), [measurement()]
        baseline = [pose(), pose(1)]
        with patch.object(reg, 'optimize', return_value=([pose(), revised], success())), \
                patch('stable_structure_constraints.collect_constraints', return_value=([factor()], {})), \
                patch('stable_structure_constraints.validate_constraints', return_value={'passed': conditional}), \
                contextlib.redirect_stdout(io.StringIO()):
            adjust = joint.make_surface_adjuster(reg, ns, settings(), SimpleNamespace())
            result = adjust(dict(enumerate(baseline)), records)
        self.assertTrue(result['accepted'])
        self.assertFalse(result['surface_refinement']['applied'])
        self.assertEqual(result['surface_refinement']['all_original_measurements_retained_and_passed'], edge_pass)
        self.assertEqual(adjust.constraint_sets, [])
        np.testing.assert_array_equal(list(result['poses'].values()), baseline)

    def test_partial_factor_cannot_repair_original_graph_disconnectivity(self):
        ns = nodes(3)
        with patch.object(reg, 'optimize') as optimize, \
                patch('stable_structure_constraints.collect_constraints', return_value=([factor(source=2)], {})) as collect, \
                contextlib.redirect_stdout(io.StringIO()):
            refine = joint.make_model_refiner(reg, ns, settings(), SimpleNamespace())
            result = refine({i: pose(i) for i in range(3)}, [measurement(0, 1)])
        self.assertFalse(result['accepted'])
        self.assertTrue(result['geometric_rejection'])
        optimize.assert_not_called()
        collect.assert_not_called()

    def test_selected_pose_carries_its_own_factors_and_reference_to_final_stage(self):
        ns, record = nodes(), measurement()
        rows = [{**record, 'target_label': 'run01/S0000', 'source_label': 'run01/S0001'}]
        baseline_a, revised_a = [pose(), pose(1, .1)], [pose(), pose(1, .05)]
        baseline_b, revised_b = [pose(), pose(1, .2)], [pose(), pose(1, .15)]
        factors_a, factors_b = [factor('a')], [factor('b')]
        seen_records = []

        def recovery(*args):
            args[-1]['joint_selection']['scheduled_pairs'] = len(rows)
            return copy.deepcopy(rows)

        def selected(nodes_, records, args, model_refiner, pose_adjuster, **kwargs):
            seen_records.extend(records)
            first = model_refiner(dict(enumerate(baseline_a)), records)
            pose_adjuster(first['poses'], records)
            second = model_refiner(dict(enumerate(baseline_b)), records)
            chosen = pose_adjuster(second['poses'], records)
            return list(chosen['poses'].values()), records, {'status': 'selected', 'best_support_pairs': len(records)}

        state = {'attempts': []}
        with patch.object(joint, 'recovery_pair_results', side_effect=recovery), \
                patch('joint_hypotheses.solve_joint', side_effect=selected), \
                patch.object(reg, 'optimize', side_effect=[(baseline_a, success()), (revised_a, success()),
                                                         (baseline_b, success()), (revised_b, success())]), \
                patch('stable_structure_constraints.collect_constraints', side_effect=[(factors_a, {}), (factors_b, {})]), \
                patch('stable_structure_constraints.validate_constraints', return_value={'passed': True}), \
                contextlib.redirect_stdout(io.StringIO()):
            poses, edges = joint.collect_and_select(reg, ns, {'run01': ns}, {}, SimpleNamespace(), {},
                {i: f'run01/S{i:04}' for i in range(2)}, settings(), state)
        self.assertEqual(len(seen_records), 1)  # Partial surfaces never enter full-edge support counts.
        self.assertEqual(len(edges), 1)
        self.assertEqual(state['joint_selection']['best_support_pairs'], 1)
        self.assertIs(state['_surface_constraints'], factors_b)
        np.testing.assert_array_equal(state['_surface_reference_poses'], baseline_b)
        np.testing.assert_array_equal(poses, revised_b)

    def _run_final(self, output, *, conditional=True, violate_original=False, ray_accept=True):
        ns, args = nodes(), settings()
        baseline = [pose(), pose(1, .1)]
        selected = [pose(), pose(1)]
        factors = [factor()]
        edge = reg.edge_from_metrics(ns[0], ns[1], 'fixture_joint_selected', True,
                                     measurement(transform=pose(1, .1))['metrics'])
        state = {}
        ray_check = Mock(return_value={'accepted': ray_accept, 'status': 'controlled-ray'})

        def choose(reg_, nodes_, by_session, by_physical, cache, priors, labels, args_, state_):
            state_.update(_surface_constraints=factors, _surface_reference_poses=baseline,
                          stable_structure_constraints={'enabled': True, 'applied': True},
                          joint_selection={'status': 'selected'}, _ray_pose_validator=ray_check)
            return selected, [edge]

        def optimize(initial, edges, args_, **kwargs):
            self.assertEqual(len(edges), 1)
            self.assertIs(edges[0], edge)
            if violate_original:
                return [pose(), pose(2)], success()
            # Regression oracle: dropping the factors restores the biased old graph.
            return (selected if kwargs.get('surface_constraints') is factors else baseline), success()

        with patch.object(reg, 'load_nodes', return_value=(ns, {'run01': ns}, {})), \
                patch.object(reg, 'load_motion_priors', return_value=({}, {'source': None})), \
                patch.object(reg, 'CloudCache', return_value=SimpleNamespace()), \
                patch.object(joint, 'collect_and_select', side_effect=choose), \
                patch.object(reg, 'optimize', side_effect=optimize) as optimize_mock, \
                patch('stable_structure_constraints.validate_constraints', return_value={'passed': conditional}) as validate, \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                code = reg.run_registration(args, output, state)
            except RuntimeError as error:
                return {'error': error, 'state': state, 'optimize': optimize_mock,
                        'validate': validate, 'ray': ray_check, 'factors': factors, 'reference': baseline}
        return {'code': code, 'state': state, 'optimize': optimize_mock,
                'validate': validate, 'ray': ray_check, 'factors': factors, 'reference': baseline}

    def test_final_optimizer_retains_selected_factors_and_revalidates_before_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = self._run_final(output)
            self.assertNotIn('error', result)
            self.assertEqual(result['code'], 0)
            self.assertIs(result['optimize'].call_args.kwargs['surface_constraints'], result['factors'])
            self.assertIs(result['validate'].call_args.args[0], result['factors'])
            self.assertIs(result['validate'].call_args.args[1], result['reference'])
            np.testing.assert_array_equal(result['validate'].call_args.args[2], [pose(), pose(1)])
            self.assertTrue(result['state']['stable_structure_constraints']['final_conditional_validation']['passed'])
            result['ray'].assert_called_once()
            with (output/'station_poses.csv').open() as stream:
                saved = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(saved[1]['y']), 0.)

    def test_final_conditional_failure_stops_pose_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = self._run_final(output, conditional=False)
            self.assertIn('final directional surface constraints failed', str(result['error']))
            self.assertFalse((output/'station_poses.csv').exists())
            result['ray'].assert_not_called()

    def test_final_full_edge_violation_cannot_be_pruned_for_partial_factors(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = self._run_final(output, violate_original=True)
            self.assertIn('joint graph evidence changed', str(result['error']))
            self.assertFalse((output/'station_poses.csv').exists())
            result['validate'].assert_not_called()

    def test_final_raw_ray_failure_still_blocks_surface_refined_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = self._run_final(output, ray_accept=False)
            self.assertIn('independent observed-ray views', str(result['error']))
            self.assertFalse((output/'station_poses.csv').exists())
            result['validate'].assert_called_once()
            result['ray'].assert_called_once()

    def test_directional_factors_cannot_collapse_full_graph_ambiguity(self):
        ns = nodes(10)
        records = [measurement(i, i+1) for i in range(9)]
        modes = [{i: pose(i*scale) for i in range(10)} for scale in (1.04, .96)]
        directional = factor(source=9)
        directional['source_points'] = np.array([[0., 0., 0.], [0., 1., 0.], [0., 2., 0.]])
        directional['target_points'] = directional['source_points'] + [9., 0., 0.]
        directional['target_normals'] = np.tile([1., 0., 0.], (3, 1))

        def optimize(initial, edges, args, **kwargs):
            # Two controlled full-graph converged outcomes remain distinct and
            # satisfy all original residual limits. Surfaces must not supply
            # the missing uniqueness evidence by making them numerically equal.
            return ([pose(i) for i in range(10)] if kwargs.get('surface_constraints')
                    else [p.copy() for p in initial]), success()

        for enabled in (False, True):
            args = settings(stable_structure_constraints=enabled)
            with patch('joint_hypotheses._session_models', return_value=(copy.deepcopy(modes), {})), \
                    patch.object(reg, 'optimize', side_effect=optimize), \
                    patch('stable_structure_constraints.collect_constraints', return_value=([directional], {})) as collect, \
                    patch('stable_structure_constraints.validate_constraints', return_value={'passed': True}), \
                    contextlib.redirect_stdout(io.StringIO()):
                poses, selected, diagnostic = solve_joint(ns, records, args,
                    model_refiner=joint.make_model_refiner(reg, ns, args, SimpleNamespace()),
                    pose_adjuster=joint.make_surface_adjuster(reg, ns, args, SimpleNamespace()) if enabled else None)
            with self.subTest(surface_enabled=enabled):
                self.assertIsNone(poses, 'Directional factors must not resolve an ambiguous original full graph')
                self.assertEqual(selected, [])
                self.assertEqual(diagnostic['status'], 'ambiguous_joint_consensus')
                collect.assert_not_called()
                if enabled:
                    self.assertEqual(diagnostic['pose_adjustment']['status'], 'skipped_original_graph_ambiguity')

    def test_unique_full_graph_adjustment_keeps_original_support_vote_count(self):
        ns = nodes(3)
        records = [measurement(0, 1), measurement(1, 2), measurement(0, 2)]
        baseline = [pose(i) for i in range(3)]
        revised = [pose(), pose(1, .04), pose(2, .04)]
        args = settings()
        with patch('joint_hypotheses._session_models', return_value=([dict(enumerate(baseline))], {})), \
                patch.object(reg, 'optimize', side_effect=[(baseline, success()), (revised, success())]), \
                patch('stable_structure_constraints.collect_constraints', return_value=([factor(source=2)], {})) as collect, \
                patch('stable_structure_constraints.validate_constraints', return_value={'passed': True}), \
                contextlib.redirect_stdout(io.StringIO()):
            poses, selected, diagnostic = solve_joint(ns, records, args,
                model_refiner=joint.make_model_refiner(reg, ns, args, SimpleNamespace()),
                pose_adjuster=joint.make_surface_adjuster(reg, ns, args, SimpleNamespace()))
        self.assertEqual(diagnostic['status'], 'selected')
        self.assertEqual(diagnostic['best_support_pairs'], 3)
        self.assertEqual(len(selected), 3)
        self.assertFalse(diagnostic['pose_adjustment']['support_recomputed'])
        self.assertFalse(diagnostic['pose_adjustment']['can_resolve_ambiguity'])
        np.testing.assert_array_equal(poses, revised)
        collect.assert_called_once()


if __name__ == '__main__':
    unittest.main()
