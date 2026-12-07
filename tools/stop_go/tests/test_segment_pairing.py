"""CPU-only segment proposal checks; no registration, GNSS or map generation."""
import copy
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auto_connectivity import plan_connectivity_repairs
from joint_registration import pair_schedule


def stations(groups):
    result = []
    orders = defaultdict(int)
    for session, segment, count in groups:
        for _ in range(count):
            index = len(result)
            result.append(NS(index=index, session=session, capture_segment_id=segment,
                             order_index=orders[session], station_id=f'capture_{index}',
                             physical_station_id=f'physical_{index}'))
            orders[session] += 1
    return result


def options(**changes):
    values = dict(local_neighbor_span=2, closed=False, minimum_loop_separation=100,
                  descriptor_top_k=2, descriptor_minimum_similarity=.8,
                  bootstrap_top_k=2, joint_exhaustive_cross_pairs=0,
                  height_yaw_candidates=24, joint_minimum_cross_pairs=3,
                  joint_minimum_cross_stations=2)
    values.update(changes)
    return NS(**values)


def schedule(nodes, args=None, similarity=lambda a, b: -abs(a-b)):
    sessions, physical = defaultdict(list), defaultdict(list)
    for node in nodes:
        sessions[node.session].append(node)
        physical[node.physical_station_id].append(node)
    return pair_schedule(nodes, sessions, physical, {node.index: node.index for node in nodes},
                         similarity, args or options())


def kinds(pairs):
    return {(a.index, b.index): kind for a, b, kind, _ in pairs}


def accepted(a, b):
    return dict(target=a, source=b, kind='measured', metrics=dict(
        accepted=True, rejection_reasons=[], transform=np.eye(4), score=1.))


class SegmentPairingTests(unittest.TestCase):
    def test_misordered_labels_and_missing_stations_do_not_join_segments(self):
        nodes = stations([('lap', 'first', 3), ('lap', 'after_gap', 2), ('lap', 'supplement', 1)])
        # Physical labels are deliberately nonsequential and have missing IDs.
        for node, label in zip(nodes, ['50', '2', '17', '9', '80', '4']):
            node.station_id = label
            node.physical_station_id = f'physical_{label}'
        result = kinds(schedule(nodes, options(closed=True)))
        self.assertEqual({key for key, kind in result.items() if kind == 'sequential'},
                         {(0, 1), (1, 2), (3, 4)})
        self.assertEqual({key for key, kind in result.items() if kind == 'local_redundancy'}, {(0, 2)})
        self.assertEqual({key for key, kind in result.items() if kind == 'boundary_probe'},
                         {(2, 3), (4, 5)})
        self.assertNotIn('loop_closure', result.values())
        self.assertEqual(nodes[0].station_id, '50')

    def test_cross_segment_descriptor_is_bidirectional_despite_order_proximity(self):
        nodes = stations([('lap', 'a', 3), ('lap', 'b', 3)])
        scores = {(0, 4): 10., (0, 3): 9., (1, 5): 8., (2, 5): 11.}
        result = kinds(schedule(nodes, options(bootstrap_top_k=1),
                                lambda a, b: scores.get(tuple(sorted((a, b))), -100.)))
        # 0 chooses 4, while 3 chooses 0; 1 chooses 5, while 5 chooses 2.
        for key in [(0, 4), (0, 3), (1, 5), (2, 5)]:
            self.assertEqual(result[key], 'cross_segment_descriptor')
        self.assertEqual(result[(2, 3)], 'boundary_probe')

    def test_distributed_views_cover_descriptor_blind_segment_ends(self):
        nodes = stations([('lap', 'a', 10), ('lap', 'b', 10)])
        def score(a, b):
            return 100.*(a in (4, 5)) + 100.*(b in (14, 15)) - abs(a-b)/100.
        result = kinds(schedule(nodes, similarity=score))
        self.assertEqual(result[(0, 19)], 'cross_segment_distributed')
        self.assertEqual(result[(9, 19)], 'cross_segment_distributed')

    def test_single_station_supplement_receives_cross_session_distributed_coverage(self):
        nodes = stations([('lap_a', 'a', 5), ('lap_a', 'supplement', 1),
                          ('lap_a', 'b', 5), ('lap_b', 'other', 10)])
        result = kinds(schedule(nodes, similarity=lambda a, b: -float(a+b)))
        self.assertEqual(result[(5, 20)], 'cross_session_distributed')
        self.assertIn((5, 11), result)
        self.assertTrue(any(5 in key and nodes[key[0]].session == nodes[key[1]].session
                            for key in result))

    def test_many_singleton_segments_keep_candidate_count_bounded(self):
        nodes = stations([('lap', f'segment_{i}', 1) for i in range(80)])
        result = schedule(nodes)
        self.assertLessEqual(len(result), len(nodes)*(2 + 2*2 + 1))
        self.assertLess(len(result), len(nodes)*(len(nodes)-1)//4)
        self.assertEqual({node.index for pair in result for node in pair[:2]}, set(range(80)))
        self.assertFalse(any(kind in ('sequential', 'local_redundancy') for _, _, kind, _ in result))

    def test_no_gnss_duplicate_proposals_or_identity_mutations(self):
        nodes = stations([('lap_a', 'a', 3), ('lap_a', 'b', 2), ('lap_b', 'c', 3)])
        nodes[5].physical_station_id = nodes[0].physical_station_id
        before = copy.deepcopy([vars(node) for node in nodes])
        args = options(joint_exhaustive_cross_pairs=100)
        args_before = vars(args).copy()
        result = schedule(nodes, args)
        self.assertEqual(len(result), len(kinds(result)))
        self.assertEqual(kinds(result)[(0, 5)], 'cross_session_anchor')
        self.assertEqual(before, [vars(node) for node in nodes])
        self.assertEqual(args_before, vars(args))
        self.assertEqual({node.session for node in nodes}, {'lap_a', 'lap_b'})
        self.assertFalse(any(hasattr(node, 'pose') or hasattr(node, 'gnss') for node in nodes))

    def test_legacy_unsegmented_schedule_is_preserved(self):
        nodes = stations([('a', None, 3), ('b', None, 3)])
        nodes[3].physical_station_id = nodes[0].physical_station_id
        args = options(local_neighbor_span=1, minimum_loop_separation=2,
                       descriptor_minimum_similarity=-100., joint_exhaustive_cross_pairs=9)
        result = kinds(schedule(nodes, args))
        expected = {(0, 1): 'sequential', (1, 2): 'sequential', (0, 2): 'descriptor_loop',
                    (3, 4): 'sequential', (4, 5): 'sequential', (3, 5): 'descriptor_loop',
                    (0, 3): 'cross_session_anchor'}
        expected.update({(a, b): 'cross_session_global' for a in range(3) for b in range(3, 6)
                         if (a, b) != (0, 3)})
        self.assertEqual(result, expected)
        for node in nodes:
            del node.capture_segment_id
        self.assertEqual(kinds(schedule(nodes, args)), expected)

    def test_repair_capture_neighbors_stay_within_segments(self):
        nodes = stations([('lap', 'a', 3), ('lap', 'b', 2)])
        report = plan_connectivity_repairs(nodes, [], options(), max_pairs=32)
        self.assertTrue(report['pairs'])
        for item in report['pairs']:
            self.assertEqual(item['reason'], 'same_session_capture_neighbor')
            self.assertEqual(nodes[item['target']].capture_segment_id,
                             nodes[item['source']].capture_segment_id)
        self.assertEqual({req['session'] for req in report['requirements']}, {'lap'})

    def test_repair_anchor_neighbors_do_not_jump_segment_boundary(self):
        nodes = stations([('old', 'a', 3), ('old', 'b', 1), ('new', 'c', 1)])
        # The accepted internal edge spans the break; only its measured two-hop
        # paths may cross it, not capture-neighbor expansion from anchor 2.
        rows = [accepted(0, 1), accepted(1, 2), accepted(0, 3), accepted(2, 4)]
        report = plan_connectivity_repairs(nodes, rows, options(), max_pairs=32)
        pairs = {(item['target'], item['source']): item for item in report['pairs']}
        self.assertNotIn((3, 4), pairs)
        self.assertIn((0, 4), pairs)
        self.assertEqual(pairs[(0, 4)]['reason'], 'accepted_anchor_capture_neighbor')

    def test_measured_two_hop_can_still_cross_segments(self):
        nodes = stations([('old', 'a', 2), ('old', 'b', 1), ('new', 'c', 1)])
        rows = [accepted(0, 1), accepted(1, 2), accepted(1, 3)]
        report = plan_connectivity_repairs(nodes, rows, options())
        proposal = next(item for item in report['pairs'] if (item['target'], item['source']) == (2, 3))
        self.assertEqual(proposal['reason'], 'unambiguous_accepted_two_hop_neighbor')
        self.assertEqual(report['station_count'], 4)
        self.assertTrue(report['thresholds_unchanged'])

    def test_repair_dict_nodes_and_absent_segments_retain_legacy_behavior(self):
        nodes = stations([('old', None, 4), ('new', None, 1)])
        rows = [accepted(0, 1), accepted(1, 2), accepted(2, 3), accepted(1, 4)]
        initial = plan_connectivity_repairs(nodes, rows, options())
        for node in nodes:
            del node.capture_segment_id
        self.assertEqual(initial, plan_connectivity_repairs([vars(n) for n in nodes], rows, options()))


if __name__ == '__main__':
    unittest.main()
