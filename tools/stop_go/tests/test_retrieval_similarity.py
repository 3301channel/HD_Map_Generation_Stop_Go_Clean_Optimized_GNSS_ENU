"""CPU-only retrieval equivalence, directionality, and cache lifetime checks."""
import contextlib
import io
import struct
import sys
import unittest
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joint_registration import pair_schedule
from retrieval_similarity import DirectedSimilarityCache


# Frozen pre-memoization scheduler: compare complete ordered output rather than
# only candidate sets, because ties, first kind, and directed scores all matter.
def legacy_pair_schedule(nodes, by_session, by_physical, descriptors, similarity, args):
    """Bound pair retrieval without treating capture segments as new sessions.

    A masked forward-FoV descriptor can miss an opposite-heading overlap. For
    small sessions, test every cross-session pair. Larger sessions combine
    descriptor retrieval with distributed anchor views, without inventing a
    relation between station indices in different laps. Segment boundaries only
    change proposals; every proposed pair still needs the original geometry gates.
    """
    pairs = {}

    def add(a, b, kind):
        if a.index == b.index:
            return
        target, source = sorted((a, b), key=lambda node: node.index)
        key = target.index, source.index
        if key not in pairs:
            score = similarity(descriptors[key[0]], descriptors[key[1]])
            pairs[key] = (target, source, kind, score)

    def segment(node):
        return getattr(node, 'capture_segment_id', None)

    def segment_groups(values):
        groups = {}
        for node in values:
            groups.setdefault(segment(node), []).append(node)
        return list(groups.values())

    def anchors(values):
        positions = np.unique(np.linspace(0, len(values) - 1,
                              min(len(values), args.bootstrap_top_k)).round().astype(int))
        return [values[i] for i in positions]

    for values in by_session.values():
        groups = segment_groups(values)
        for group in groups:
            for span in range(1, args.local_neighbor_span + 1):
                for a, b in zip(group, group[span:]):
                    add(a, b, 'sequential' if span == 1 else 'local_redundancy')
        for a, b in zip(values, values[1:]):
            if segment(a) != segment(b):
                # A suspected break is still searchable, never a sequential or
                # required edge, and carries no motion or pose assumption.
                add(a, b, 'boundary_probe')
        if args.closed and len(values) > 3 and segment(values[0]) == segment(values[-1]):
            add(values[0], values[-1], 'loop_closure')
        for source in values:
            candidates = [target for target in values if target.index < source.index and
                          segment(target) == segment(source) and
                          abs(target.order_index - source.order_index) >= args.minimum_loop_separation]
            candidates.sort(key=lambda target: similarity(descriptors[target.index],
                                                          descriptors[source.index]), reverse=True)
            for target in candidates[:args.descriptor_top_k]:
                if similarity(descriptors[target.index], descriptors[source.index]) >= args.descriptor_minimum_similarity:
                    add(target, source, 'descriptor_loop')
        if len(groups) > 1:
            # Every station queries other segments, so short supplemental runs
            # have coverage in both index directions. Order proximity is not a
            # reason to suppress a cross-segment geometric proposal.
            for source in values:
                ranked = sorted((target for target in values if segment(target) != segment(source)),
                                key=lambda target: similarity(descriptors[target.index],
                                                              descriptors[source.index]), reverse=True)
                for target in ranked[:args.bootstrap_top_k]:
                    add(target, source, 'cross_segment_descriptor')
            group_anchors = [anchors(group) for group in groups]
            for position, source_anchors in enumerate(group_anchors):
                # Sample at most K targets from anchors distributed within each
                # other segment. Do not enumerate all segment pairs: many
                # singleton segments must not turn this into an exhaustive N².
                target_anchors = anchors([node for i, group in enumerate(group_anchors)
                                          if i != position for node in group])
                for source in source_anchors:
                    for target in target_anchors:
                        add(target, source, 'cross_segment_distributed')
    for values in by_physical.values():
        for a, b in combinations(values, 2):
            add(a, b, 'cross_session_anchor')
    for left, right in combinations(by_session.values(), 2):
        if len(left) * len(right) <= args.joint_exhaustive_cross_pairs:
            for a in left:
                for b in right:
                    add(a, b, 'cross_session_global')
            continue
        # Both directions avoid a short session receiving all candidates at one
        # endpoint. The bounded anchor grid does not use a guessed vehicle pose.
        for targets, sources in ((left, right), (right, left)):
            for source in sources:
                ranked = sorted(targets, key=lambda target: similarity(
                    descriptors[target.index], descriptors[source.index]), reverse=True)
                for target in ranked[:args.bootstrap_top_k]:
                    add(target, source, 'cross_session_descriptor')
        for a in anchors(left):
            for b in anchors(right):
                add(a, b, 'cross_session_distributed')
        # Whole-session anchors can miss a short supplemental segment. Retain
        # the old proposals, then give every segment its own distributed views.
        for sources, targets in ((left, right), (right, left)):
            if len(segment_groups(sources)) > 1:
                for group in segment_groups(sources):
                    for source in anchors(group):
                        for target in anchors(targets):
                            add(target, source, 'cross_session_distributed')
    return list(pairs.values())



def fixture(groups, **changes):
    nodes, sessions, physical = [], defaultdict(list), defaultdict(list)
    orders = defaultdict(int)
    for session, segment, count in groups:
        for _ in range(count):
            position = len(nodes)
            node = NS(index=position * 3 + 7, session=session,
                      capture_segment_id=segment, order_index=orders[session],
                      physical_station_id=f'station_{position}')
            orders[session] += 1
            nodes.append(node)
            sessions[session].append(node)
            physical[node.physical_station_id].append(node)
    args = NS(local_neighbor_span=2, closed=True, minimum_loop_separation=2,
              descriptor_top_k=3, descriptor_minimum_similarity=.2,
              bootstrap_top_k=2, joint_exhaustive_cross_pairs=0)
    for key, value in changes.items():
        setattr(args, key, value)
    descriptors = {node.index: position for position, node in enumerate(nodes)}
    return nodes, sessions, physical, descriptors, args


def signature(pairs):
    # Packed doubles catch differences hidden by equality, e.g. signed zero.
    return [(a.index, b.index, kind, struct.pack('!d', score))
            for a, b, kind, score in pairs]


class RetrievalSimilarityTests(unittest.TestCase):
    def compare_schedule(self, data, similarity):
        nodes, sessions, physical, descriptors, args = data
        legacy_calls, cached_calls = Counter(), Counter()
        def counted(counter):
            def calculate(a, b):
                # Values in real-descriptor tests are not hashable.
                counter[(id(a), id(b))] += 1
                return similarity(a, b)
            return calculate
        expected = legacy_pair_schedule(nodes, sessions, physical, descriptors,
                                        counted(legacy_calls), args)
        before = dict(vars(args))
        with contextlib.redirect_stdout(io.StringIO()):
            actual = pair_schedule(nodes, sessions, physical, descriptors,
                                   counted(cached_calls), args)
        self.assertEqual(signature(actual), signature(expected))
        self.assertEqual(vars(args), before)
        self.assertTrue(all(count == 1 for count in cached_calls.values()))
        self.assertLess(sum(cached_calls.values()), sum(legacy_calls.values()))
        return actual, cached_calls

    def test_directional_scores_segments_anchors_and_order(self):
        data = fixture([('a', 'first', 4), ('a', 'second', 3), ('b', 'other', 4)])
        nodes, _, physical, _, _ = data
        physical['station_0'].append(nodes[7])
        result, calls = self.compare_schedule(data, lambda a, b: ((a * 7 + b * 13) % 19) / 19.)
        self.assertTrue(any((b, a) in calls for a, b in calls))
        kinds = {row[2] for row in result}
        self.assertIn('cross_segment_descriptor', kinds)
        self.assertIn('cross_session_anchor', kinds)
        self.assertIn('cross_session_descriptor', kinds)

    def test_ties_keep_first_kind_and_insertion_order(self):
        data = fixture([('a', 'one', 5), ('a', 'two', 3), ('b', 'three', 4)])
        self.compare_schedule(data, lambda a, b: .5)

    def test_exhaustive_and_unsegmented_schedules(self):
        data = fixture([('a', None, 5), ('b', None, 4)], joint_exhaustive_cross_pairs=20)
        self.compare_schedule(data, lambda a, b: float((a + b) % 3))
        for node in data[0]:
            del node.capture_segment_id
        self.compare_schedule(data, lambda a, b: float((a + b) % 3))

    def test_real_descriptor_reductions_are_bitwise_preserved(self):
        from register_stations import ScanDescriptor, descriptor_similarity
        data = fixture([('a', 'one', 3), ('a', 'two', 2), ('b', 'other', 3)])
        rng = np.random.default_rng(291)
        descriptors = data[3]
        for index in descriptors:
            descriptors[index] = ScanDescriptor(
                rng.lognormal(0., 3., (20, 60)).astype(np.float32),
                rng.random((20, 60)) < .6)
        self.compare_schedule(data, descriptor_similarity)

    def test_schedule_cache_does_not_survive_descriptor_changes(self):
        data = fixture([('a', 'one', 5), ('b', 'other', 3)])
        first, _ = self.compare_schedule(data, lambda a, b: float(a + b))
        for index in data[3]:
            data[3][index] += 100
        second, _ = self.compare_schedule(data, lambda a, b: float(a + b))
        self.assertNotEqual(signature(first), signature(second))

    def test_directed_cache_preserves_nan_and_signed_zero(self):
        calls = []
        def similarity(a, b):
            calls.append((a, b))
            return -0. if a < b else float('nan')
        cache = DirectedSimilarityCache({10: 1, 20: 2}, similarity)
        for _ in range(2):
            self.assertEqual(struct.pack('!d', cache(10, 20)), struct.pack('!d', -0.))
            self.assertTrue(np.isnan(cache(20, 10)))
        self.assertEqual(calls, [(1, 2), (2, 1)])
        self.assertEqual(cache.stats()['hits'], 2)

    def test_fixed_memory_fallback_recomputes_evictions_exactly(self):
        values = {index: index for index in range(20)}
        cache = DirectedSimilarityCache(values, lambda a, b: float(a * 100 + b), maximum_bytes=32)
        for a, b in [(1, 2), (2, 1), (19, 18), (1, 2), (19, 18), (19, 18)]:
            self.assertEqual(cache(a, b), float(a * 100 + b))
        stats = cache.stats()
        self.assertEqual(stats['mode'], 'direct_mapped')
        self.assertLessEqual(stats['storage_bytes'], 32)
        self.assertLessEqual(stats['cached_entries'], 2)
        self.assertGreater(stats['evictions'], 0)
        self.assertGreater(stats['hits'], 0)
        self.assertEqual(stats['requests'], stats['hits'] + stats['evaluations'])

    def test_dense_memory_bound_for_1165_stations(self):
        cache = DirectedSimilarityCache(dict.fromkeys(range(1165), 0), lambda a, b: .5)
        stats = cache.stats()
        self.assertEqual(stats['mode'], 'dense')
        self.assertEqual(stats['storage_bytes'], 1165 * 1165 * 9)
        self.assertLess(stats['storage_bytes'], 12 * 1024 * 1024)
        self.assertEqual(stats['cached_entries'], 0)

    def test_failed_evaluation_is_not_cached(self):
        calls = []
        def score(a, b):
            calls.append((a, b))
            if len(calls) == 1:
                raise ValueError('unavailable')
            return .5
        cache = DirectedSimilarityCache({1: 1, 2: 2}, score)
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            cache(1, 2)
        self.assertEqual(cache(1, 2), .5)
        self.assertEqual(cache(1, 2), .5)
        self.assertEqual(len(calls), 2)

    def test_empty_schedule(self):
        data = fixture([])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pair_schedule(*data[:4], lambda a, b: 0., data[4]), [])


if __name__ == '__main__':
    unittest.main()
