import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stationary_interval import StationaryPolicy, _Frame, _compare, analyze_stationary_interval


def structured_scene():
    a, b = np.meshgrid(np.linspace(.15, 1.35, 8), np.linspace(.15, 1.35, 8))
    a, b = a.ravel(), b.ravel()
    parts = []
    for i in range(4):
        for j in range(3):
            parts.append(np.column_stack((4.5 + i * 1.5 + a, 3 + j * 1.5 + b,
                                          np.full(len(a), -1.3))))
            parts.append(np.column_stack((np.full(len(a), 4.5 + i * 1.5 + .7),
                                          -7.5 + j * 1.5 + a, b)))
    return np.concatenate(parts)


class StationaryIntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xyz = structured_scene()

    def frames(self, count=31, shift_at=None):
        for i in range(count):
            yield i * .1, self.xyz + ([.2, 0, .1] if shift_at is not None and i >= shift_at else 0)

    def test_stable_full_and_json_safe(self):
        result = analyze_stationary_interval(self.frames())
        self.assertEqual(result['decision'], 'full')
        self.assertIsNone(result['interval'])
        self.assertEqual(result['selected_frame_count'], 31)
        json.dumps(result, allow_nan=False)

    def test_guarded_five_window_prefix(self):
        result = analyze_stationary_interval(self.frames(40, shift_at=26))
        self.assertEqual(result['decision'], 'trim')
        self.assertAlmostEqual(result['interval']['end_s'], 2.45)
        self.assertEqual(result['interval']['frame_indices'], list(range(25)))
        self.assertEqual(result['interval']['distinct_windows'], 5)
        self.assertEqual(len(result['frames']), 40)  # Tail is still audited.

    def test_origin_preserved(self):
        result = analyze_stationary_interval(((t + 11.0, x) for t, x in self.frames(40, 26)))
        self.assertEqual(result['decision'], 'trim')
        self.assertAlmostEqual(result['interval']['start_s'], 11)
        self.assertAlmostEqual(result['interval']['end_s'], 13.45)

    def test_four_windows_cannot_trim(self):
        result = analyze_stationary_interval(self.frames(40, 20))
        self.assertEqual(result['decision'], 'uncertain')
        self.assertIsNone(result['interval'])

    def test_planar_ground_alone_is_not_static_certificate(self):
        ground = self.xyz[self.xyz[:, 2] < 0]
        result = analyze_stationary_interval((i * .1, ground) for i in range(31))
        self.assertEqual(result['decision'], 'uncertain')

    def test_one_bad_frame_cannot_trigger_trim(self):
        frames = [(t, xyz + ([.2, 0, .1] if i == 26 else 0))
                  for i, (t, xyz) in enumerate(self.frames())]
        self.assertEqual(analyze_stationary_interval(frames)['decision'], 'uncertain')

    def test_receipt_gap_is_uncertain(self):
        result = analyze_stationary_interval((t + (1 if t >= 2.6 else 0), x)
                                             for t, x in self.frames(40, 26))
        self.assertEqual(result['reason'], 'receipt_gap_requires_review')

    def test_time_regression_and_duplicate_rejected(self):
        for t in [0, -.1, float('nan')]:
            with self.assertRaises(ValueError):
                analyze_stationary_interval([(0, self.xyz), (t, self.xyz)])

    def test_invalid_policy_and_short_window_rejected(self):
        for kwargs in [{'minimum_windows': 4}, {'window_seconds': .01},
                       {'policy': {'query_points': 0}}, {'policy': {'minimum_nn_fraction': 2}}]:
            with self.assertRaises(ValueError):
                analyze_stationary_interval([], **kwargs)

    def test_nonfinite_is_uncertain_not_silently_removed(self):
        frames = list(self.frames(40, 26))
        broken = self.xyz.copy()
        broken[0, 0] = np.nan
        frames[30] = (3., broken)
        result = analyze_stationary_interval(frames)
        self.assertEqual(result['reason'], 'nonfinite_raw_input_requires_review')
        json.dumps(result, allow_nan=False)

    def test_empty_frames_uncertain(self):
        result = analyze_stationary_interval([(i * .1, np.empty((0, 3))) for i in range(31)])
        self.assertEqual(result['decision'], 'uncertain')
        self.assertEqual(analyze_stationary_interval([])['reason'], 'no_frames')

    def test_mutable_input_buffer_owned(self):
        def generator():
            buffer = self.xyz.copy()
            for i in range(40):
                buffer[:] = self.xyz + ([.2, 0, .1] if i >= 26 else 0)
                yield i * .1, buffer
        result = analyze_stationary_interval(generator())
        self.assertEqual(result['decision'], 'trim')

    def test_reverse_nn_rejects_partial_view(self):
        p = StationaryPolicy()
        large = _Frame(0, 0, self.xyz, p)
        small = _Frame(1, .1, self.xyz[:len(self.xyz) // 2], p)
        result = _compare(small, large, p)
        self.assertEqual(result['forward']['fraction'], 1.)
        self.assertLess(result['reverse']['fraction'], .95)
        self.assertFalse(result['compatible'])

    def test_window_pairs_catch_drift_hidden_by_anchor_tolerance(self):
        frames = []
        for i in range(31):
            window = i // 5
            dz = 0 if window == 0 else (.02 if window % 2 else -.02)
            frames.append((i * .1, self.xyz + [0, 0, dz]))
        result = analyze_stationary_interval(frames)
        self.assertTrue(all(row['compatible'] for row in result['frames']))
        self.assertEqual(result['decision'], 'uncertain')
        self.assertEqual(result['reason'], 'window_representative_disagreement')

    def test_fewer_than_two_frames_per_window_cannot_claim_stability(self):
        result = analyze_stationary_interval([(i * .5, self.xyz) for i in range(6)],
                                             policy={'maximum_frame_gap_s': .6})
        self.assertEqual(result['decision'], 'uncertain')

    def test_representative_resource_limit_fail_closed(self):
        result = analyze_stationary_interval(self.frames(), policy={'maximum_window_representatives': 3})
        self.assertEqual(result['reason'], 'representative_limit_exceeded')


if __name__ == '__main__':
    unittest.main()
