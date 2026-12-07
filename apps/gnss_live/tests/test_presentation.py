"""Pure state/trajectory tests; no ROS, GPU, maps or recorded bags."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from presentation import AntennaPresentation

EPOCH = 1_800_000_000_000_000_000


def stamp(seconds):
    return EPOCH + round(seconds*1e9)


def fix(seconds, x=0., **changes):
    value = dict(stamp_ns=stamp(seconds), llh=[20., 30., x], frame_id='gnss_antenna', status=2)
    value.update(changes)
    return value


def quality(seconds, **changes):
    value = dict(receipt_ns=stamp(seconds), gga_quality=4, valid=True, rtk_fixed=True,
                 stale=False, checksum_valid=True, syntax_valid=True, driver_accepted=True,
                 frame_id='gnss_antenna')
    value.update(changes)
    return value


class PresentationTests(unittest.TestCase):
    def setUp(self):
        self.model = AntennaPresentation(lambda llh: [llh[2], 0., 0.])

    def pair(self, seconds, x=0., model=None, quality_first=False):
        model = model or self.model
        wall = stamp(seconds)
        if quality_first:
            model.on_quality(quality(seconds), seconds, wall)
            return model.on_fix(fix(seconds, x), seconds, wall)
        model.on_fix(fix(seconds, x), seconds, wall)
        return model.on_quality(quality(seconds), seconds, wall)

    def test_waiting_to_fixed_and_snapshot_is_detached(self):
        self.assertEqual(self.model.snapshot(0)['state'], 'WAITING')
        self.assertIsNone(self.model.snapshot(0)['last_valid_age_s'])
        result = self.pair(1, 2.)
        self.assertEqual(result['state'], 'FIXED')
        self.assertEqual(result['position'], [2., 0., 0.])
        self.assertEqual(result['coordinate_role'], 'GNSS antenna')
        self.assertEqual(result['last_valid_age_s'], 0)
        result['position'][0] = 123
        result['quality']['gga_quality'] = 0
        self.assertEqual(self.model.snapshot(1)['position'][0], 2.)
        self.assertEqual(self.model.snapshot(1)['quality']['gga_quality'], 4)
        json.dumps(self.model.snapshot(1), allow_nan=False)

    def test_float_no_fix_invalid_and_stale_delete_current(self):
        cases = [({'gga_quality':5, 'rtk_fixed':False}, 'FLOAT'),
                 ({'gga_quality':0, 'rtk_fixed':False, 'valid':False, 'driver_accepted':False}, 'NO_FIX'),
                 ({'gga_quality':1, 'rtk_fixed':False}, 'NO_FIX'),
                 ({'checksum_valid':False}, 'INVALID'),
                 ({'syntax_valid':False}, 'INVALID'),
                 ({'driver_accepted':False}, 'INVALID'),
                 ({'stale':True}, 'STALE')]
        for changes, expected in cases:
            with self.subTest(changes=changes):
                model = AntennaPresentation(lambda llh:[llh[2], 0., 0.])
                self.pair(1, 9., model)
                result = model.on_quality(quality(2, **changes), 2, stamp(2))
                self.assertEqual(result['state'], expected)
                self.assertIsNone(result['position'])
                self.assertEqual(result['last_valid_position'], [9., 0., 0.])
                self.assertEqual(result['last_valid_age_s'], 1.)

    def test_exact_stamp_and_frame_required_in_either_order(self):
        self.model.on_fix(fix(1), 1, stamp(1))
        result = self.model.on_quality(quality(1.01), 1.01, stamp(1.01))
        self.assertEqual(result['state'], 'WAITING')
        self.assertIsNone(result['position'])
        for quality_first in (False, True):
            with self.subTest(quality_first=quality_first):
                model = AntennaPresentation(lambda llh:[0., 0., 0.])
                q = quality(1, frame_id='different_frame')
                if quality_first:
                    model.on_quality(q, 1, stamp(1))
                    result = model.on_fix(fix(1), 1, stamp(1))
                else:
                    model.on_fix(fix(1), 1, stamp(1))
                    result = model.on_quality(q, 1, stamp(1))
                self.assertEqual(result['state'], 'INVALID')
                self.assertEqual(result['reason'], 'frame_mismatch')
                self.assertEqual(result['trajectory_point_count'], 0)

    def test_invalid_fix_values_fail_closed(self):
        cases = [{'llh':[True, 30., 0.]}, {'llh':[float('nan'), 30., 0.]},
                 {'llh':[20., float('inf'), 0.]}, {'llh':[91., 30., 0.]},
                 {'llh':[20., 181., 0.]}, {'llh':[20., 30., 10**1000]},
                 {'llh':[20., 30.]}, {'llh':['20', 30., 0.]}, {'frame_id':''},
                 {'status':-1}, {'status':True}]
        for changes in cases:
            with self.subTest(changes=changes):
                model = AntennaPresentation(lambda llh:[0., 0., 0.])
                self.pair(1, model=model)
                result = model.on_fix(fix(2, **changes), 2, stamp(2))
                self.assertEqual(result['state'], 'INVALID')
                self.assertIsNone(result['position'])
                self.assertEqual(result['trajectory_point_count'], 1)

    def test_malformed_quality_and_json_unsafe_values_fail_closed(self):
        for value in (None, [], 'bad', {}, quality(2, gga_quality=True),
                      quality(2, valid=1), quality(2, extra=float('nan'))):
            with self.subTest(value=value):
                model = AntennaPresentation(lambda llh:[0., 0., 0.])
                self.pair(1, model=model)
                result = model.on_quality(value, 2, stamp(2))
                self.assertEqual(result['state'], 'INVALID')
                self.assertIsNone(result['position'])
                json.dumps(result, allow_nan=False)

    def test_conversion_exceptions_bad_shapes_and_nonfinite_never_enter_trajectory(self):
        def raises(llh):
            raise RuntimeError('conversion failed')
        conversions = [raises, lambda llh:None, lambda llh:[1, 2], lambda llh:[True, 1, 2],
                       lambda llh:['1', 2, 3], lambda llh:[float('nan'), 2, 3],
                       lambda llh:[1, 2, float('inf')]]
        for converter in conversions:
            with self.subTest(converter=converter):
                model = AntennaPresentation(converter)
                result = self.pair(1, model=model)
                self.assertEqual(result['state'], 'INVALID')
                self.assertEqual(result['reason'], 'conversion_failed')
                self.assertIsNone(result['position'])
                self.assertEqual(result['trajectory_point_count'], 0)

    def test_conversion_failure_after_fixed_deletes_and_breaks_segment(self):
        self.pair(1, 0); self.pair(2, 1)
        good = self.model.converter
        self.model.converter = lambda llh: [float('nan'), 0, 0]
        self.assertEqual(self.pair(3, 2)['state'], 'INVALID')
        self.model.converter = good
        result = self.pair(4, 2.01)
        self.assertEqual(result['trajectory_point_count'], 3)
        self.assertEqual(result['segment_count'], 2)
        self.assertEqual(result['line_list'], [[0.,0.,0.], [1.,0.,0.]])

    def test_timeout_and_last_valid_age_use_earlier_half_arrival(self):
        self.model.on_fix(fix(1), 1, stamp(1))
        result = self.model.on_quality(quality(1), 3.9, stamp(3.9))
        self.assertEqual(result['state'], 'FIXED')
        self.assertAlmostEqual(result['last_valid_age_s'], 2.9)
        result = self.model.tick(4., stamp(4.))
        self.assertEqual(result['state'], 'STALE')
        self.assertIsNone(result['position'])
        self.assertAlmostEqual(result['last_valid_age_s'], 3.)

    def test_delayed_pair_receipt_age_expires_on_tick_and_recovery_does_not_bridge(self):
        wall = stamp(2.9)
        self.model.on_fix(fix(0, 1), 10., wall)
        result = self.model.on_quality(quality(0), 10., wall)
        self.assertEqual(result['state'], 'FIXED')
        self.assertAlmostEqual(result['last_valid_age_s'], 2.9)
        result = self.model.tick(10.2, stamp(3.1))
        self.assertEqual(result['state'], 'STALE')
        self.assertIsNone(result['position'])
        self.assertAlmostEqual(result['last_valid_age_s'], 3.1)
        self.model.on_fix(fix(3.2, 1.01), 10.3, stamp(3.2))
        result = self.model.on_quality(quality(3.2), 10.3, stamp(3.2))
        self.assertEqual(result['segment_count'], 2)
        self.assertEqual(result['line_list'], [])

    def test_delayed_pair_receipt_timeout_before_callback_even_without_tick(self):
        self.model.on_fix(fix(0, 1), 10., stamp(2.9))
        self.model.on_quality(quality(0), 10., stamp(2.9))
        result = self.model.on_quality(quality(3.1), 10.2, stamp(3.1))
        self.assertEqual(result['state'], 'STALE')
        result = self.model.on_fix(fix(3.1, 1.01), 10.2, stamp(3.1))
        self.assertEqual(result['state'], 'FIXED')
        self.assertEqual(result['segment_count'], 2)
        self.assertEqual(result['line_list'], [])

    def test_wall_clock_jumps_do_not_leave_current_position_fresh(self):
        for delta, expected in ((20., 'STALE'), (-20., 'INVALID')):
            with self.subTest(delta=delta):
                model = AntennaPresentation(lambda llh:[0,0,0])
                self.pair(1, model=model)
                result = model.tick(1.2, stamp(1.2+delta))
                self.assertEqual(result['state'], expected)
                self.assertIsNone(result['position'])

    def test_pair_at_exact_receipt_timeout_is_not_displayed_or_added(self):
        conversions = []
        model = AntennaPresentation(lambda llh: conversions.append(llh) or [0,0,0])
        model.on_fix(fix(0), 10., stamp(3))
        result = model.on_quality(quality(0), 10., stamp(3))
        self.assertEqual(result['state'], 'STALE')
        self.assertIsNone(result['position'])
        self.assertEqual(result['trajectory_point_count'], 0)
        self.assertEqual(conversions, [])

    def test_backward_clock_does_not_make_historical_age_younger(self):
        self.model.on_fix(fix(0), 10., stamp(2.9))
        self.model.on_quality(quality(0), 10., stamp(2.9))
        result = self.model.tick(10.1, stamp(-17))
        self.assertEqual(result['state'], 'INVALID')
        self.assertGreaterEqual(result['last_valid_age_s'], 2.99)

    def test_fix_input_cannot_mutate_cached_coordinates(self):
        value = fix(1, 2)
        self.model.on_fix(value, 1, stamp(1))
        value['llh'][2] = 100
        result = self.model.on_quality(quality(1), 1.1, stamp(1.1))
        self.assertEqual(result['position'], [2.,0.,0.])

    def test_gap_recovery_without_timer_never_draws_across_gap(self):
        self.pair(1, 0); self.pair(2, 1)
        result = self.pair(5.1, 1.01, quality_first=True)
        self.assertEqual(result['state'], 'FIXED')
        self.assertEqual(result['trajectory_point_count'], 3)
        self.assertEqual(result['segment_count'], 2)
        self.assertEqual(len(result['line_list']), 2)
        result = self.pair(5.2, 1.5)
        self.assertEqual(result['line_list'], [[0.,0.,0.],[1.,0.,0.],[1.01,0.,0.],[1.5,0.,0.]])

    def test_invalidation_breaks_segment_even_when_next_point_is_close(self):
        self.pair(1, 0)
        self.model.on_quality(quality(1.1, gga_quality=5, rtk_fixed=False), 1.1, stamp(1.1))
        result = self.pair(1.2, .01)
        self.assertEqual(result['trajectory_point_count'], 2)
        self.assertEqual(result['segment_count'], 2)
        self.assertEqual(result['line_list'], [])

    def test_thinning_keeps_latest_current_and_revision_only_changes_on_storage(self):
        first = self.pair(1, 0)
        thin = self.pair(1.1, .1)
        self.assertEqual(thin['position'][0], .1)
        self.assertEqual(thin['trajectory_point_count'], 1)
        self.assertEqual(first['trajectory_revision'], thin['trajectory_revision'])
        added = self.pair(1.2, .2)
        self.assertEqual(added['trajectory_point_count'], 2)
        self.assertGreater(added['trajectory_revision'], thin['trajectory_revision'])

    def test_optional_jump_break_preserves_actual_coordinate(self):
        model = AntennaPresentation(lambda llh:[llh[2],0,0], jump_threshold_m=5)
        self.pair(1, 0, model); self.pair(1.1, 1, model)
        result = self.pair(1.2, 100, model)
        self.assertEqual(result['position'], [100.,0.,0.])
        self.assertEqual(result['segment_count'], 2)
        self.assertEqual(result['line_list'], [[0.,0.,0.],[1.,0.,0.]])

    def test_memory_bound_and_eviction_never_join_distinct_segments(self):
        model = AntennaPresentation(lambda llh:[llh[2],0,0], maximum_points=3)
        self.pair(1, 0, model); self.pair(1.1, 1, model)
        model.on_quality(quality(1.2, gga_quality=5, rtk_fixed=False), 1.2, stamp(1.2))
        self.pair(1.3, 10, model)
        result = self.pair(1.4, 11, model)
        self.assertEqual(result['trajectory_point_count'], 3)
        self.assertEqual(result['line_list'], [[10.,0.,0.],[11.,0.,0.]])
        for index in range(100):
            result = self.pair(2+index*.01, 12+index, model)
        self.assertEqual(result['trajectory_point_count'], 3)
        self.assertLessEqual(len(result['line_list']), 4)
        self.assertEqual(AntennaPresentation(lambda x:x).snapshot(0)['trajectory_revision'], 0)

    def test_strictly_older_quality_and_bad_fix_do_not_override_new_state(self):
        self.pair(2, 2)
        self.model.on_quality(quality(1, gga_quality=0, rtk_fixed=False, valid=False), 2.1, stamp(2.1))
        result = self.model.on_fix(fix(1.5, llh=[float('nan'),0,0]), 2.2, stamp(2.2))
        self.assertEqual(result['state'], 'FIXED')
        self.assertEqual(result['position'], [2.,0.,0.])
        self.assertEqual(result['quality']['receipt_ns'], stamp(2))

    def test_newer_unpaired_fix_blocks_older_quality_state(self):
        self.model.on_fix(fix(2), 2, stamp(2))
        result = self.model.on_quality(quality(1, gga_quality=5, rtk_fixed=False), 2.1, stamp(2.1))
        self.assertEqual(result['state'], 'WAITING')
        self.assertIsNone(result['quality'])
        result = self.model.on_quality(quality(2), 2.2, stamp(2.2))
        self.assertEqual(result['state'], 'FIXED')

    def test_duplicate_fix_ignored_but_conflicting_equal_quality_fails_closed(self):
        self.pair(1)
        result = self.model.on_fix(fix(1, llh=[float('nan'),0,0]), 1.1, stamp(1.1))
        self.assertEqual(result['state'], 'FIXED')
        self.assertEqual(self.model.on_quality(quality(1), 1.2, stamp(1.2))['state'], 'FIXED')
        result = self.model.on_quality(quality(1, gga_quality=5, rtk_fixed=False), 1.3, stamp(1.3))
        self.assertEqual(result['state'], 'FLOAT')
        self.model.on_fix(fix(1), 1.4, stamp(1.4))
        result = self.model.on_quality(quality(1), 1.4, stamp(1.4))
        self.assertEqual(result['state'], 'FLOAT')

    def test_old_or_future_messages_never_convert_and_future_does_not_poison_clock(self):
        model = AntennaPresentation(lambda llh:[llh[2],0,0])
        self.assertEqual(model.on_fix(fix(1), 5, stamp(5))['state'], 'INVALID')
        self.assertEqual(model.on_quality(quality(500), 6, stamp(6))['state'], 'INVALID')
        self.assertEqual(self.pair(7, model=model)['state'], 'FIXED')
        model.tick(10.1, stamp(10.1))
        self.assertEqual(model.on_quality(quality(7), 10.2, stamp(10.2))['state'], 'STALE')

    def test_waiting_unpaired_timeout_and_pending_history_bounded(self):
        self.model.on_fix(fix(1), 1, stamp(1))
        self.assertEqual(self.model.tick(4, stamp(4))['state'], 'STALE')
        for index in range(100):
            now = 5+index*.001
            self.model.on_fix(fix(now), now, stamp(now))
        self.assertLessEqual(len(self.model.tracker.fixes), self.model.tracker.maximum_pending)

    def test_constructor_rejects_invalid_bounds(self):
        for kwargs in ({'maximum_points':0}, {'maximum_points':10001}, {'maximum_points':True},
                       {'minimum_spacing_m':-1}, {'minimum_spacing_m':float('nan')},
                       {'jump_threshold_m':0}, {'jump_threshold_m':float('inf')},
                       {'stale_seconds':0}, {'stale_seconds':True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AntennaPresentation(lambda llh:llh, **kwargs)


if __name__ == '__main__':
    unittest.main()
