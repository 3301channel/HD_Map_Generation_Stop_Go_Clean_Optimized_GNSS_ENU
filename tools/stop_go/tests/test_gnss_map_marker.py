"""Fresh fixed-only antenna display; no ROS installation or live device needed."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gnss_map_marker import FixedPositionTracker, load_bound_georeference

EPOCH = 1_800_000_000_000_000_000


def fix(seconds=0, **extra):
    return dict(stamp_ns=EPOCH + int(seconds * 1e9), llh=[30., 114., 60.],
                frame_id='gnss_antenna', status=2, **extra)


def quality(seconds=0, **extra):
    result = dict(receipt_ns=EPOCH + int(seconds * 1e9), gga_quality=4, valid=True,
                  rtk_fixed=True, stale=False, checksum_valid=True, syntax_valid=True,
                  driver_accepted=True, frame_id='gnss_antenna')
    result.update(extra)
    return result


class FixedPositionTrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = FixedPositionTracker()

    def show(self, seconds=0):
        stamp = EPOCH + int(seconds * 1e9)
        self.assertIsNone(self.tracker.add_fix(fix(seconds), seconds, stamp))
        event = self.tracker.add_quality(quality(seconds), seconds + .01, stamp + 10_000_000)
        self.assertEqual(event['action'], 'position')
        return event

    def test_only_matching_fixed_pair_emits_position_in_either_order(self):
        event = self.show()
        self.assertEqual(event['llh'], [30., 114., 60.])
        self.assertNotIn('heading', event)
        self.assertIsNone(self.tracker.add_quality(quality(1), 1, EPOCH + 1_000_000_000))
        event = self.tracker.add_fix(fix(1), 1.1, EPOCH + 1_100_000_000)
        self.assertEqual(event['stamp_ns'], EPOCH + 1_000_000_000)

    def test_status_two_alone_never_counts_as_rtk_fixed(self):
        self.assertIsNone(self.tracker.add_fix(fix(), 0, EPOCH))
        self.assertIsNone(self.tracker.add_quality(quality(gga_quality=5, rtk_fixed=False), .1, EPOCH + 100_000_000))
        self.assertFalse(self.tracker.visible)

    def test_float_and_stale_and_failed_checksum_remove_previous_point(self):
        for changes in ({'gga_quality': 5, 'rtk_fixed': False}, {'stale': True},
                        {'valid': False}, {'checksum_valid': False}, {'syntax_valid': False},
                        {'driver_accepted': False}):
            with self.subTest(changes=changes):
                self.tracker = FixedPositionTracker()
                self.show()
                result = self.tracker.add_quality(quality(1, **changes), 1, EPOCH + 1_000_000_000)
                self.assertEqual(result, {'action': 'delete'})
                self.assertFalse(self.tracker.visible)

    def test_missing_quality_never_refreshes_marker_and_timeout_deletes_once(self):
        self.show()
        self.tracker.add_fix(fix(1), 1, EPOCH + 1_000_000_000)
        self.assertIsNone(self.tracker.expire(2.99))
        self.assertEqual(self.tracker.expire(3), {'action': 'delete'})
        self.assertIsNone(self.tracker.expire(4))

    def test_nearly_matching_timestamps_are_not_matched(self):
        self.tracker.add_fix(fix(), 0, EPOCH)
        value = quality()
        value['receipt_ns'] += 1
        self.assertIsNone(self.tracker.add_quality(value, .01, EPOCH + 10_000_000))
        self.assertFalse(self.tracker.visible)

    def test_old_quality_cannot_erase_or_restore_a_newer_point(self):
        self.show(2)
        self.assertIsNone(self.tracker.add_quality(quality(1, stale=True), 2.1, EPOCH + 2_100_000_000))
        self.assertTrue(self.tracker.visible)
        self.assertIsNone(self.tracker.add_fix(fix(1), 2.2, EPOCH + 2_200_000_000))
        self.assertEqual(self.tracker.last_emitted_ns, EPOCH + 2_000_000_000)

    def test_old_fixed_pair_cannot_restore_after_new_invalid_quality(self):
        self.show()
        self.tracker.add_quality(quality(2, gga_quality=5), 2, EPOCH + 2_000_000_000)
        self.assertIsNone(self.tracker.add_fix(fix(1), 2.1, EPOCH + 2_100_000_000))
        self.assertIsNone(self.tracker.add_quality(quality(1), 2.1, EPOCH + 2_100_000_000))
        self.assertFalse(self.tracker.visible)

    def test_duplicate_pair_does_not_extend_lifetime(self):
        self.show()
        self.tracker.add_fix(fix(), 2, EPOCH + 2_000_000_000)
        self.assertIsNone(self.tracker.add_quality(quality(), 2, EPOCH + 2_000_000_000))
        self.assertEqual(self.tracker.expire(3), {'action': 'delete'})

    def test_historical_replay_and_future_epoch_are_rejected(self):
        self.assertIsNone(self.tracker.add_fix(fix(), 0, EPOCH + 5_000_000_000))
        self.assertIsNone(self.tracker.add_quality(quality(), 0, EPOCH + 5_000_000_000))
        self.assertIsNone(self.tracker.add_fix(fix(5), 0, EPOCH))
        self.assertFalse(self.tracker.visible)

    def test_invalid_fix_or_mismatched_antenna_frame_fails_closed(self):
        self.show()
        value = fix(1); value['llh'][0] = float('nan')
        self.assertEqual(self.tracker.add_fix(value, 1, EPOCH + 1_000_000_000), {'action': 'delete'})
        self.tracker.add_fix(fix(2), 2, EPOCH + 2_000_000_000)
        self.assertIsNone(self.tracker.add_quality(quality(2, frame_id='another_antenna'), 2.1, EPOCH + 2_100_000_000))
        self.assertFalse(self.tracker.visible)

    def test_pending_cache_is_bounded_and_delayed_match_expires(self):
        self.tracker = FixedPositionTracker(maximum_pending=8)
        for index in range(40):
            value = index / 100
            self.tracker.add_fix(fix(value), value, EPOCH + int(value * 1e9))
        self.assertLessEqual(len(self.tracker.fixes), 8)
        self.tracker.expire(4)
        self.assertEqual(len(self.tracker.fixes), 0)
        self.assertIsNone(self.tracker.add_quality(quality(.39), 4, EPOCH + 4_000_000_000))

    def test_bad_configuration_rejected(self):
        for seconds in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError): FixedPositionTracker(seconds)
        with self.assertRaises(ValueError): FixedPositionTracker(maximum_pending=0)


class GeoreferenceBindingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.path = self.root / 'georeference.json'
        self.pose = self.root / 'station_poses.csv'; self.pose.write_text('pose evidence')
        self.map = self.root / 'static_map.pcd'; self.map.write_text('map evidence')
        self.anchors = self.root / 'anchors.json'; self.anchors.write_text('{"station_evidence":[]}')
        bind = lambda p: {'path': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
        identity = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
        self.data = dict(accepted=True, status='accepted', mode='rigid3d', datum='WGS84', datum_confirmed=True,
                         lever_arm_confirmed=True, lever_arm_lidar_m=[0., 0., .5],
                         map_frame='map', origin_lla=[30., 114., 60.], scale=1.,
                         height_reference='ellipsoidal',
                         T_enu_from_map=identity, T_map_from_enu=identity,
                         bindings={'station_poses': bind(self.pose), 'static_map': bind(self.map),
                                   'anchors': bind(self.anchors)})

    def tearDown(self):
        self.directory.cleanup()

    def load(self):
        self.path.write_text(json.dumps(self.data))
        return load_bound_georeference(self.path)

    def test_accepts_matching_map_and_pose_identity(self):
        self.assertTrue(self.load()['accepted'])

    def test_cgcs2000_requires_explicit_epoch_source_and_consistent_ellipsoid(self):
        self.data.update(datum='CGCS2000', datum_reference_epoch=2000.0,
                         datum_source={'service': 'test CGCS2000 feed'}, ellipsoid='CGCS2000')
        self.assertEqual(self.load()['datum'], 'CGCS2000')
        for key, value in [('datum_reference_epoch', None), ('datum_reference_epoch', 2005.0),
                           ('datum_source', None), ('ellipsoid', 'WGS84'),
                           ('datum_conversion_applied', True)]:
            original = dict(self.data)
            self.data[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.load()
            self.data = original

    def test_map_pose_and_anchor_tampering_rejected(self):
        for item in (self.pose, self.map, self.anchors):
            original = item.read_text()
            item.write_text('changed')
            with self.assertRaises(ValueError): self.load()
            item.write_text(original)

    def test_missing_map_binding_and_unaccepted_or_unconfirmed_rejected(self):
        for key in ('static_map', 'anchors'):
            old = self.data['bindings'].pop(key)
            with self.assertRaises(ValueError): self.load()
            self.data['bindings'][key] = old
        for key, value in [('accepted', False), ('status', 'rejected'), ('datum_confirmed', False),
                           ('lever_arm_confirmed', False), ('datum', 'CGCS2000'),
                           ('datum_confirmed', 'true'), ('lever_arm_confirmed', 'true'),
                           ('height_reference', 'MSL'), ('scale', 1.0001), ('scale', True),
                           ('mode', 'horizontal_only'), ('map_frame', 'odom')]:
            previous = self.data[key]; self.data[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): self.load()
            self.data[key] = previous

    def test_malformed_transform_and_binding_schema_rejected_cleanly(self):
        for key, value in [('bindings', []), ('origin_lla', None), ('T_map_from_enu', [1, 2, 3])]:
            old = self.data[key]; self.data[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): self.load()
            self.data[key] = old
        old = self.data.pop('T_enu_from_map')
        with self.assertRaisesRegex(ValueError, 'malformed'): self.load()
        self.data['T_enu_from_map'] = old


if __name__ == '__main__':
    unittest.main()
