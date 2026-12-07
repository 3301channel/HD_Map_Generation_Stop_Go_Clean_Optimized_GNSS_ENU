import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from node import status_payload, status_text, valid_topic_name


class StatusRenderingTests(unittest.TestCase):
    def test_plain_ros_topic_names(self):
        for value in ('/gnss/fix', 'gnss/quality', '/fix_2'):
            self.assertTrue(valid_topic_name(value))
        for value in ('', '/bad topic', '/a//b', '/a/', '~private', '3bad', '/9bad', '/a/{name}'):
            self.assertFalse(valid_topic_name(value))

    def snapshot(self, **changes):
        result = dict(state='FIXED', reason='rtk_fixed', position=[1., 2., 3.],
                      position_stamp_ns=123, frame_id='map', last_valid_age_s=.2,
                      trajectory_point_count=12, segment_count=2, coordinate_role='GNSS antenna',
                      line_list=[[0., 0., 0.], [1., 2., 3.]],
                      quality={'hdop': .7, 'satellites': 18, 'raw_sentence': 'not in status'})
        result.update(changes)
        return result

    def test_status_has_no_full_trajectory_or_heading_and_is_finite_json(self):
        s = self.snapshot(quality={'hdop': float('nan'), 'satellites': 18})
        result = status_payload(s, 456)
        self.assertTrue(result['position_valid'])
        self.assertFalse(result['orientation_available'])
        self.assertNotIn('line_list', result)
        self.assertIsNone(result['quality']['hdop'])
        self.assertEqual(result['published_wall_ns'], 456)
        json.dumps(result, allow_nan=False)

    def test_stale_and_waiting_never_claim_current_position(self):
        for state in ('STALE', 'WAITING', 'FLOAT', 'INVALID', 'NO_FIX'):
            snapshot = self.snapshot(state=state, position=None, position_stamp_ns=None)
            self.assertFalse(status_payload(snapshot, 0)['position_valid'])
            self.assertIn('NO CURRENT POSITION', status_text(snapshot))
            self.assertIn(state, status_text(snapshot))

    def test_waiting_has_no_fake_age_or_quality(self):
        snapshot = self.snapshot(state='WAITING', position=None, quality=None, last_valid_age_s=None)
        self.assertIn('last valid: never', status_text(snapshot))
        self.assertIsNone(status_payload(snapshot, 0)['last_valid_age_s'])


if __name__ == '__main__':
    unittest.main()
